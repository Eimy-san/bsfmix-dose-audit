"""SD-Align: frequency-aware test-time style harmonization (input-side TTA).

Motivated by the failure analysis of BN-statistics TTA for augment-trained
detectors (docs/NOVELTY.md): replacing BN running statistics with single-frame
batch statistics is a systematic mismatch and degrades accuracy even on clean
data. SD-Align instead leaves the network untouched and corrects the INPUT:

  1. For each frame, compute the low-pass view b = g_sigma * x (style-only).
  2. Update a causal running estimate of the stream's low-pass statistics
     (EMA over PAST frames only; no self-reference).
  3. Correct the original frame so that its style statistics match the
     SOURCE-domain reference (recorded from the training set once):
       - affine:  x' = (x - m_t) * (s_s / s_t) + m_s
       - hist:    monotonic LUT from stream low-pass histogram to source
                  low-pass histogram (captures gamma-type nonlinear maps).
  4. Warmup: frames before `warmup` are passed through unchanged.

Gradient-free, pseudo-label-free, microseconds per frame, model-agnostic.
"""

import cv2
import numpy as np

REF = {"mean": None, "std": None, "hist": None}


def gaussian_blur(img, sigma=4.0):
    k = max(3, int(6 * sigma) | 1)
    return cv2.GaussianBlur(img, (k, k), sigma)


def build_reference(image_paths, sigma=4.0, n=None):
    """Record source-domain low-pass statistics from training images."""
    if n:
        image_paths = image_paths[:n]
    acc = []
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        acc.append(gaussian_blur(img, sigma).ravel())
    allpx = np.concatenate(acc)
    REF["mean"] = float(allpx.mean())
    REF["std"] = float(allpx.std() + 1e-6)
    hist = np.bincount(np.clip(allpx, 0, 255).astype(np.uint8), minlength=256)
    REF["hist"] = hist.astype(np.float64) / hist.sum()
    REF["sigma"] = sigma
    return REF


class StreamStats:
    """Causal (past-frames-only) running statistics of the low-pass stream."""

    def __init__(self, ema=0.1, warmup=5, nbins=256):
        self.ema = ema
        self.warmup = warmup
        self.nbins = nbins
        self.n_seen = 0
        self.mean = None
        self.var = None
        self.hist = np.zeros(nbins, np.float64)
        self.hist_ready = False

    def update(self, low):
        self.n_seen += 1
        m, v = float(low.mean()), float(low.var() + 1e-6)
        if self.mean is None:
            self.mean, self.var = m, v
        else:
            a = self.ema
            self.mean = (1 - a) * self.mean + a * m
            self.var = (1 - a) * self.var + a * v
        h = np.bincount(
            np.clip(low, 0, 255).astype(np.uint8).ravel(),
            minlength=self.nbins,
        ).astype(np.float64)
        self.hist = (1 - self.ema) * self.hist + self.ema * h
        if self.n_seen > self.warmup and self.hist.sum() > 0:
            self.hist_ready = True

    def ready(self):
        return self.n_seen >= self.warmup and self.mean is not None


def align_affine(img, stats):
    t = stats.mean
    s_t = np.sqrt(stats.var)
    s_s, m_s = REF["std"], REF["mean"]
    out = (img.astype(np.float32) - t) * (s_s / s_t) + m_s
    return np.clip(out, 0, 255).astype(np.uint8)


def align_hist(img, stats):
    src_cdf = np.cumsum(REF["hist"])
    src_cdf /= max(src_cdf[-1], 1e-12)
    tgt = stats.hist / max(stats.hist.sum(), 1e-12)
    tgt_cdf = np.cumsum(tgt)
    # LUT: for each target intensity, find source intensity with matching CDF
    lut = np.zeros(256, np.uint8)
    j = 0
    for i in range(256):
        while j < 255 and src_cdf[j] < tgt_cdf[i]:
            j += 1
        lut[i] = j
    return cv2.LUT(img, lut)


class AlignMethod:
    """Input-side adaptation method compatible with the eval_tta loop."""

    def __init__(self, mode="affine", sigma=4.0, ema=0.1, warmup=5):
        self.mode = mode
        self.sigma = sigma
        self.stats = StreamStats(ema=ema, warmup=warmup)
        self.name = f"align_{mode}"

    def transform_image(self, img):
        low = gaussian_blur(img, self.sigma)
        corrected = img
        if self.stats.ready():
            if self.mode == "affine":
                corrected = align_affine(img, self.stats)
            else:
                corrected = align_hist(img, self.stats)
        self.stats.update(low)  # causal: update AFTER transforming this frame
        return corrected

    def adapt_image(self, net, x):
        return 0.0  # no model-side updates

    def reset(self):
        self.stats = StreamStats(ema=self.stats.ema, warmup=self.stats.warmup)
