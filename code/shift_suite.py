"""Industrial shift suite: style-dominant and detail-dominant degradations.

All shifts are pixel-wise (no geometric change), so NEU-DET box annotations
remain valid under every shift. Style shifts model illumination/exposure/tone
changes across production lines; detail shifts model optical/sensor degradations.

Shift functions take (img_uint8_gray, severity 1..3, rng) and return uint8.
"""

import hashlib

import cv2
import numpy as np


def s_brightness(img, sev=1, rng=None):
    f = (1 + 0.25 * sev) if sev > 0 else (1 + 0.15 * sev)
    return np.clip(img.astype(np.float32) * f + 0.12 * sev * 255, 0, 255)


def s_gamma(img, sev=1, rng=None):
    g = 1.0 + 0.35 * sev
    x = img.astype(np.float32) / 255.0
    return np.clip(np.power(x, 1.0 / g) * 255, 0, 255)


def s_contrast(img, sev=1, rng=None):
    c = 1.0 + 0.3 * sev
    return np.clip((img.astype(np.float32) - 128) * c + 128, 0, 255)


def s_lowfreq_warp(img, sev=1, rng=None):
    """Smooth random illumination field (multi-scale blobs)."""
    h, w = img.shape[:2]
    if rng is None:
        rng = np.random.default_rng(sev)
    yy, xx = np.mgrid[0:h, 0:w]
    field = np.zeros((h, w), np.float32)
    for _ in range(4):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        amp = rng.uniform(20, 60) * sev
        rad = rng.uniform(40, 100)
        field += amp * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad**2)))
    return np.clip(img.astype(np.float32) + field - field.mean(), 0, 255)


def s_blur(img, sev=1, rng=None):
    k = 3 + 2 * (sev - 1)
    return cv2.GaussianBlur(img, (k, k), max(0.5, 0.6 * sev))


def s_noise(img, sev=1, rng=None):
    if rng is None:
        rng = np.random.default_rng(sev)
    n = rng.normal(0, 6 * sev, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255)


def s_jpeg(img, sev=1, rng=None):
    q = max(8, 70 - 20 * (sev - 1))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else img


def s_defocus(img, sev=1, rng=None):
    k = 2 * sev + 1
    kern = cv2.getGaussianKernel(k, k / 4.0)
    return cv2.sepFilter2D(img, -1, kern, kern)


STYLE_SHIFTS = {
    "brightness": s_brightness,
    "gamma": s_gamma,
    "contrast": s_contrast,
    "lowfreq_warp": s_lowfreq_warp,
}
DETAIL_SHIFTS = {"blur": s_blur, "noise": s_noise, "jpeg": s_jpeg, "defocus": s_defocus}
ALL_SHIFTS = {**STYLE_SHIFTS, **DETAIL_SHIFTS}
SHIFT_SEED_SCHEME = "md5(UTF-8 image stem) as big-endian int % 2**31 + severity * 7919"


def shift_seed(key, sev):
    """Keep the original eval_tta seed while avoiding Python's salted hash."""
    digest = hashlib.md5(key.encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest, "big") % (2**31) + sev * 7919


def apply_shift(name, img, sev, key=""):
    """Apply shift `name` with a deterministic per-image rng where needed."""
    rng = None
    if name in ("noise", "lowfreq_warp"):
        rng = np.random.default_rng(shift_seed(key, sev))
    out = ALL_SHIFTS[name](img, sev, rng)
    return np.clip(out, 0, 255).astype(np.uint8)
