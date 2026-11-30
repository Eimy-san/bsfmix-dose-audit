"""Spectral diagnosis of industrial domain shifts on NEU-DET (Hypothesis H1).

Metrics (v2, statistically well-defined):
  A. Band-wise shift magnitude: for each radial band b, Wasserstein-1 distance
     between the across-image distributions of the band's amplitude share
     (clean vs shifted). Fraction of total W1 mass per band = where the
     distribution shift lives in frequency.
  B. Defect vs background: size-matched patches (background sampled adjacent to
     each defect box, same size). Metric: high-frequency share
     HF = sum(share[4:]) / (sum(share[:4]) + eps). Distributions compared.

DC component is KEPT (no mean subtraction) so illumination/exposure shifts are
visible in band 0.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import scipy.fft as fft
from scipy.stats import wasserstein_distance

from shift_suite import ALL_SHIFTS, STYLE_SHIFTS

ROOT = Path("data/neu_det_yolo")
OUT = Path("experiments/spectral")
FIG = Path("figures")
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N_BANDS = 8


# shifts imported from shift_suite


def radial_shares(img: np.ndarray, n_bands=N_BANDS, keep_dc=True):
    """Radially averaged amplitude shares (sum to 1), DC bin included in band 0."""
    x = img.astype(np.float32) / 255.0
    if not keep_dc:
        x = x - x.mean()
    amp = np.abs(fft.fftshift(fft.fft2(x)))
    h, w = amp.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = math.hypot(cy, cx)
    band_id = np.minimum((r / rmax * n_bands).astype(int), n_bands - 1)
    counts = np.bincount(band_id.ravel(), minlength=n_bands).astype(float)
    sums = np.bincount(band_id.ravel(), weights=amp.ravel(), minlength=n_bands)
    prof = sums / np.maximum(counts, 1)
    s = prof.sum()
    return prof / s if s > 0 else prof


def load_images(n=120, seed=0):
    rng = np.random.default_rng(seed)
    imgs = sorted((ROOT / "test" / "images").glob("*.jpg"))
    idx = rng.choice(len(imgs), size=min(n, len(imgs)), replace=False)
    out = []
    for i in sorted(idx):
        p = imgs[i]
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        lbl = ROOT / "test" / "labels" / (p.stem + ".txt")
        boxes = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    boxes.append((cx, cy, bw, bh))
        out.append((img, boxes))
    return out


def main():
    images = load_images(n=120)
    print(f"loaded {len(images)} test images")

    clean_shares = np.array([radial_shares(img) for img, _ in images])  # N x B

    # --- A: per-band W1 between across-image share distributions ---
    rows = []
    for name, fn in ALL_SHIFTS.items():
        for sev in (1, 2, 3):
            shift_shares = np.array(
                [
                    radial_shares(fn(img.copy(), sev).astype(np.uint8))
                    for img, _ in images
                ]
            )
            w1 = np.array(
                [
                    wasserstein_distance(clean_shares[:, b], shift_shares[:, b])
                    for b in range(N_BANDS)
                ]
            )
            frac = w1 / w1.sum()
            for b in range(N_BANDS):
                rows.append(
                    dict(
                        shift=name,
                        kind=("style" if name in STYLE_SHIFTS else "detail"),
                        severity=sev,
                        band=b,
                        w1=float(w1[b]),
                        frac=float(frac[b]),
                    )
                )
    (OUT / "band_shift.json").write_text(json.dumps(rows, indent=1))

    agg = {}
    for name in ALL_SHIFTS:
        fr = np.zeros(N_BANDS)
        for x in rows:
            if x["shift"] == name:
                fr[x["band"]] += x["frac"] / 3
        agg[name] = dict(
            low_half_frac=float(fr[: N_BANDS // 2].sum()),
            high_half_frac=float(fr[N_BANDS // 2 :].sum()),
            kind=("style" if name in STYLE_SHIFTS else "detail"),
        )
    (OUT / "shift_energy_lowhalf.json").write_text(json.dumps(agg, indent=1))
    print(json.dumps(agg, indent=1))

    # --- B: size-matched defect vs background HF share ---
    hf_rows = {"defect": [], "background": []}
    for img, boxes in images:
        h, w = img.shape
        for cx, cy, bw, bh in boxes:
            x0, x1 = int((cx - bw / 2) * w), int((cx + bw / 2) * w)
            y0, y1 = int((cy - bh / 2) * h), int((cy + bh / 2) * h)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            side_h, side_w = y1 - y0, x1 - x0
            if side_h < 16 or side_w < 16:
                continue
            patch = img[y0:y1, x0 : x0 + side_w]
            if patch.min() == patch.max():
                continue
            sh = radial_shares(patch)
            hf_def = sh[4:].sum() / (sh[:4].sum() + 1e-12)
            # size-matched background just below/above the box
            found = False
            for dy in (side_h + 6, -(side_h + 6)):
                by0 = y0 + dy
                if 0 <= by0 and by0 + side_h <= h:
                    bpatch = img[by0 : by0 + side_h, x0 : x0 + side_w]
                    if bpatch.min() != bpatch.max():
                        shb = radial_shares(bpatch)
                        hf_rows["background"].append(
                            shb[4:].sum() / (shb[:4].sum() + 1e-12)
                        )
                        found = True
                        break
            if found:
                hf_rows["defect"].append(hf_def)
    d = np.array(hf_rows["defect"])
    b = np.array(hf_rows["background"])
    stats = dict(
        n_defect=int(len(d)),
        n_background=int(len(b)),
        hf_defect_mean=float(d.mean()),
        hf_defect_std=float(d.std()),
        hf_background_mean=float(b.mean()),
        hf_background_std=float(b.std()),
    )
    (OUT / "defect_hf.json").write_text(json.dumps(stats, indent=1))
    print(stats)

    # --- figure ---
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bands = np.arange(N_BANDS)
    for name in ALL_SHIFTS:
        fr = np.zeros(N_BANDS)
        for x in rows:
            if x["shift"] == name:
                fr[x["band"]] += x["frac"] / 3
        style = name in STYLE_SHIFTS
        axes[0].plot(
            bands,
            fr,
            marker="o",
            color=("tab:red" if style else "tab:blue"),
            alpha=0.8,
            label=name + (" (style)" if style else " (detail)"),
        )
    axes[0].axvspan(-0.3, 3.5, color="tab:red", alpha=0.06)
    axes[0].set_xlabel("radial frequency band (0 = lowest)")
    axes[0].set_ylabel("fraction of spectral shift energy")
    axes[0].set_title("(a) Where industrial shifts live in frequency")
    axes[0].legend(fontsize=6, ncol=2)

    axes[1].hist(
        np.log10(d),
        bins=40,
        alpha=0.6,
        color="tab:orange",
        label=f"defect (n={len(d)})",
    )
    axes[1].hist(
        np.log10(b),
        bins=40,
        alpha=0.6,
        color="tab:gray",
        label=f"background (n={len(b)})",
    )
    axes[1].set_xlabel(r"$\log_{10}$ HF share ratio (bands 4-7 / 0-3)")
    axes[1].set_ylabel("patches")
    axes[1].set_title("(b) Defect vs background high-frequency content")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig1_spectral_diagnosis.png", dpi=200)
    print("figure saved:", FIG / "fig1_spectral_diagnosis.png")


if __name__ == "__main__":
    main()
