"""Programmatic method schematic for BS-FMix (replaces the AI-generated fig2).

Draws, from the implementation in code/fmix.py, fmix_budget.py and
fmix_visibility.py: (a) the frequency-domain band masks, (b) the dose
selection flow shared by the soft-visible and box-blind soft-matched arms.
No raster input images and no AI image generation; every element is drawn
from code constants.

Usage: python code/make_method_figure.py paper/figures/fig2_method.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

LOW = (0.06, 0.16)
HIGH = (0.20, 0.45)
FLOOR = 0.85
ALPHA = 0.5
PROB = 0.5

INK = "#1a1a1a"
LOWC = "#2b6cb0"
HIGHC = "#c05621"
GATEC = "#276749"
MATCHC = "#6b46c1"


def band_masks(ax):
    n = 256
    yy, xx = np.mgrid[0:n, 0:n]
    cy = np.fft.fftfreq(n)[:, None] * n
    cx = np.fft.fftfreq(n)[None, :] * n
    r = np.sqrt(cx**2 + cy**2) / (2 * (n // 2))  # cycles per pixel, Nyquist=1
    low = (r >= LOW[0]) & (r <= LOW[1])
    high = (r >= HIGH[0]) & (r <= HIGH[1])
    img = np.zeros((n, n))
    img[low] = 1.0
    img[high] = 2.0
    cmap = mcolors.ListedColormap(["white", LOWC, HIGHC])
    ax.imshow(
        img,
        cmap=cmap,
        extent=(0, 1, 0, 1),
        origin="lower",
    )
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("cycles / pixel", fontsize=10)
    ax.set_ylabel("", fontsize=10)
    ax.set_title("(a) Band-selective masks", fontsize=11)
    ax.text(0.5, 0.5 - 0.08, "", transform=ax.transAxes)
    handles = [
        mpatches.Patch(color=LOWC, label=f"low disk r∈[{LOW[0]},{LOW[1]}]·min(H,W)"),
        mpatches.Patch(color=HIGHC, label=f"high annulus [{HIGH[0]},{HIGH[1]}]"),
    ]
    ax.legend(
        handles=handles,
        fontsize=8.0,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        framealpha=0.9,
    )


def flow_box(ax, x, y, w, h, text, color=INK, fill="#f7f7f7"):
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012",
            linewidth=1.1,
            edgecolor=color,
            facecolor=fill,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color=INK)


def arrow(ax, x0, y0, x1, y1, color=INK):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1),
    )


def dose_flow(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(b) Paired dose selection (shared schedule)", fontsize=11)

    flow_box(ax, 0.02, 0.80, 0.40, 0.13, "batch pair (x, y)\nBernoulli p=0.5 per image")
    flow_box(
        ax,
        0.52,
        0.80,
        0.46,
        0.13,
        "raw mix δ = x + δ̂;  direction RMS\nper band (from amplitudes only)",
    )
    arrow(ax, 0.42, 0.865, 0.52, 0.865)

    flow_box(
        ax,
        0.52,
        0.58,
        0.46,
        0.13,
        "conditional RMS budget:\ntarget from direction-RMS bucket",
        color=LOWC,
    )
    arrow(ax, 0.75, 0.80, 0.75, 0.71)

    flow_box(
        ax,
        0.02,
        0.34,
        0.44,
        0.16,
        f"soft-visible arm:\nbox contrast proxy ≥ {FLOOR} → apply target α\nelse back off (α→0)",
        color=GATEC,
    )
    flow_box(
        ax,
        0.54,
        0.34,
        0.44,
        0.16,
        "soft-matched arm (box-blind):\napply the same sampled target α\nwithout reading boxes",
        color=MATCHC,
    )
    arrow(ax, 0.66, 0.58, 0.30, 0.50, color=GATEC)
    arrow(ax, 0.80, 0.58, 0.80, 0.50, color=MATCHC)

    flow_box(
        ax,
        0.02,
        0.10,
        0.44,
        0.14,
        "interpolate amplitude inside band mask,\nphase kept; labels unchanged",
        color=INK,
        fill="#eef4fb",
    )
    arrow(ax, 0.24, 0.34, 0.24, 0.24, color=GATEC)
    arrow(ax, 0.76, 0.34, 0.42, 0.20, color=MATCHC)

    ax.text(
        0.5,
        0.02,
        f"paired arms share the donor schedule, attempt probability {PROB} and soft α={ALPHA};\n"
        "the dose target never sees box labels; only the visible arm gates on them",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#444444",
    )


def main():
    out = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("paper/figures/fig2_method.png")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10.5, 4.0), dpi=200)
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 1.9],
        wspace=0.18,
        left=0.05,
        right=0.97,
        top=0.90,
        bottom=0.06,
    )
    band_masks(fig.add_subplot(gs[0, 0]))
    dose_flow(fig.add_subplot(gs[0, 1]))
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
