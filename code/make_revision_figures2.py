"""Generate the revision-paper analysis figures from audited artifacts.

fig2_revision_heatmap: delta AP50:95 vs baseline for all 11 augmented arms x
8 corruptions (severity 2, val, mean of 3 seeds) - matrix_e_summary_val.json.
fig4_dose_audit: (a,b) applied-dose ECDFs of the gated vs box-blind matched
arm per band; (c) mean applied RMS dose per arm - matrix_e_dose_audit.json.

Usage: python code/make_revision_figures2.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = [
    ("soft-visible", "soft, visibility-gated"),
    ("soft-matched", "soft, box-blind matched"),
    ("soft-free", "soft, ungated (fixed w)"),
    ("both", "hard swap rand. low/high"),
    ("low", "hard swap low"),
    ("high", "hard swap high"),
    ("fact-as-partial", "FACT partial square"),
    ("found-pfa", "FOUND-style PFA"),
    ("apr-p", "APR full-spectrum swap"),
    ("pasta", "PASTA-style port"),
    ("spatial", "spatial sharpening"),
]
CORRUPTIONS = [
    ("brightness_s2", "bright"),
    ("gamma_s2", "gamma"),
    ("contrast_s2", "contrast"),
    ("lowfreq_warp_s2", "warp"),
    ("blur_s2", "blur"),
    ("noise_s2", "noise"),
    ("jpeg_s2", "JPEG"),
    ("defocus_s2", "defocus"),
]
LABELS = {
    "none": "baseline",
    "soft-visible": "soft, visibility-gated",
    "soft-matched": "soft, box-blind matched",
    "soft-free": "soft, ungated (fixed w)",
    "both": "hard swap rand. low/high",
    "low": "hard swap low",
    "high": "hard swap high",
    "fact-as-partial": "FACT partial square",
    "found-pfa": "FOUND-style PFA",
    "apr-p": "APR full-spectrum swap",
    "pasta": "PASTA-style port",
    "spatial": "spatial sharpening",
}


def val_metric(arm, cond=None, metric="AP50:95"):
    s = json.load(open("experiments/matrix_e_summary_val.json"))
    rows = s["arms"][arm]["per_seed"]
    if cond is None:
        return [r["metrics"][metric]["severity2_mean"] for r in rows]
    return [r["metrics"][metric]["conditions"][cond] for r in rows]


def heatmap():
    base = np.array(val_metric("none"))
    data = np.zeros((len(ARMS), len(CORRUPTIONS)))
    for i, (arm, _) in enumerate(ARMS):
        for j, (cond, _) in enumerate(CORRUPTIONS):
            data[i, j] = 100 * (
                np.mean(val_metric(arm, cond=cond)) - np.mean(base_cond(cond))
            )
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
    vmax = np.abs(data).max()
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(CORRUPTIONS)))
    ax.set_xticklabels([l for _, l in CORRUPTIONS], fontsize=8, rotation=0)
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([l for _, l in ARMS], fontsize=8)
    for i in range(len(ARMS)):
        for j in range(len(CORRUPTIONS)):
            v = data[i, j]
            ax.text(
                j,
                i,
                f"{v:+.1f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if abs(v) > 0.62 * vmax else "#222222",
            )
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("$\\Delta$ AP50:95 vs. baseline (points)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.tick_params(length=0)
    fig.tight_layout()
    out = Path("paper/figures/fig2_revision_heatmap")
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out)


def base_cond(cond, metric="AP50:95"):
    return val_metric("none", cond=cond, metric=metric)


def dose_figure():
    d = json.load(open("experiments/matrix_e_dose_audit.json"))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), dpi=200)
    handles, labels_ = [], []
    for k, (band, title) in enumerate(
        [("low", "(a) low band"), ("high", "(b) high band")]
    ):
        ax = axes[k]
        for arm, color, label in (
            ("visible", "#276749", "visibility-gated"),
            ("matched", "#2b6cb0", "box-blind matched"),
        ):
            v = np.asarray(d["ecdf_samples"][band][arm])
            ax.plot(
                v, np.arange(1, len(v) + 1) / len(v), color=color, lw=1.6, label=label
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("applied dose RMS", fontsize=9)
        ax.set_ylabel("ECDF", fontsize=9)
        ax.tick_params(labelsize=8)
        if k == 0:
            handles, labels_ = ax.get_legend_handles_labels()
        ks = d["ks_achieved"][band]
        null = d["null_on_training_doses"][band]["p95"]
        ax.text(
            0.97,
            0.05,
            f"KS = {ks:.3f}\nnull p95 $\\approx$ {null:.3f}",
            transform=ax.transAxes,
            fontsize=8,
            va="bottom",
            ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.9),
        )
    fig.legend(
        handles,
        labels_,
        fontsize=9,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.32, 0.99),
        ncol=2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ax = axes[2]
    arms = list(d["per_arm"].keys())
    vals = [100 * d["per_arm"][a]["mean_dose"] for a in arms]
    nzs = [100 * d["per_arm"][a]["nonzero_rate"] for a in arms]
    ypos = np.arange(len(arms))
    ax.barh(ypos, vals, color="#2b6cb0", alpha=0.85)
    for y, (v, nz) in enumerate(zip(vals, nzs)):
        ax.text(v + 0.4, y, f"{v:.2f} ({nz:.0f}% app.)", va="center", fontsize=7.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABELS.get(a, a) for a in arms], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("mean applied dose RMS (points $\\times$100)", fontsize=9)
    ax.set_title("(c) delivered dose by arm", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0, max(vals) * 1.75)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path("paper/figures/fig4_dose_audit")
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out)


def main():
    heatmap()
    dose_figure()


if __name__ == "__main__":
    main()
