"""Generate result figures from actual experiment outputs (no synthetic data).

Figures:
  fig4_shift_methods.png  - AP50 across shifts (severity-averaged) per method
  fig5_ablation_sigma.png - SD-BN AP50 vs blur sigma under style/detail shifts
Requires experiments/tta_base and experiments/tta_ablation metrics JSONs.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aggregate import collect, parse_tag, table

EXP = Path("experiments")
FIG = Path("paper/figures")
FIG.mkdir(parents=True, exist_ok=True)

METHOD_STYLE = {
    "source": dict(color="tab:gray", marker="o"),
    "bn_stats": dict(color="tab:orange", marker="s"),
    "tent": dict(color="tab:green", marker="^"),
    "sd_bn": dict(color="tab:red", marker="D"),
    "sd_tent": dict(color="tab:purple", marker="v"),
}
SHIFT_ORDER = [
    "brightness",
    "gamma",
    "contrast",
    "lowfreq_warp",
    "blur",
    "noise",
    "jpeg",
    "defocus",
]


def fig_shift_methods(exp_dir="tta_base", out="fig4_shift_methods.png"):
    rows = collect(EXP / exp_dir)
    tab, shifts = table(rows, "AP50")
    shifts = [s for s in SHIFT_ORDER if s in shifts]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.16
    xs = np.arange(len(shifts))
    for i, (m, st) in enumerate(METHOD_STYLE.items()):
        if m not in tab:
            continue
        vals = [100 * tab[m][s] for s in shifts]
        ax.bar(xs + (i - 2) * w, vals, w, label=m, color=st["color"])
    ax.set_xticks(xs)
    ax.set_xticklabels(shifts, rotation=20, ha="right")
    ax.set_ylabel("AP@0.5 (%)")
    ax.set_title("Detection AP@0.5 under production-line shifts (severity-avg)")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / out, dpi=200)
    print("saved", FIG / out)


def fig_ablation_sigma(exp_dir="tta_ablation", out="fig5_ablation_sigma.png"):
    rows = collect(EXP / exp_dir)
    # tags like sd_bn_s{sigma}_{shift}_s{sev}
    data = {}
    for tag, d in rows.items():
        m = tag.split("_")
        if not tag.startswith("sd_bn_sigma"):
            continue
        sigma = m[2].replace("sigma", "")
        shift = "_".join(m[3:-1])
        sev = int(m[-1][1:])
        data.setdefault(sigma, {}).setdefault(shift, {})[sev] = 100 * d["AP50"]
    sigmas = sorted(data, key=float)
    style_shifts = ["brightness", "gamma", "contrast", "lowfreq_warp"]
    detail_shifts = ["blur", "noise", "jpeg", "defocus"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, group, color in (
        ("style-dominant", style_shifts, "tab:red"),
        ("detail-dominant", detail_shifts, "tab:blue"),
    ):
        ys = []
        for sg in sigmas:
            vals = [v for s in group if s in data[sg] for v in data[sg][s].values()]
            ys.append(np.mean(vals) if vals else np.nan)
        ax.plot([float(s) for s in sigmas], ys, marker="o", color=color, label=label)
    ax.set_xlabel(r"low-pass kernel width $\sigma$ (letterbox px)")
    ax.set_ylabel("AP@0.5 (%)")
    ax.set_title(r"SD-BN sensitivity to the low-pass width $\sigma$")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / out, dpi=200)
    print("saved", FIG / out)


if __name__ == "__main__":
    if (EXP / "tta_base").exists():
        fig_shift_methods()
    if (EXP / "tta_ablation").exists():
        fig_ablation_sigma()
