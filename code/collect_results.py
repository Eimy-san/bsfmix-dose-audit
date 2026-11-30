"""Collect all eval metrics into one CSV and plot degradation curves.

Scans experiments/*/metrics_*.json. Model run is inferred from the directory
name via RUN_DIRS mapping. Produces:
  experiments/summary_all.csv   (run, method, shift, severity, AP50, AP, APs)
  figures/fig3_degradation.png  (2x4 small multiples, AP50 vs severity)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

RUN_DIRS = {
    "baseline": ["baseline_shift_all", "clean_check", "shift_check"],
    "fmix-low": ["fmix_shift_s2", "fmix_shift_s13"],
    "fmix-high": ["fmix_high_all", "fmix_high_s2"],
    "fmix-both": ["fmix_both_all", "fmix_both_s2"],
}

SHIFTS = [
    "clean",
    "brightness",
    "contrast",
    "gamma",
    "lowfreq_warp",
    "blur",
    "noise",
    "jpeg",
    "defocus",
]
STYLE = ["brightness", "contrast", "gamma", "lowfreq_warp"]
DETAIL = ["blur", "noise", "jpeg", "defocus"]

COLORS = {
    "baseline": "#444444",
    "fmix-low": "#1f77b4",
    "fmix-high": "#d62728",
    "fmix-both": "#2ca02c",
}


def parse_tag(tag):
    # tag format: {method}_{shift}_s{sev} or {method}_clean
    if tag.endswith("_clean"):
        return tag[: -len("_clean")], "clean", 0
    for s in SHIFTS:
        suf = f"_{s}_s"
        if suf in tag:
            method = tag[: tag.index(suf)]
            sev = int(tag[tag.rindex("_s") + 2 :])
            return method, s, sev
    return None, None, None


def collect():
    rows = []
    for run, dirs in RUN_DIRS.items():
        for d in dirs:
            p = EXP / d
            if not p.is_dir():
                continue
            for f in sorted(p.glob("metrics_*.json")):
                tag = f.stem[len("metrics_") :]
                method, shift, sev = parse_tag(tag)
                if method is None:
                    continue
                m = json.load(open(f))
                rows.append(
                    {
                        "run": run,
                        "method": method,
                        "shift": shift,
                        "severity": sev,
                        "AP50": m.get("AP50"),
                        "AP": m.get("AP"),
                        "APs": m.get("APs"),
                        "dir": d,
                    }
                )
    return rows


def write_csv(rows):
    import csv

    out = EXP / "summary_all.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "run",
                "method",
                "shift",
                "severity",
                "AP50",
                "AP",
                "APs",
                "dir",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")


def source_only(rows):
    """Keep only the source model per run (training-side comparison)."""
    return [r for r in rows if r["method"] == "source"]


def plot_degradation(rows, out_png):
    rows = source_only(rows)
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2), sharex=True)
    order = STYLE + DETAIL
    for ax, shift in zip(axes.flat, order):
        for run in ["baseline", "fmix-low", "fmix-high", "fmix-both"]:
            pts = sorted(
                (r["severity"], r["AP50"])
                for r in rows
                if r["run"] == run and r["shift"] == shift
            )
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "o-", color=COLORS[run], label=run, lw=1.6, ms=4)
        fam = "style family" if shift in STYLE else "detail family"
        ax.set_title(f"{shift} ({fam})", fontsize=10)
        ax.set_ylim(0, 0.85)
        ax.grid(alpha=0.3)
        if ax in axes[:, 0]:
            ax.set_ylabel("AP50")
        if ax in axes[-1]:
            ax.set_xlabel("severity")
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(
        "Robustness degradation vs severity (NEU-DET test, YOLOv8n)", fontsize=12
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print("wrote", out_png)


def main():
    rows = collect()
    write_csv(rows)
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    plot_degradation(rows, figdir / "fig3_degradation.png")


if __name__ == "__main__":
    main()
