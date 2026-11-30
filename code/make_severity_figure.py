"""Build fig5_severity from the val evaluations at severities 1-3.

Severity-2 metrics live in experiments/revision_v1/{arm}-s{seed};
severity-1/3 metrics in experiments/revision_v1_sev13/{arm}-s{seed}-sev13.
Exits nonzero with a clear message if expected files are missing.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = [
    ("none", "baseline", "#1a1a1a"),
    ("soft-visible", "soft, visibility-gated", "#276749"),
    ("soft-matched", "soft, box-blind matched", "#2b6cb0"),
    ("soft-free", "soft, free budget", "#805ad5"),
    ("apr-p", "APR full-spectrum swap", "#c05621"),
]
CONDS = [
    "brightness",
    "gamma",
    "contrast",
    "lowfreq_warp",
    "blur",
    "noise",
    "jpeg",
    "defocus",
]


def sev_mean(run, cond, sev):
    roots = [f"experiments/revision_v1_sev13/{run}", f"experiments/revision_v1/{run}"]
    if sev == 2:
        roots.reverse()
    for root in roots:
        p = f"{root}/metrics_source_{cond}_s{sev}.json"
        if os.path.exists(p):
            return json.load(open(p))["AP"]
    return None


def main():
    missing = []
    for arm, _, _ in ARMS:
        for seed in (0, 13, 29):
            for sev, tag in ((1, "-sev13"), (3, "-sev13")):
                run = f"{arm}-s{seed}{tag}"
                for c in CONDS:
                    if sev_mean(run, c, sev) is None:
                        missing.append((run, c, sev))
            for c in CONDS:
                if sev_mean(f"{arm}-s{seed}", c, 2) is None:
                    missing.append((f"{arm}-s{seed}", c, 2))
    if missing:
        print(f"MISSING {len(missing)} metric files, first 5: {missing[:5]}")
        sys.exit(1)
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=200)
    x = [1, 2, 3]
    for arm, label, color in ARMS:
        ys, sds = [], []
        for sev in x:
            vals = []
            for seed in (0, 13, 29):
                run = f"{arm}-s{seed}" + ("-sev13" if sev != 2 else "")
                per = [sev_mean(run, c, sev) for c in CONDS]
                vals.append(sum(per) / len(per))
            m = sum(vals) / len(vals)
            sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
            ys.append(100 * m)
            sds.append(100 * sd)
        ax.errorbar(
            x, ys, yerr=sds, fmt="o-", color=color, label=label, capsize=3, markersize=4
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["mild (1)", "moderate (2)", "severe (3)"], fontsize=8)
    ax.set_xlabel("corruption severity", fontsize=8)
    ax.set_ylabel("severity-mean AP50:95 (points)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    out = "paper/figures/fig5_severity"
    fig.savefig(out + ".png")
    fig.savefig(out + ".pdf")
    print("wrote", out)


if __name__ == "__main__":
    main()
