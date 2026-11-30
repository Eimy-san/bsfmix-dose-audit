"""Generate revision-paper tables and the per-shift delta figure from the
frozen matrix summaries (experiments/matrix_e_summary_val.json and _test.json).
Every number is read from the audited summary; nothing is hand-typed.

Usage: python code/make_revision_tables.py
Writes: paper/sn/table_main.tex, paper/sn/table_conditions.tex,
        paper/sn/table_test.tex, paper/figures/fig3_revision_deltas.png/.pdf
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = [
    ("none", r"baseline (none)"),
    ("soft-visible", r"soft, visibility-gated"),
    ("soft-matched", r"soft, box-blind matched"),
    ("soft-free", r"soft, free (marginal budget)"),
    ("both", r"hard swap, low+high"),
    ("low", r"hard swap, low band"),
    ("high", r"hard swap, high band"),
    ("fact-as-partial", r"FACT partial square"),
    ("found-pfa", r"FOUND-style PFA (U(0,1))"),
    ("apr-p", r"full-spectrum amp.\ swap"),
    ("pasta", r"PASTA-style port"),
    ("spatial", r"spatial mix comparator"),
]
SHIFTS = [
    ("clean", "clean"),
    ("brightness_s2", "brightness"),
    ("gamma_s2", "gamma"),
    ("contrast_s2", "contrast"),
    ("lowfreq_warp_s2", "low-freq warp"),
    ("blur_s2", "blur"),
    ("noise_s2", "noise"),
    ("jpeg_s2", "JPEG"),
    ("defocus_s2", "defocus"),
]
CORRUPTIONS = [c for c, _ in SHIFTS if c != "clean"]


def load(split):
    p = Path(f"experiments/matrix_e_summary_{split}.json")
    return json.load(open(p))


def per_seed(arm, split="val", metric="AP50:95", cond=None):
    s = load(split)
    rows = s["arms"][arm]["per_seed"]
    if cond is None:
        return [r["metrics"][metric]["severity2_mean"] for r in rows]
    return [r["metrics"][metric]["conditions"][cond] for r in rows]


def fmt(v):
    return f"{100 * v:.1f}"


def main_table():
    s = load("val")
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Main results on the staged NEU-DET source validation split:"
        r" clean AP50:95 and the mean over the eight severity-2 corruptions"
        r" (equal weights) for AP50:95, each as mean $\pm$ per-seed sample SD"
        r" across three independent training seeds (0, 13, 29), plus the AP50"
        r" severity-2 mean and the mean paired deltas against the baseline"
        r" arm at the same seed. No significance tests are applied;"
        r" seeds are the units of replication.}\label{tab:main}",
        r"\centering",
        r"\resizebox{0.98\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Arm & Clean & AP50:95 sev.-2 & AP50 sev.-2 & $\Delta$ AP50:95 & $\Delta$ AP50 \\",
        r" & & \multicolumn{2}{c}{(mean $\pm$ SD, three seeds)} & & \\",
        r"\midrule",
    ]
    base = np.array(per_seed("none"))
    base50 = np.array(per_seed("none", metric="AP50"))
    for arm, label in ARMS:
        clean = np.array(per_seed(arm, cond="clean"))
        s2 = np.array(per_seed(arm))
        s2_50 = np.array(per_seed(arm, metric="AP50"))
        d95 = (s2 - base).mean()
        d50 = (s2_50 - base50).mean()
        lines.append(
            f"{label} & {fmt(clean.mean())}$\\pm${100 * clean.std(ddof=1):.1f} & "
            f"{fmt(s2.mean())}$\\pm${100 * s2.std(ddof=1):.1f} & {fmt(s2_50.mean())} & "
            f"{100 * d95:+.1f} & {100 * d50:+.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(lines)


def conditions_table():
    s = load("val")
    short = {
        "baseline (none)": "base",
        "soft, visibility-gated": "vis-gate",
        "soft, box-blind matched": "vis-blind",
        "soft, free (marginal budget)": "soft-free",
        "hard swap, low+high": "low+high",
        "hard swap, low band": "low",
        "hard swap, high band": "high",
        "FACT partial square": "FACT-p",
        "FOUND-style PFA (U(0,1))": "FOUND",
        "full-spectrum amp.\ swap": "APR",
        "PASTA-style port": "PASTA",
        "spatial mix comparator": "spatial",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\caption{AP50:95 per corruption at severity 2 (mean over three"
        r" training seeds) on the staged source validation split, transposed"
        r" for readability (rows: corruptions; columns: arms)."
        r" Bold marks the best arm per corruption.}\label{tab:conditions}",
        r"\centering",
        r"\resizebox{0.98\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(ARMS) + "}",
        r"\toprule",
        "Corruption & " + " & ".join(short[a[1]] for a in ARMS) + r" \\",
        r"\midrule",
    ]
    vals = {}
    for cond, label in SHIFTS:
        row = []
        for arm, _ in ARMS:
            v = np.mean(per_seed(arm, cond=cond))
            vals[(cond, arm)] = v
            row.append(v)
        best = max(row)
        cells = []
        for v in row:
            cell = f"{100 * v:.1f}"
            if v == best:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    s2 = []
    for arm, _ in ARMS:
        v = np.mean(per_seed(arm))
        vals[("sev2mean", arm)] = v
        s2.append(v)
    best = max(s2)
    cells = [
        f"{100 * v:.1f}" if v != best else r"\textbf{" + f"{100 * v:.1f}" + "}"
        for v in s2
    ]
    lines.append(r"\midrule")
    lines.append("Sev.-2 mean & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(lines), vals


def test_table():
    s = load("test")
    short_labels = {
        "baseline (none)": "base",
        "soft, visibility-gated": "vis-gate",
        "soft, box-blind matched": "vis-blind",
        "soft, free (marginal budget)": "soft-free",
        "hard swap, low+high": "low+high",
        "hard swap, low band": "low",
        "hard swap, high band": "high",
        "FACT partial square": "FACT-p",
        "FOUND-style PFA (U(0,1))": "FOUND",
        "full-spectrum amp.\\ swap": "APR",
        "PASTA-style port": "PASTA",
        "spatial mix comparator": "spatial",
    }
    lines = [
        r"\begin{table}[t]",
        r"\caption{Held-out test split (not used for any selection;"
        r" reported after the validation-based findings were fixed):"
        r" clean AP50:95, severity-2 mean with per-seed sample SD, and the"
        r" mean paired delta against the baseline arm (three seeds).}"
        r"\label{tab:test}",
        r"\centering",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Arm & Clean & Sev.-2 mean & SD (clean) & SD (sev.-2) & $\Delta$ sev.-2 \\",
        r"\midrule",
    ]
    base_t = np.array(per_seed("none", split="test"))
    for arm, label in ARMS:
        clean_v = np.array(per_seed(arm, split="test", cond="clean"))
        s2v = np.array(per_seed(arm, split="test"))
        lines.append(
            f"{short_labels[label]} & {fmt(clean_v.mean())} & {fmt(s2v.mean())} & "
            f"{100 * clean_v.std(ddof=1):.1f} & {100 * s2v.std(ddof=1):.1f} & "
            f"{100 * (s2v - base_t).mean():+.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def delta_figure():
    arms_plot = [
        ("both", "hard swap low+high", "#2b6cb0"),
        ("soft-free", "soft amplitude mix", "#276749"),
        ("apr-p", "full-spectrum amp. swap", "#c05621"),
        ("spatial", "spatial mix", "#718096"),
    ]
    base = np.mean(per_seed("none", cond=None))
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=200)
    x = np.arange(len(CORRUPTIONS))
    width = 0.2
    for i, (arm, label, color) in enumerate(arms_plot):
        vals = [
            100 * (np.mean(per_seed(arm, cond=c)) - np.mean(per_seed("none", cond=c)))
            for c in CORRUPTIONS
        ]
        ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [l for _, l in SHIFTS if _ != "clean"], fontsize=8, rotation=20, ha="right"
    )
    ax.set_ylabel(r"$\Delta$ AP50:95 vs. baseline (points, severity 2)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    out = Path("paper/figures/fig3_revision_deltas")
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out}.png/.pdf")


def main():
    outdir = Path("paper/sn")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "table_main.tex").write_text(main_table() + "\n")
    cond_tex, _ = conditions_table()
    (outdir / "table_conditions.tex").write_text(cond_tex + "\n")
    (outdir / "table_test.tex").write_text(test_table() + "\n")
    delta_figure()
    print("tables written to", outdir)


if __name__ == "__main__":
    main()
