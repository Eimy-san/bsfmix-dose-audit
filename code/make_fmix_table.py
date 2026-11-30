"""Generate the BS-FMix results LaTeX table from experiments/summary_all.csv.

Outputs paper/tables/fmix_table.tex with a \\input-able tabular body.
Severity 2 columns + clean; rows: baseline, fmix-low, fmix-high, fmix-both.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHIFTS = [
    "brightness",
    "contrast",
    "gamma",
    "lowfreq_warp",
    "blur",
    "defocus",
    "noise",
    "jpeg",
]
LABELS = ["Bright.", "Contr.", "Gamma", "Warp", "Blur", "Defoc.", "Noise", "JPEG"]
RUN_LABELS = {
    "baseline": "baseline (no FMix)",
    "fmix-low": "FMix-low",
    "fmix-high": "FMix-high",
    "fmix-both": "\\textbf{BS-FMix (low+high)}",
}
RUN_ORDER = ["baseline", "fmix-low", "fmix-high", "fmix-both"]


def main():
    rows = list(csv.DictReader(open(ROOT / "experiments" / "summary_all.csv")))
    # only source-model rows (no test-time adaptation)
    data = {}
    for r in rows:
        if r["method"] != "source":
            continue
        run, shift, sev = r["run"], r["shift"], int(r["severity"])
        if shift == "clean":
            data.setdefault(run, {})["clean"] = float(r["AP50"])
        elif sev == 2:
            data.setdefault(run, {})[shift] = float(r["AP50"])

    lines = []
    for run in RUN_ORDER:
        if run not in data:
            continue
        d = data[run]
        cells = [f"{d['clean']:.3f}"]
        cells += [f"{d[s]:.3f}" if s in d else "---" for s in SHIFTS]
        lines.append(f"{RUN_LABELS[run]} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    out = ROOT / "paper" / "tables"
    out.mkdir(exist_ok=True)
    # write the COMPLETE table* environment: \input-ing a bare tabular body
    # across file boundaries breaks booktabs' \bottomrule alignment
    tex = (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Shift robustness of the training-side variants "
        "(NEU-DET test, AP50, severity 2; no test-time adaptation). The "
        "band ablation shows that augmentation-induced robustness is "
        "frequency-band localized: low-band mixing helps style shifts but "
        "hurts detail shifts, high-band mixing partially reverses the "
        "pattern, and the band-selective combination (BS-FMix) covers both "
        "families without clean-set regression.}\\label{tab:fmix}\n\\small\n"
        "\\setlength{\\tabcolsep}{4.5pt}\n"
        "\\begin{tabular}{lccccccccc}\n\\toprule\n"
        "Model & Clean & Bright. & Contr. & Gamma & Warp & Blur & Defoc. "
        "& Noise & JPEG \\\\\n\\midrule\n" + body + "\n\\bottomrule\n"
        "\\end{tabular}\n\\end{table*}\n"
    )
    (out / "fmix_table.tex").write_text(tex)
    print(body)


if __name__ == "__main__":
    main()
