"""Aggregate TTA experiment metrics into tables.

Reads experiments/<dir>/metrics_*.json named {method}_{shift}[_s{sev}].json
and emits: per-shift table (severity-averaged), family averages, CSV/JSON/MD.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

STYLE = {"brightness", "gamma", "contrast", "lowfreq_warp"}
DETAIL = {"blur", "noise", "jpeg", "defocus"}
METHOD_ORDER = ["source", "bn_stats", "tent", "sd_bn", "sd_tent"]


def collect(exp_dir: Path):
    rows = {}
    for p in sorted(exp_dir.glob("metrics_*.json")):
        m = re.match(r"metrics_(?P<tag>.+)\.json", p.name)
        tag = m.group("tag")
        d = json.loads(p.read_text())
        rows[tag] = d
    return rows


def parse_tag(tag):
    for m in sorted(METHOD_ORDER, key=len, reverse=True):
        if tag == m or tag.startswith(m + "_"):
            rest = tag[len(m) :].lstrip("_")
            if rest == "clean" or rest == "":
                return m, "clean", 0
            r = re.match(r"(.+)_s(\d)$", rest)
            if r:
                return m, r.group(1), int(r.group(2))
            return m, rest, 0
    parts = tag.split("_")
    return parts[0], "_".join(parts[1:]), 0


def table(rows, metric="AP50"):
    """methods x shifts (severity-averaged), clean separate."""
    shifts = ["clean"] + sorted({s for _, s, _ in map(parse_tag, rows)})
    shifts = (
        [s for s in shifts if s != "clean"] + ["clean"] if "clean" in shifts else shifts
    )
    methods = sorted(
        {m for m, _, _ in map(parse_tag, rows)},
        key=lambda x: METHOD_ORDER.index(x) if x in METHOD_ORDER else 99,
    )
    tab = {}
    for tag, d in rows.items():
        method, shift, sev = parse_tag(tag)
        tab.setdefault((method, shift), []).append((sev, d[metric]))
    out = {}
    for method in methods:
        line = {}
        for shift in shifts:
            vals = tab.get((method, shift), [])
            if shift == "clean":
                line[shift] = vals[0][1] if vals else None
            else:
                sevs = {s: v for s, v in vals}
                line[shift] = np.mean([sevs[s] for s in sorted(sevs)]) if sevs else None
        out[method] = line
    return out, shifts


def family_avg(out, shifts):
    style = [s for s in shifts if s in STYLE]
    detail = [s for s in shifts if s in DETAIL]
    fam = {}
    for method, line in out.items():
        sv = [line[s] for s in style if line.get(s) is not None]
        dv = [line[s] for s in detail if line.get(s) is not None]
        fam[method] = {
            "style_avg": float(np.mean(sv)) if sv else None,
            "detail_avg": float(np.mean(dv)) if dv else None,
            "clean": line.get("clean"),
        }
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="experiments/tta_base")
    ap.add_argument("--metric", default="AP50")
    args = ap.parse_args()
    rows = collect(Path(args.exp))
    if not rows:
        print("no metrics found in", args.exp)
        return
    out, shifts = table(rows, args.metric)
    fam = family_avg(out, shifts)
    hdr = "method," + ",".join(shifts) + ",style_avg,detail_avg"
    lines = [hdr]
    for method, line in out.items():
        vals = [line.get(s) for s in shifts] + [
            fam[method]["style_avg"],
            fam[method]["detail_avg"],
        ]
        lines.append(
            method + "," + ",".join("" if v is None else f"{v:.4f}" for v in vals)
        )
    txt = "\n".join(lines)
    print(txt)
    Path(args.exp, f"summary_{args.metric}.csv").write_text(txt + "\n")
    Path(args.exp, "family_avg.json").write_text(json.dumps(fam, indent=1))


if __name__ == "__main__":
    main()
