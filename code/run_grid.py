"""Run the full TTA evaluation grid after baseline training.

Grid: {methods} x {clean + 8 shifts x 3 severities}, skipping runs already done.
"""

import subprocess
import sys
from pathlib import Path

import torch

WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else "runs/yolov8n_neu/weights/best.pt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "experiments/tta_base"
METHODS = "source,bn_stats,tent,sd_bn,sd_tent"
SHIFTS = "clean,brightness,gamma,contrast,lowfreq_warp,blur,noise,jpeg,defocus"
SEVS = "1,2,3"

# one ultralytics process per (method, shift) group to reuse loaded weights;
# simplest robust approach: one process per (method, shift, sev) is slow to
# reload the model each time (~3 s), acceptable (125 runs x 3 s = 6 min overhead).
jobs = []
for m in METHODS.split(","):
    jobs.append(
        [
            sys.executable,
            "code/eval_tta.py",
            "--weights",
            WEIGHTS,
            "--methods",
            m,
            "--shifts",
            SHIFTS,
            "--severities",
            SEVS,
            "--out",
            OUT,
        ]
    )
for j in jobs:
    print(">>", " ".join(j))
    subprocess.run(j, check=True)
print("grid done ->", OUT)
