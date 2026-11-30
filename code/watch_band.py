"""Watcher: after band training runs finish, evaluate them and refresh
tables/figures. Runs as a daemon; polls for weights files, then evaluates
the model on all shifts x severities, then regenerates summary CSV/figure.

Order: wait for fmix-high best.pt -> eval -> wait for fmix-both best.pt
-> eval -> collect_results.py + make_fmix_table.py.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/Users/jingzeli/Documents/ScienceGuru Edu/智能制造-2")
PY = ROOT / ".venv/bin/python"
HIGH = ROOT / "runs/yolov8n_fmix/yolov8n_neu_high/weights/best.pt"
BOTH = ROOT / "runs/yolov8n_fmix/yolov8n_neu_both/weights/best.pt"
SHIFTS = "clean,brightness,contrast,gamma,lowfreq_warp,blur,noise,jpeg,defocus"


def wait_for(p: Path, min_size=1_000_000):
    while not (p.exists() and p.stat().st_size > min_size):
        time.sleep(60)
    # wait until training process is done to avoid eval during final epochs
    while True:
        r = subprocess.run(
            ["pgrep", "-f", "train.py --fmix"], capture_output=True, text=True
        )
        if r.returncode != 0:
            return
        time.sleep(120)


def run(cmd):
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def eval_model(weights: Path, out: str):
    run(
        [
            PY,
            "code/eval_tta.py",
            "--weights",
            weights,
            "--methods",
            "source",
            "--shifts",
            SHIFTS,
            "--severities",
            "1,2,3",
            "--out",
            f"experiments/{out}",
        ]
    )


def main():
    log = open(ROOT / "runs/watch_band.log", "a")
    sys.stdout = sys.stderr = log
    print(f"watcher start {time.ctime()}", flush=True)
    wait_for(HIGH)
    print("high weights ready", time.ctime(), flush=True)
    eval_model(HIGH, "fmix_high_all")
    wait_for(BOTH)
    print("both weights ready", time.ctime(), flush=True)
    eval_model(BOTH, "fmix_both_all")
    run([PY, "code/collect_results.py"])
    run([PY, "code/make_fmix_table.py"])
    print("watcher done", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
