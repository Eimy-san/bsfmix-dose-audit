"""Watch baseline training; when done, daemonize the FMix training run.

Done criterion: resume_train process gone OR results.csv has 100 epochs.
"""

import os
import re
import subprocess
import sys
import time

ROOT = "/Users/jingzeli/Documents/ScienceGuru Edu/智能制造-2"
LOG = f"{ROOT}/runs/train_resume.log"
CKPT_DIR = f"{ROOT}/runs/detect/runs/yolov8n_neu/weights"
FMIX_LOG = f"{ROOT}/runs/train_fmix.log"


def alive():
    r = subprocess.run(["pgrep", "-f", "resume_train"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def epochs_done():
    import re

    try:
        s = open(LOG, errors="ignore").read().replace("\r", "\n")
        eps = [int(m.group(1)) for m in re.finditer(r"^\s*(\d+)/100", s, re.M)]
        return max(eps) if eps else 0
    except FileNotFoundError:
        return 0


def fmix_done():
    try:
        s = open(FMIX_LOG, errors="ignore").read().replace("\r", "\n")
        eps = [int(m.group(1)) for m in re.finditer(r"^\s*(\d+)/100", s, re.M)]
        return max(eps) if eps else 0
    except FileNotFoundError:
        return 0


def main():
    print(f"watching baseline (alive={alive()}, epochs~{epochs_done()})", flush=True)
    while alive():
        time.sleep(60)
    print(f"baseline finished at ~epoch {epochs_done()}", flush=True)
    time.sleep(20)  # allow final checkpoint save
    last = os.path.join(CKPT_DIR, "last.pt")
    assert os.path.exists(last), "no last.pt"
    # launch FMix training as a detached daemon
    pid = os.fork()
    if pid == 0:
        os.setsid()
        try:
            pid2 = os.fork()
        except OSError:
            os._exit(1)
        if pid2 == 0:
            fd = os.open(FMIX_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(0)
            devnull = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull, 0)
            os.chdir(ROOT)
            os.execvp(
                f"{ROOT}/.venv/bin/python",
                [
                    f"{ROOT}/.venv/bin/python",
                    "code/train.py",
                    "--model",
                    "yolov8n.pt",
                    "--device",
                    "mps",
                    "--epochs",
                    "100",
                    "--batch",
                    "16",
                    "--out",
                    "runs",
                    "--name",
                    "yolov8n_neu_fmix",
                    "--fmix",
                    "0.5",
                ],
            )
        os._exit(0)
    os.waitpid(pid, 0)
    print("FMix training launched (detached)", flush=True)
    while True:
        e = fmix_done()
        if not subprocess.run(
            ["pgrep", "-f", "train.py"], capture_output=True, text=True
        ).stdout.strip():
            print(f"FMix training ended at ~epoch {e}", flush=True)
            break
        time.sleep(60)
    print("watcher done", flush=True)


if __name__ == "__main__":
    main()
