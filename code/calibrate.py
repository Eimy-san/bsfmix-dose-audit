"""Deployment calibration: re-estimate BN running statistics WITHOUT
training-time augmentation (mosaic/HSV/scale), using the exact inference
preprocessing. This closes the train/deploy preprocessing gap that makes
BN-statistics TTA unreliable for augment-trained detectors.

Usage: python code/calibrate.py --weights W --out runs/calibrated/last_calib.pt
"""

import argparse
from pathlib import Path

import torch

from detector_io import load_model, predict, preprocess
from tta_methods import find_bn_modules

DATA_ROOT = Path("data/neu_det_yolo")


def calibrate(net, images, momentum=0.05, device="cpu"):
    bns = find_bn_modules(net)
    saved = [(m, m.training, m.momentum) for m in bns]
    for m in bns:
        m.training = True
        m.momentum = momentum
    net.to(device)
    try:
        with torch.no_grad():
            for i, p in enumerate(images):
                x, *_ = preprocess(p, device)
                net(x)
                if (i + 1) % 500 == 0:
                    print(f"  calibrated {i + 1}/{len(images)}")
    finally:
        for m, t, mom in saved:
            m.training = t
            m.momentum = mom
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="runs/calibrated/calib.pt")
    ap.add_argument("--momentum", type=float, default=0.05)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    device = "cpu"
    yolo, net = load_model(args.weights)
    images = sorted((DATA_ROOT / args.split / "images").glob("*.jpg"))
    print(f"calibrating on {len(images)} images, momentum={args.momentum}")
    calibrate(net, images, args.momentum, device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(out))
    print("saved ->", out)


if __name__ == "__main__":
    main()
