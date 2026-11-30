"""Paired NEU-DET pilot: compare source and multi-view fusion on the same inputs."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import shift_suite
import wbf_tta

from detector_io import (
    DATA_ROOT,
    build_gt_coco,
    coco_eval,
    eval_image_stream,
    eval_provenance,
    eval_weights_identity,
    load_model,
    new_eval_run,
    predict,
    preprocess,
    save_eval_json,
    unletterbox,
)
from shift_suite import ALL_SHIFTS, SHIFT_SEED_SCHEME, apply_shift
from wbf_tta import make_variant, variants_for, wbf_merge

WEIGHTS = "runs/detect/runs/yolov8n_neu/weights/best.pt"
OUT = Path("experiments/wbf_pilot")
WEIGHT_MAP = {
    "orig": 1.0,
    "gamma_dn": 0.8,
    "gamma_up": 0.8,
    "clahe": 0.8,
    "unsharp": 0.8,
}
FUSION_IOU = 0.55
INTERPRETATION = (
    "The one-view clean WBF path is an identity/control, not a test of style adaptation. "
    "Compare only the paired source and WBF results from the same shift, severity and stream."
)


def detection_rows(boxes):
    return [
        [float(a), float(b), float(c), float(d), float(s), int(k)]
        for a, b, c, d, s, k in boxes
    ]


def predict_pair(net, device, images, shift, sev, views):
    source, fused = {}, {}
    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot decode selected image: {p}")
        if shift != "clean":
            img = apply_shift(shift, img, sev, key=p.stem)
        per_view = {}
        for view in views:
            x, orig, r, dx, dy = preprocess(make_variant(img, view), device)
            xy, sc, cl = predict(net, x)
            xy = unletterbox(xy, r, dx, dy, orig.shape[1], orig.shape[0])
            per_view[view] = np.column_stack([xy, sc, cl])
        source[p.stem] = detection_rows(per_view["orig"])
        fused[p.stem] = detection_rows(
            wbf_merge(
                list(per_view.values()),
                [WEIGHT_MAP[v] for v in views],
                iou_thr=FUSION_IOU,
            )
        )
    if len(views) == 1 and source != fused:
        raise RuntimeError(
            "Single-view WBF must reproduce the source detections exactly"
        )
    return source, fused


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, epilog=INTERPRETATION)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--shifts", default="clean,brightness,gamma,blur,noise")
    ap.add_argument("--severities", default="2", help="for non-clean shifts only")
    ap.add_argument("--limit", type=int, default=150, help="stream prefix; 0 = all")
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT), help="parent for new run directories")
    ap.add_argument("--run-id", help="new directory name; defaults to a unique ID")
    args = ap.parse_args(argv)

    shifts = [s.strip() for s in args.shifts.split(",")]
    if len(set(shifts)) != len(shifts) or any(
        s != "clean" and s not in ALL_SHIFTS for s in shifts
    ):
        ap.error(
            "--shifts must contain unique names from clean," + ",".join(ALL_SHIFTS)
        )
    try:
        severities = [int(s) for s in args.severities.split(",")]
        if len(set(severities)) != len(severities) or any(
            s not in (1, 2, 3) for s in severities
        ):
            raise ValueError("--severities must contain unique values from 1,2,3")
        images = eval_image_stream(
            DATA_ROOT / "test" / "images", args.limit, args.stream_seed
        )
        weights = eval_weights_identity(args.weights)
        out = new_eval_run(args.out, args.run_id)
    except (ValueError, OSError) as e:
        ap.error(str(e))

    conditions = []
    for shift in shifts:
        views = variants_for(shift)
        for sev in [0] if shift == "clean" else severities:
            tag = f"{shift}_s{sev}"
            conditions.append(
                {
                    "shift": shift,
                    "severity": sev,
                    "variants": views,
                    "weights": [WEIGHT_MAP[v] for v in views],
                    **{
                        arm: {
                            "detections": f"dets_{arm}_{tag}.json",
                            "metrics": f"metrics_{arm}_{tag}.json",
                        }
                        for arm in ("source", "wbf")
                    },
                }
            )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    manifest = eval_provenance(
        out,
        weights,
        DATA_ROOT,
        images,
        args.limit,
        args.stream_seed,
        device,
        [
            __file__,
            Path(__file__).with_name("detector_io.py"),
            shift_suite.__file__,
            wbf_tta.__file__,
        ],
    )
    manifest["protocol"] = "neu_paired_wbf_pilot"
    manifest["detector"]["nms_mode"] = "source_class_aware"
    manifest["evaluation"]["categories"] = "NEU-DET source classes, not collapsed"
    manifest["corruption_seed"] = SHIFT_SEED_SCHEME
    manifest["fusion"] = {
        "method": "legacy per-class IoU-connected clustering; one input view is an identity",
        "iou_threshold_exclusive": FUSION_IOU,
        "comparison": "same image and corruption; source is the exact orig-view input to WBF",
    }
    manifest["conditions"] = conditions
    manifest["interpretation"] = INTERPRETATION
    save_eval_json(out / "manifest.json", manifest)
    print(f"[wbf] output: {out}", flush=True)
    print(f"[wbf] {INTERPRETATION}", flush=True)
    gt, names = build_gt_coco(root=DATA_ROOT, image_paths=images)
    save_eval_json(out / "gt.json", gt)
    _, net = load_model(weights["path"])
    net.to(device)

    for condition in conditions:
        shift, sev = condition["shift"], condition["severity"]
        source, fused = predict_pair(
            net, device, images, shift, sev, condition["variants"]
        )
        scores = {}
        for name, dets in (("source", source), ("wbf", fused)):
            metrics = coco_eval(gt, dets, names)
            metrics["n_images"] = len(names)
            save_eval_json(out / condition[name]["detections"], dets)
            save_eval_json(out / condition[name]["metrics"], metrics)
            scores[name] = metrics["AP50"]
        print(
            f"{shift}_s{sev}: source AP50={scores['source']:.4f}  "
            f"wbf AP50={scores['wbf']:.4f}  d={scores['wbf'] - scores['source']:+.4f}"
        )
    save_eval_json(out / "complete.json", {"status": "complete"})


if __name__ == "__main__":
    main()
