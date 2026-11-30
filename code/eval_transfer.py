"""Cross-dataset transfer: NEU-DET-trained detector on GC10-DET test stream.

Class-agnostic protocol: all GT boxes -> one 'defect' category; detector
predictions collapse to one category (best of the 6 source class scores).
By default NMS still groups by the original source classes; opt in to NMS
on the collapsed class with --post-collapse-nms. TTA adapts online.
"""

import argparse
import time
from pathlib import Path

import torch
import tta_methods

from detector_io import (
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
from tta_methods import TTAMethod, TTAState

GC10_ROOT = Path("data/gc10_yolo/dataset_yolo")
OUT = Path("experiments/transfer")
TRANSFER_METHODS = ("source", "bn_stats", "tent", "sd_bn", "sd_tent")
INTERPRETATION = (
    "Pooled defect-localization AP, not GC10 per-class recognition. Changes in AP "
    "do not identify a causal mechanism or establish that the domain gap is "
    "low-frequency-dominated. Compare NMS modes on the same weights and stream."
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, epilog=INTERPRETATION)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--methods", default=",".join(TRANSFER_METHODS))
    ap.add_argument("--limit", type=int, default=0, help="stream prefix; 0 = all")
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT), help="parent for new run directories")
    ap.add_argument("--run-id", help="new directory name; defaults to a unique ID")
    ap.add_argument(
        "--post-collapse-nms",
        "--class-agnostic-nms",
        action="store_true",
        help="one NMS group after class collapse, before max-detection truncation",
    )
    args = ap.parse_args(argv)

    methods = [m.strip() for m in args.methods.split(",")]
    if len(set(methods)) != len(methods) or any(
        m not in TRANSFER_METHODS for m in methods
    ):
        ap.error(
            f"--methods must be a unique comma-separated list from {','.join(TRANSFER_METHODS)}"
        )
    img_dir = GC10_ROOT / "images" / "test"
    try:
        images = eval_image_stream(img_dir, args.limit, args.stream_seed)
        weights = eval_weights_identity(args.weights)
        out = new_eval_run(args.out, args.run_id)
    except (ValueError, OSError) as e:
        ap.error(str(e))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    manifest = eval_provenance(
        out,
        weights,
        GC10_ROOT,
        images,
        args.limit,
        args.stream_seed,
        device,
        [__file__, Path(__file__).with_name("detector_io.py"), tta_methods.__file__],
    )
    manifest["protocol"] = "gc10_pooled_transfer"
    manifest["evaluation"]["categories"] = "all GC10 GT classes pooled as defect"
    manifest["detector"]["score"] = "max over source class scores per candidate"
    manifest["detector"]["nms_mode"] = (
        "post_collapse_class_agnostic"
        if args.post_collapse_nms
        else "source_class_aware"
    )
    manifest["interpretation"] = INTERPRETATION
    manifest["adaptation"] = (
        "restore checkpoint state per method; adapt then predict on each image"
    )
    runners = [TTAMethod(name) for name in methods]
    manifest["methods"] = [
        {
            "name": method.name,
            "parameters": {k: v for k, v in vars(method).items() if k != "name"},
            "metrics": f"gc10_{method.name}.json",
            "detections": f"dets_gc10_{method.name}.json",
        }
        for method in runners
    ]
    save_eval_json(out / "manifest.json", manifest)
    print(f"[gc10] output: {out}", flush=True)
    print(f"[gc10] {manifest['detector']['nms_mode']}. {INTERPRETATION}", flush=True)
    gt, names = build_gt_coco(
        "test",
        root=GC10_ROOT,
        single_class=True,
        img_dir=img_dir,
        lbl_dir=GC10_ROOT / "labels" / "test",
        image_paths=images,
    )
    save_eval_json(out / "gt.json", gt)
    _, net = load_model(weights["path"])
    net.to(device)
    state = TTAState(net)

    for method, record in zip(runners, manifest["methods"]):
        with torch.no_grad():
            state.restore()
        dets = {}
        t0 = time.perf_counter()
        for p in images:
            x, orig, r, dx, dy = preprocess(p, device)
            method.adapt_image(net, x)
            xy, sc, _ = predict(net, x, agnostic_nms=args.post_collapse_nms)
            xy = unletterbox(xy, r, dx, dy, orig.shape[1], orig.shape[0])
            dets[p.stem] = [
                [float(a), float(b), float(c), float(d), float(s), 0]
                for (a, b, c, d), s in zip(xy, sc)
            ]
        dt = time.perf_counter() - t0
        m = coco_eval(gt, dets, names, single_class=True)
        m["runtime_s"] = dt
        m["n_images"] = len(images)
        save_eval_json(out / record["detections"], dets)
        save_eval_json(out / record["metrics"], m)
        print(f"[gc10/{method.name}] AP50={m['AP50']:.4f} AP={m['AP']:.4f} ({dt:.1f}s)")
    save_eval_json(out / "complete.json", {"status": "complete"})


if __name__ == "__main__":
    main()
