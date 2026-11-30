"""NEU-DET shift evaluation on one verified stream, source-only by default.

Use a trusted local .pt checkpoint and a YOLO tree ROOT/SPLIT/{images,labels}.
Each image needs a matching .txt; an existing empty label denotes background.
TTA is a separate, opt-in diagnostic: adapt per frame, then predict on that
frame's shifted view (input alignment also transforms the prediction view).
"""

import argparse
import hashlib
import json
import math
import os
import re
import time
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path

if __name__ == "__main__":
    # Set before detector_io imports Ultralytics.
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import numpy as np
import torch
from PIL import Image

import detector_io
import prepare_revision_data
import shift_suite
import tta_methods
from detector_io import (
    CLS_NAMES,
    coco_eval,
    eval_provenance,
    eval_weights_identity,
    file_identity,
    load_model,
    new_eval_run,
    predict,
    preprocess,
    save_eval_json,
    unletterbox,
)
from prepare_revision_data import (
    FORMATS,
    SIDECARS,
    check_image,
    decode_label,
    plain_filename,
    verify_stage,
)
from shift_suite import ALL_SHIFTS, SHIFT_SEED_SCHEME, apply_shift
from tta_methods import METHODS, TTAMethod

OUT = Path("experiments/tta")
ALIGN_METHODS = ("align_affine", "align_hist")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def record_hash(rows):
    return sha256(
        json.dumps(
            rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    )


def split_files(root, split, role, suffixes):
    directory = root / split / role
    if (
        directory.parent.is_symlink()
        or directory.is_symlink()
        or not directory.is_dir()
    ):
        raise ValueError(f"Expected a real directory: {directory}")
    paths, seen = {}, set()
    for path in sorted(directory.iterdir()):
        if path.name in SIDECARS and path.is_file() and not path.is_symlink():
            continue
        if (
            path.is_symlink()
            or not path.is_file()
            or not plain_filename(path.name)
            or path.suffix.lower() not in suffixes
        ):
            raise ValueError(f"Unexpected file or directory in {role}: {path}")
        key = path.stem.casefold()
        if key in seen:
            raise ValueError(f"Duplicate {role} stem (case-insensitive): {path}")
        seen.add(key)
        paths[path.stem] = path
    return paths


def file_record(path, root, data):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256(data),
        "size_bytes": len(data),
    }


def prepare_split(root, split, limit, seed):
    """Inventory the entire split; retain verified pixels and label bytes for the stream."""
    images = split_files(root, split, "images", FORMATS)
    labels = split_files(root, split, "labels", {".txt"})
    if not images:
        raise ValueError(f"No evaluation images in {root / split / 'images'}")
    for stem, path in images.items():
        if stem not in labels or labels[stem].name != f"{stem}.txt":
            raise ValueError(
                f"Missing label for {path}: expected {root / split / 'labels' / (stem + '.txt')}"
            )
    if labels.keys() - images.keys():
        extra = min(labels.keys() - images.keys())
        raise ValueError(f"Orphan label without a matching image: {labels[extra]}")

    ordered = list(images)
    order = np.random.default_rng(seed).permutation(len(ordered))
    selected = [ordered[i] for i in (order[:limit] if limit else order)]
    selected_set = set(selected)
    frames, records = {}, {}
    for stem, path in images.items():
        raw = path.read_bytes()
        try:
            check_image(Image, raw, path.suffix.lower())
            gray = cv2.imdecode(
                np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
            )
            if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
                raise ValueError("expected an 8-bit grayscale decode")
        except (
            OSError,
            ValueError,
            SyntaxError,
            cv2.error,
            Image.DecompressionBombWarning,
            Image.DecompressionBombError,
        ) as exc:
            raise ValueError(f"Cannot decode image {path}: {exc}") from exc

        label_path = labels[stem]
        label = label_path.read_bytes()
        try:
            decode_label(label, len(CLS_NAMES))
        except ValueError as exc:
            raise ValueError(f"Invalid label {label_path}: {exc}") from exc

        records[stem] = {
            "image": file_record(path, root, raw),
            "label": file_record(label_path, root, label),
            "gray_shape_hw": list(gray.shape),
            "gray_sha256": sha256(gray.tobytes()),
        }
        if stem in selected_set:
            frames[stem] = (path, gray, label)
    return (
        tuple(frames[n] for n in selected),
        list(records.values()),
        [records[n] for n in selected],
    )


def stream_gt(frames):
    gt = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLS_NAMES)],
    }
    # Match detector_io.build_gt_coco's legacy image IDs, label order and float math.
    for iid, (path, gray, label) in enumerate(
        sorted(frames, key=lambda row: row[0]), 1
    ):
        h, w = gray.shape
        gt["images"].append(
            {"id": iid, "file_name": path.name, "width": w, "height": h}
        )
        # The validator treats only LF as a row separator.
        for line in label.decode("utf-8").split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = map(float, line.split())
            gt["annotations"].append(
                {
                    "id": len(gt["annotations"]) + 1,
                    "image_id": iid,
                    "category_id": int(c) + 1,
                    "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h],
                    "area": bw * bh * w * h,
                    "iscrowd": 0,
                }
            )
    return gt


def score_stream(gt, dets, names):
    if any(dets.values()):
        return coco_eval(gt, dets, names)

    # COCO.loadRes cannot load an empty list; build its empty result index instead.
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth, result = COCO(), COCO()
    truth.dataset = gt
    result.dataset = truth.dataset.copy()
    result.dataset["annotations"] = []
    truth.createIndex()
    result.createIndex()
    ev = COCOeval(truth, result, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR100")
    return {key: float(ev.stats[i]) for key, i in zip(keys, (0, 1, 2, 3, 4, 5, 8))}


def make_shifted_stream(frames, shift, sev):
    inputs, evidence = [], []
    for path, gray, _ in frames:
        img = (
            gray
            if shift == "clean"
            else apply_shift(shift, gray.copy(), sev, key=path.stem)
        )
        if img is None or img.shape != gray.shape or img.dtype != np.uint8:
            raise ValueError(f"Invalid grayscale output from shift {shift} for {path}")
        inputs.append((path, img))
        evidence.append([path.name, list(img.shape), sha256(img.tobytes())])
    return inputs, evidence


def build_alignment_reference(root, sigma):
    from sd_align import gaussian_blur

    frames, inventory, _ = prepare_split(root, "train", 0, 0)
    pixels = np.concatenate(
        [
            gaussian_blur(gray, sigma).ravel()
            for _, gray, _ in sorted(frames, key=lambda row: row[0])
        ]
    )
    hist = np.bincount(pixels, minlength=256)
    stats = {
        "mean": float(pixels.mean()),
        "std": float(pixels.std() + 1e-6),
        "hist": hist.astype(np.float64) / hist.sum(),
        "sigma": sigma,
    }
    return stats, {
        "split": "train",
        "samples": inventory,
        "sha256": record_hash(inventory),
    }


@contextmanager
def alignment_reference(stats):
    from sd_align import REF

    previous = dict(REF)
    REF.update(stats)
    try:
        yield
    finally:
        REF.clear()
        REF.update(previous)


def make_method(name, args):
    if name == "source":
        return None
    if name in ALIGN_METHODS:
        from sd_align import AlignMethod

        return AlignMethod(mode=name.removeprefix("align_"), sigma=args.align_sigma)
    return TTAMethod(
        name,
        blur_sigma=args.blur_sigma,
        bn_momentum=args.bn_momentum,
        tent_lr=args.tent_lr,
        tent_tau=args.tent_tau,
    )


def resolve_device(requested):
    if requested == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cpu":
        return requested
    if requested == "mps" and torch.backends.mps.is_available():
        return requested
    if re.fullmatch(r"cuda(?::[0-9]+)?", requested) and torch.cuda.is_available():
        index = int(requested.partition(":")[2] or 0)
        if index < torch.cuda.device_count():
            return f"cuda:{index}"
    raise ValueError(f"Unavailable or invalid --device: {requested}")


def run_one(weights, method, inputs, device):
    # A fresh model also resets flags, counters, gradients and non-state_dict caches.
    if eval_weights_identity(weights["path"]) != weights:
        raise ValueError("Checkpoint changed since the run was prepared")
    _, net = load_model(weights["path"])
    if eval_weights_identity(weights["path"]) != weights:
        raise ValueError("Checkpoint changed while loading")
    if not isinstance(net, torch.nn.Module):
        raise TypeError("Checkpoint did not load a PyTorch model")
    net.to(device).eval().requires_grad_(False)
    if getattr(method, "predict_with_batch_stats", False):
        method.enable_bse(net)
    dets = {}
    t0 = time.perf_counter()
    for p, img in inputs:
        img = img.copy()
        transform = getattr(method, "transform_image", None)
        if transform is not None:
            img = transform(img)
        x, orig, r, dx, dy = preprocess(img, device)
        if method is not None:
            method.adapt_image(net, x)
        xy, sc, cl = predict(net, x)
        if (
            not np.isfinite(xy).all()
            or not np.isfinite(sc).all()
            or np.any((cl < 0) | (cl >= len(CLS_NAMES)))
        ):
            raise ValueError(f"Invalid NEU detections for {p}")
        xy = unletterbox(xy, r, dx, dy, orig.shape[1], orig.shape[0])
        dets[p.stem] = [
            [float(a), float(b), float(c), float(d), float(s), int(k)]
            for (a, b, c, d), s, k in zip(xy, sc, cl)
        ]
    return dets, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="trusted local .pt file")
    ap.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="NEU YOLO root (data.yaml path is not used)",
    )
    ap.add_argument("--split", required=True, choices=("train", "val", "test"))
    ap.add_argument(
        "--methods",
        default="source",
        help="default: source; TTA requires --allow-adaptation",
    )
    ap.add_argument(
        "--allow-adaptation",
        action="store_true",
        help="opt in to diagnostic TTA methods",
    )
    ap.add_argument("--shifts", default="clean")
    ap.add_argument("--severities", default="1")
    ap.add_argument("--blur-sigma", type=float, default=8.0)
    ap.add_argument("--bn-momentum", type=float, default=0.1)
    ap.add_argument("--tent-lr", type=float, default=1e-4)
    ap.add_argument("--tent-tau", type=float, default=0.05)
    ap.add_argument("--align-sigma", type=float, default=4.0)
    ap.add_argument(
        "--limit", type=int, default=0, help="stream prefix after shuffling; 0 = all"
    )
    ap.add_argument(
        "--device", default="auto", help="auto (MPS or CPU), cpu, mps, cuda or cuda:N"
    )
    ap.add_argument("--out", default=str(OUT), help="parent for new run directories")
    ap.add_argument("--run-id", help="new directory name; defaults to a unique ID")
    ap.add_argument("--tag-prefix", default="")
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument(
        "--expect-stream-sha256",
        help="fail unless the ordered stream matches a prior run",
    )
    args = ap.parse_args(argv)

    methods = [s.strip() for s in args.methods.split(",")]
    shifts = [s.strip() for s in args.shifts.split(",")]
    align = any(m in ALIGN_METHODS for m in methods)
    adapting = any(m != "source" for m in methods)
    if len(set(methods)) != len(methods) or any(
        m not in (*METHODS, *ALIGN_METHODS) for m in methods
    ):
        ap.error(
            "--methods must list unique choices from "
            + ",".join((*METHODS, *ALIGN_METHODS))
        )
    if adapting and not args.allow_adaptation:
        ap.error(
            "Main evaluation only permits source; use --allow-adaptation for TTA diagnostics"
        )
    if align and args.split == "train":
        ap.error(
            "Alignment diagnostics use train as the reference and cannot evaluate train"
        )
    if len(set(shifts)) != len(shifts) or any(
        s not in ("clean", *ALL_SHIFTS) for s in shifts
    ):
        ap.error("--shifts must list unique choices from clean," + ",".join(ALL_SHIFTS))
    if not re.fullmatch(r"[a-zA-Z0-9_-]*", args.tag_prefix):
        ap.error("--tag-prefix must contain only ASCII letters, digits, _ or -")
    if args.limit < 0 or args.stream_seed < 0:
        ap.error("--limit and --stream-seed must be non-negative")
    if args.expect_stream_sha256 is not None and not re.fullmatch(
        r"[0-9a-f]{64}", args.expect_stream_sha256
    ):
        ap.error("--expect-stream-sha256 must be a lowercase SHA256 hex digest")
    params = {
        name: getattr(args, name)
        for name in ("blur_sigma", "bn_momentum", "tent_lr", "tent_tau", "align_sigma")
    }
    if (
        not all(math.isfinite(v) for v in params.values())
        or args.blur_sigma <= 0
        or args.align_sigma <= 0
        or args.tent_lr <= 0
        or not 0 <= args.bn_momentum <= 1
        or not 0 <= args.tent_tau <= 1
    ):
        ap.error(
            "Expected finite positive sigmas and learning rate, momentum and tau in [0, 1]"
        )

    try:
        sevs = [int(s) for s in args.severities.split(",")]
        if len(set(sevs)) != len(sevs) or any(s not in (1, 2, 3) for s in sevs):
            raise ValueError("--severities must list unique choices from 1,2,3")
        root = args.data_root.expanduser().resolve(strict=True)
        weights = eval_weights_identity(args.weights)
        device = resolve_device(args.device)
        stage = root / "manifest.json"
        stage_identity = None
        if stage.exists() or stage.is_symlink() or (root / "data.local.yaml").exists():
            verify_stage(root)
            stage_identity = file_identity(stage)
        frames, inventory, selected_records = prepare_split(
            root, args.split, args.limit, args.stream_seed
        )
        stream_hash = record_hash(selected_records)
        if (
            args.expect_stream_sha256 is not None
            and args.expect_stream_sha256 != stream_hash
        ):
            raise ValueError(
                f"Stream SHA256 mismatch: expected {args.expect_stream_sha256}, got {stream_hash}"
            )
        reference_stats, reference_evidence = (
            build_alignment_reference(root, args.align_sigma) if align else (None, None)
        )
        out = new_eval_run(Path(args.out).expanduser().resolve(), args.run_id)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))

    scripts = [
        __file__,
        detector_io.__file__,
        prepare_revision_data.__file__,
        shift_suite.__file__,
    ]
    if adapting:
        scripts.append(tta_methods.__file__)
    if align:
        scripts.append(str(Path(__file__).with_name("sd_align.py")))
    manifest = eval_provenance(
        out,
        weights,
        root,
        [p for p, _, _ in frames],
        args.limit,
        args.stream_seed,
        device,
        scripts,
    )
    manifest.update(
        {
            "protocol": "neu_tta_diagnostic" if adapting else "neu_source_evaluation",
            "split": args.split,
            "staging_manifest": stage_identity,
            "corruption_seed": SHIFT_SEED_SCHEME,
        }
    )
    manifest["split_inventory"] = {
        "sha256": record_hash(inventory),
        "samples": inventory,
    }
    manifest["software"]["pillow"] = version("Pillow")
    manifest["stream"].update(
        {
            "selection": "sorted filenames, NumPy default_rng permutation, then limit (0 = all)",
            "sha256": stream_hash,
            "hash_scheme": "SHA256 of ordered split_inventory sample records (JSON sorted keys, compact, ASCII)",
        }
    )
    manifest["detector"].update(
        {
            "nms_mode": "class_aware",
            "decode": "OpenCV IMREAD_GRAYSCALE, then gray replicated to RGB",
        }
    )
    manifest["evaluation"].update(
        {
            "categories": CLS_NAMES,
            "AP50:95": "AP alias (COCO bbox stats[0], IoU 0.50:0.05:0.95, all areas, maxDets=100; -1 if undefined)",
            "empty_predictions": "COCOeval on an empty result index; AP is 0 with eligible GT, -1 when undefined",
            "runtime_s": "frame loop only; excludes decoding, shift generation, model loading and COCO evaluation",
        }
    )
    if adapting:
        params["tent_steps"] = 1
        manifest["adaptation_parameters"] = params
    if reference_evidence is not None:
        reference_evidence["ema"] = 0.1
        reference_evidence["warmup"] = 5
        manifest["alignment_reference"] = reference_evidence

    groups = {}
    for shift in shifts:
        for sev in (0,) if shift == "clean" else sevs:
            suffix = f"{shift}_s{sev}" if sev else shift
            groups[shift, sev] = [
                {
                    "method": method,
                    "shift": shift,
                    "severity": sev,
                    "inputs": f"inputs_{suffix}.json",
                    "detections": f"dets_{args.tag_prefix}{method}_{suffix}.json",
                    "metrics": f"metrics_{args.tag_prefix}{method}_{suffix}.json",
                }
                for method in methods
            ]
    manifest["conditions"] = [
        condition for group in groups.values() for condition in group
    ]
    gt = stream_gt(frames)
    names = [p.stem for p, _, _ in frames]
    save_eval_json(out / "manifest.json", manifest)
    save_eval_json(out / "gt.json", gt)
    print(f"[neu/{args.split}] output: {out}; stream_sha256={stream_hash}", flush=True)

    with (
        alignment_reference(reference_stats)
        if reference_stats is not None
        else nullcontext()
    ):
        for (shift, sev), group in groups.items():
            inputs, evidence = make_shifted_stream(frames, shift, sev)
            input_hash = record_hash(evidence)
            save_eval_json(
                out / group[0]["inputs"],
                {
                    "shift": shift,
                    "severity": sev,
                    "stream_sha256": stream_hash,
                    "sha256": input_hash,
                    "columns": ["filename", "gray_shape_hw", "gray_sha256"],
                    "frames": evidence,
                },
            )
            for condition in group:
                name = condition["method"]
                dets, runtime = run_one(
                    weights, make_method(name, args), inputs, device
                )
                scores = score_stream(gt, dets, names)
                metrics = {
                    **scores,
                    "AP50:95": scores["AP"],
                    "runtime_s": runtime,
                    "n_images": len(names),
                    "stream_sha256": stream_hash,
                    "input_stream_sha256": input_hash,
                }
                save_eval_json(out / condition["detections"], dets)
                save_eval_json(out / condition["metrics"], metrics)
                print(
                    f"[{name}/{shift}/{sev}] AP50={metrics['AP50']:.4f} AP50:95={metrics['AP']:.4f} ({runtime:.1f}s)"
                )
    save_eval_json(
        out / "complete.json",
        {"status": "complete", "n_conditions": len(manifest["conditions"])},
    )


if __name__ == "__main__":
    main()
