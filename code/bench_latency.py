"""Paired, batch-1 NEU-DET latency: source, FMix, SD-BN and SD-Tent.

Use local, trusted .pt checkpoints and a fresh JSON output path.
"""

import argparse
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import median

if __name__ == "__main__":
    # Ultralytics reads these during import, before validating CLI paths.
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import torch

from detector_io import (
    CONF,
    DATA_ROOT,
    IMGSZ,
    IOU_NMS,
    MAX_DET,
    eval_image_stream,
    eval_weights_identity,
    file_identity,
    load_model,
    predict,
    preprocess,
)
from tta_methods import METHODS, TTAState

ARMS = {
    "source": ("baseline", "source"),
    "fmix": ("fmix", "source"),
    "sd_bn": ("baseline", "sd_bn"),
    "sd_tent": ("baseline", "sd_tent"),
}


def resolve_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable")
        return torch.device("mps")
    if re.fullmatch(r"cuda(?::[0-9]+)?", requested):
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        index = int(requested.split(":", 1)[1]) if ":" in requested else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is not visible")
        return torch.device("cuda", index)
    raise ValueError("--device must be auto, cpu, mps, cuda or cuda:N")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def process_frame(net, method, path, device):
    x, *_ = preprocess(path, device)
    method.adapt_image(net, x)
    predict(net, x)


def measure_arm(weight_path, method_name, images, warmup_images, device):
    _, net = load_model(weight_path)
    if not isinstance(net, torch.nn.Module):
        raise TypeError(f"{weight_path} did not load a PyTorch module")
    net.to(device).float().eval().requires_grad_(False)
    method = METHODS[method_name]()
    state = TTAState(net) if method_name != "source" else None
    for path in warmup_images:
        process_frame(net, method, path, device)
    synchronize(device)
    if state is not None:
        with torch.no_grad():
            state.restore()
        net.zero_grad(set_to_none=True)

    samples = []
    for i, path in enumerate(images):
        synchronize(device)
        start = time.perf_counter_ns()
        process_frame(net, method, path, device)
        synchronize(device)
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
        samples.append({"image_index": i, "ms": elapsed_ms})
    return samples


def summarize(values):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * 0.95
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    p95 = ordered[lower] + (rank - lower) * (ordered[upper] - ordered[lower])
    return {"n": len(ordered), "median_ms": median(ordered), "p95_ms": p95}


def write_new_json(out, result):
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(payload)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-weights", "--weights", required=True, type=Path)
    ap.add_argument("--fmix-weights", required=True, type=Path)
    ap.add_argument("--device", default="auto", help="auto, cpu, mps, cuda or cuda:N")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--n", type=int, default=60, help="maximum number of test images")
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5, help="untimed frames per arm/run")
    ap.add_argument(
        "--repeats", type=int, default=1, help="paired runs of all four arms"
    )
    ap.add_argument(
        "--out", required=True, type=Path, help="new JSON path (no overwrite)"
    )
    args = ap.parse_args(argv)

    if min(args.n, args.warmup, args.repeats) < 1 or args.stream_seed < 0:
        ap.error(
            "--n, --warmup and --repeats must be positive; --stream-seed must be non-negative"
        )
    out = args.out.expanduser()
    if out.exists() or out.is_symlink():
        ap.error(f"output already exists: {out}")
    try:
        device = resolve_device(args.device)
        weights = {
            "baseline": eval_weights_identity(args.baseline_weights),
            "fmix": eval_weights_identity(args.fmix_weights),
        }
        if weights["baseline"]["sha256"] == weights["fmix"]["sha256"]:
            raise ValueError("baseline and FMix checkpoints must differ")
        root = args.data_root.expanduser().resolve(strict=True)
        images = eval_image_stream(root / "test" / "images", args.n, args.stream_seed)
        image_manifest = [
            {"relative_path": p.relative_to(root).as_posix(), **file_identity(p)}
            for p in images
        ]
    except (OSError, ValueError) as exc:
        ap.error(str(exc))

    warmup_indices = [i % len(images) for i in range(args.warmup)]
    warmup_images = [images[i] for i in warmup_indices]
    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "device_requested": args.device,
        "cuda_device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "software": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "torchvision": version("torchvision"),
            "ultralytics": version("ultralytics"),
            "opencv": cv2.__version__,
            "numpy": version("numpy"),
        },
        "code": {
            name: file_identity(Path(__file__).with_name(name))
            for name in ("bench_latency.py", "detector_io.py", "tta_methods.py")
        },
        "weights": weights,
        "stream": {
            "dataset_root": str(root),
            "split": "test",
            "selection": "sorted JPGs, NumPy default_rng permutation, then prefix",
            "seed": args.stream_seed,
            "requested_n": args.n,
            "images": image_manifest,
            "warmup_image_indices": warmup_indices,
        },
        "protocol": {
            "batch_size": 1,
            "precision": "float32",
            "image_size": IMGSZ,
            "confidence_threshold_exclusive": CONF,
            "nms_iou_threshold": IOU_NMS,
            "max_detections": MAX_DET,
            "boundary": (
                "wall-clock from before grayscale JPEG decode through preprocess/device "
                "transfer, online adaptation (if any), prediction, class-aware NMS, "
                "and CPU array output in letterbox coordinates"
            ),
            "exclusions": "checkpoint load, warmup, state reset, unletterbox, metrics and output I/O",
            "file_cache": "inputs hashed before timing; this is not a cold disk test",
            "synchronization": "selected accelerator immediately before start and before stop",
            "state": "fresh checkpoint per arm/repeat; restore BN state after warmup",
            "aggregation": "all measured frames across repeats, separately per arm",
            "p95": "linear interpolation at zero-based sorted rank 0.95*(n-1)",
        },
        "repeats": args.repeats,
        "execution_order": [],
        "arms": {
            name: {"weights": weight_key, "method": method, "trials": []}
            for name, (weight_key, method) in ARMS.items()
        },
    }

    order = list(ARMS)
    for i in range(args.repeats):
        offset = i % len(order)
        trial_order = order[offset:] + order[:offset]
        result["execution_order"].append(trial_order)
        for name in trial_order:
            arm = result["arms"][name]
            samples = measure_arm(
                weights[arm["weights"]]["path"],
                arm["method"],
                images,
                warmup_images,
                device,
            )
            arm["trials"].append({"repeat": i + 1, "samples": samples})

    for arm in result["arms"].values():
        arm["summary"] = summarize(
            sample["ms"] for trial in arm["trials"] for sample in trial["samples"]
        )
    try:
        write_new_json(out, result)
    except FileExistsError:
        ap.error(f"output already exists: {out}")
    for name, arm in result["arms"].items():
        summary = arm["summary"]
        print(
            f"{name}: median {summary['median_ms']:.2f}, p95 {summary['p95_ms']:.2f} ms ({device})"
        )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
