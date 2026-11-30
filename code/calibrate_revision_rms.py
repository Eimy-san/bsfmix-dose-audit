"""Freeze a source-train FMix RMS budget from verified NEU staging (offline).

Uses the installed Ultralytics DetectionTrainer train loader and preprocessing
with code/train.py's data recipe, for YOLOv8n (max stride 32) and zero workers.
No model, optimizer, training loop, validation loader or remote access is needed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

from prepare_revision_data import (
    MANIFEST,
    NAMES,
    read_checked,
    regular_bytes,
    verify_stage,
)


BANDS = ("low", "high")
STRIDE = 32
RECIPE_AUG = (
    "probability",
    "soft_alpha",
    "visibility_floor",
    "low_min",
    "low_max",
    "high_inner",
    "high_outer",
)
DATA_SETTINGS = (
    "task",
    "cache",
    "fraction",
    "rect",
    "tile",
    "single_cls",
    "classes",
    "workers",
    "compile",
    "deterministic",
    "amp",
    "multi_scale",
    "mosaic",
    "close_mosaic",
    "mixup",
    "cutmix",
    "copy_paste",
    "copy_paste_mode",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "bgr",
    "augmentations",
)


def load_source(staging):
    raw = regular_bytes(staging, MANIFEST)
    # All splits are hashed for integrity, not decoded for fitting.
    verify_stage(staging)
    if raw != regular_bytes(staging, MANIFEST):
        raise ValueError("staging manifest changed during verification")
    return sha256(raw).hexdigest(), json.loads(raw)["kept"]


def partition_train(rows, seed, replay_fraction):
    """Split image-hash groups (not labels or manifest/external split indices)."""
    if not 0 < replay_fraction < 1:
        raise ValueError("--replay-fraction must be in (0, 1)")
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            groups[row["image"]["sha256"]].append(row)
    if len(groups) < 4:
        raise ValueError(
            "need at least four distinct staged train images for two donor-capable subsets"
        )

    def rank(digest):
        key = f"fmix-rms-split-v1:{seed}:{digest}".encode("ascii")
        return sha256(key).digest(), digest

    ordered = sorted(groups, key=rank)
    n_replay = min(len(ordered) - 2, max(2, int(len(ordered) * replay_fraction + 0.5)))

    def members(hashes):
        return sorted(
            (row for digest in hashes for row in groups[digest]),
            key=lambda r: r["image"]["path"],
        )

    return members(ordered[n_replay:]), members(ordered[:n_replay])


def run_seeds(seed, aug_seed):
    proposal = seed if aug_seed is None else aug_seed
    used = {seed, proposal & 0xFFFFFFFF}

    def derive(label):
        for nonce in range(2**32):
            key = f"fmix-rms-seed-v1:{seed}:{label}:{nonce}".encode("ascii")
            value = int.from_bytes(sha256(key).digest()[:4], "big")
            if value not in used:
                used.add(value)
                return value
        raise RuntimeError("could not derive a distinct seed")

    return {
        "split": seed,
        "calibration_loader": derive("calibration-loader"),
        "calibration_proposal": proposal,
        "replay_loader": derive("replay-loader"),
        "replay_proposal": derive("replay-proposal"),
        "replay_budget_draw": derive("replay-budget-draw"),
    }


def scratch_train(staging, destination, rows):
    """Isolate YOLO caches/JPEG repair from the verified input and other subset."""
    (destination / "train/images").mkdir(parents=True)
    (destination / "train/labels").mkdir()
    for row in rows:
        if row["split"] != "train":
            raise ValueError("refusing a non-train row in a calibration loader")
        for role in ("image", "label"):
            record = row[role]
            (destination / record["path"]).write_bytes(read_checked(staging, record))


def make_train_context(args, device):
    import torch
    from train import parse_args, training_overrides
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect import DetectionTrainer

    train_args, _ = parse_args(
        [
            "--imgsz",
            str(args.imgsz),
            "--batch",
            str(args.batch),
            "--device",
            str(device),
            "--workers",
            "0",
            "--no-plots",
        ]
    )
    overrides = training_overrides(
        train_args, Path("unused.pt"), Path("unused.yaml"), Path("unused/run")
    )
    cfg = get_cfg(overrides=overrides)
    # These are the only trainer attributes the three data-path methods need.
    # A stride descriptor is sufficient; no DetectionTrainer or model is initialized.
    context = SimpleNamespace(
        args=cfg,
        device=device,
        model=SimpleNamespace(stride=torch.tensor([STRIDE])),
        data={
            "names": dict(enumerate(NAMES["neu"])),
            "nc": len(NAMES["neu"]),
            "channels": 3,
        },
    )
    context.build_dataset = DetectionTrainer.build_dataset.__get__(context)
    return context


def train_batches(context, root, seed, members, trace):
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import init_seeds

    args = context.args
    args.seed = seed
    init_seeds(seed, deterministic=args.deterministic)
    loader = DetectionTrainer.get_dataloader(
        context,
        str(root / "train/images"),
        batch_size=args.batch,
        rank=-1,
        mode="train",
    )
    expected = {
        str(root / row["image"]["path"]): row["image"]["path"] for row in members
    }
    if sorted(loader.dataset.im_files) != sorted(expected):
        raise ValueError(
            "Ultralytics train dataset membership diverges from verified train subset"
        )
    transforms = loader.dataset.transforms.transforms
    trace.update(
        loader_generator_seed=loader.generator.initial_seed(),
        effective_batch=loader.batch_size,
        num_workers=loader.num_workers,
        drop_last=loader.drop_last,
        sampler=type(loader.sampler).__name__,
        transform_classes=[type(t).__name__ for t in transforms],
        albumentations_active=any(
            type(t).__name__ == "Albumentations" and t.transform is not None
            for t in transforms
        ),
        source_ids_by_batch=[],
    )
    seen = set()
    for batch in loader:
        paths = batch["im_file"]
        if any(path not in expected or path in seen for path in paths) or len(
            set(paths)
        ) != len(paths):
            raise ValueError(
                "unexpected or repeated source ID in Ultralytics train batch"
            )
        seen.update(paths)
        trace["source_ids_by_batch"].append([expected[path] for path in paths])
        if batch["img"].dtype != torch.uint8 or tuple(batch["img"].shape) != (
            len(paths),
            3,
            args.imgsz,
            args.imgsz,
        ):
            raise ValueError("unexpected Ultralytics train image dtype or shape")
        batch = DetectionTrainer.preprocess_batch(context, batch)
        yield batch["img"], batch
    if seen != expected.keys():
        raise ValueError("Ultralytics train loader did not consume the complete subset")


def rms_distribution(values):
    import numpy as np

    quantiles = (0.05, 0.25, 0.50, 0.75, 0.95)
    estimates = (
        np.quantile(values, quantiles, method="linear").tolist()
        if values
        else [None] * len(quantiles)
    )
    zeros = values.count(0.0)
    return {
        "n": len(values),
        "zero_n": zeros,
        "zero_rate": zeros / len(values) if values else None,
        "quantiles": {
            f"p{q * 100:.0f}": x for q, x in zip(quantiles, estimates, strict=True)
        },
    }


def replay_doses(cfg, batches, budget, seeds):
    from fmix import BatchAugment
    from fmix_budget import summarize_rms

    reference = replace(cfg, seed=seeds["replay_proposal"])
    modes = (
        reference,
        replace(
            reference,
            mode="soft-matched",
            rms_budget=budget,
            budget_seed=seeds["replay_budget_draw"],
        ),
        replace(reference, mode="soft-free"),
    )
    augmenters = [BatchAugment(mode) for mode in modes]
    observations = {mode.mode: {band: [] for band in BANDS} for mode in modes}
    seen = 0
    for img, batch in batches:
        seen += len(img)
        plan = None
        for augmenter in augmenters:
            augmenter.apply(img, batch)  # All modes start from the same pre-FMix batch.
            attempts = augmenter.last_attempts
            current = [(obs.index, obs.band) for obs in attempts]
            if plan is not None and current != plan:
                raise RuntimeError(
                    "replay modes disagreed on attempted images or bands"
                )
            plan = current
            for obs in attempts:
                observations[augmenter.cfg.mode][obs.band].append(obs)
    results = {}
    for mode, bands in observations.items():
        results[mode] = {}
        for band, rows in bands.items():
            doses = [obs.rms for obs in rows]
            stats = rms_distribution(doses)
            stats["doses"] = doses
            if mode == "soft-matched":
                metrics = summarize_rms(rows, cfg.budget_tolerance)
                outside = metrics["budget_outside_tolerance"]
                stats.update(
                    target=rms_distribution([obs.target for obs in rows]),
                    outside_tolerance_n=outside,
                    outside_tolerance_rate=outside / len(rows) if rows else None,
                    above_cap_n=metrics["budget_above_cap"],
                )
            results[mode][band] = stats
    return {
        "seen_images": seen,
        "tolerance": cfg.budget_tolerance,
        "max_scale": cfg.budget_max_scale,
        "bisection_steps": cfg.budget_steps,
        "denominator": "per-band attempts including zero RMS; unselected/singleton skips have no attempted RMS",
        "tolerance_comparison": "matched absolute error vs sampled frozen target; not per-image error vs visible",
        "modes": results,
    }


def build_artifact(args, staging, work):
    from fmix import AugConfig, calibrate_source_train_budget
    import cv2
    import numpy as np
    import torch
    import ultralytics

    if args.expect_ultralytics and args.expect_ultralytics != ultralytics.__version__:
        raise ValueError(
            f"expected Ultralytics {args.expect_ultralytics}, found {ultralytics.__version__}"
        )
    requested = args.device
    device = torch.device(f"cuda:{requested}" if requested.isdigit() else requested)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or device.index >= torch.cuda.device_count()
    ):
        raise ValueError(f"requested CUDA device is unavailable: {device}")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("requested MPS device is unavailable")

    seeds = run_seeds(args.seed, args.aug_seed)
    defaults = AugConfig()
    cfg = AugConfig(
        mode="soft-visible",
        seed=seeds["calibration_proposal"],
        budget_tolerance=args.budget_tolerance,
        budget_max_scale=args.budget_max_scale,
        budget_steps=args.budget_steps,
        **{
            key: getattr(defaults, key)
            if getattr(args, key) is None
            else getattr(args, key)
            for key in RECIPE_AUG
        },
    )
    if cfg.probability == 0:
        raise ValueError("--probability must be positive to collect both bands")
    source_id, rows = load_source(staging)
    calibration, replay = partition_train(rows, args.seed, args.replay_fraction)
    context = make_train_context(args, device)
    cal_root = work / "calibration"
    scratch_train(staging, cal_root, calibration)
    trace = {"members": calibration}
    batches = train_batches(
        context, cal_root, seeds["calibration_loader"], calibration, trace
    )
    try:
        budget = calibrate_source_train_budget(cfg, batches, source_id=source_id)
    except ValueError as exc:
        if str(exc).startswith("Expected nonempty"):
            raise ValueError(
                f"{exc}; use more calibration images or a larger proposal probability"
            ) from exc
        raise

    recipe = {
        "imgsz": args.imgsz,
        "batch": args.batch,
        **{key: getattr(cfg, key) for key in RECIPE_AUG},
    }
    try:
        albumentations = version("albumentations")
    except PackageNotFoundError:
        albumentations = None
    artifact = {
        "schema_version": 1,
        "source_id": budget.source_id,
        "recipe": recipe,
        "budget": {
            "schema": 2,
            "direction": "RMS of the unscaled per-image proposal delta (pre-clamp), shared across arms",
            "n_buckets": budget.n_buckets,
            "bands": {
                band: {
                    "edges": list(getattr(budget, band).edges),
                    "buckets": [list(b) for b in getattr(budget, band).buckets],
                    "marginal": list(getattr(budget, band).marginal),
                }
                for band in BANDS
            },
        },
        "solver": {
            "max_scale": cfg.budget_max_scale,
            "bisection_steps": cfg.budget_steps,
            "tolerance": cfg.budget_tolerance,
        },
        "source": {
            "split": "train",
            "identity": "SHA256 of the original staging manifest.json bytes",
        },
        "partition": {
            "method": "fmix-rms-split-v1: SHA256-ranked image digest groups",
            "replay_fraction": args.replay_fraction,
        },
        "seeds": seeds,
        "software": {
            "python": sys.version.split()[0],
            "ultralytics": ultralytics.__version__,
            "torch": str(torch.__version__),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "pillow": version("pillow"),
            "albumentations": albumentations,
        },
        "device": {
            "requested": requested,
            "batch": str(device),
            "fmix_compute": "cpu" if device.type == "mps" else str(device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")
            if device.type == "cuda"
            else None,
            "torch_cpu_threads": torch.get_num_threads(),
        },
        "preprocessing": {
            "path": "Ultralytics DetectionTrainer: mode=train loader and preprocess_batch",
            "recipe_source": "code/train.py:training_overrides + installed Ultralytics defaults",
            "images": "OpenCV color decode, train resize/geometry/HSV/flip, RGB BCHW float32 / 255",
            "labels": "Ultralytics transformed normalized xywh with batch_idx",
            "stride": STRIDE,
            "channels": 3,
            "settings": {key: getattr(context.args, key) for key in DATA_SETTINGS},
            "scope": (
                "Single seeded subset pass, not the full training loader order, donor pool or epoch history. "
                "Match runtime, device, settings and image size; check RMS on actual training batches before drawing conclusions."
            ),
        },
        "calibration": trace,
        "replay": {"members": replay, "ran": args.replay},
    }
    if args.replay:
        rep_root = work / "replay"
        scratch_train(staging, rep_root, replay)
        replay_trace = artifact["replay"]
        batches = train_batches(
            context, rep_root, seeds["replay_loader"], replay, replay_trace
        )
        replay_trace["diagnostics"] = replay_doses(cfg, batches, budget, seeds)
    return artifact


def write_new_json(path, artifact):
    """Publish a complete JSON file atomically without replacing any existing path."""
    payload = (
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".revision-rms-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(
            temporary, path
        )  # Same filesystem; fails if path exists, even a dangling symlink.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--staging", type=Path, required=True, help="verified NEU staging directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new JSON path outside staging (existing parent)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="effective square size, a multiple of 32 (default: 640)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="nominal batch size, at least 2 (default: 16)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="root seed for the split and RNG streams (default: 0)",
    )
    parser.add_argument(
        "--aug-seed", type=int, help="calibration proposal seed (default: --seed)"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu, mps or a single CUDA index, e.g. cuda:0 (default: cpu)",
    )
    parser.add_argument(
        "--expect-ultralytics", help="require this exact local Ultralytics version"
    )
    parser.add_argument(
        "--replay-fraction",
        type=float,
        default=0.25,
        help="fraction of train digest groups held out (default: 0.25; at least two per subset)",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="also compare visible/matched/free on the held-out train subset",
    )
    parser.add_argument(
        "--budget-tolerance",
        type=float,
        default=1e-4,
        help="absolute matched-target RMS tolerance for replay",
    )
    parser.add_argument(
        "--budget-max-scale",
        type=float,
        default=1.0,
        help="bounded multiplier cap for the matched arm (default: 1.0)",
    )
    parser.add_argument(
        "--budget-steps",
        type=int,
        default=12,
        help="bisection steps for the matched arm (default: 12)",
    )
    for key in RECIPE_AUG:
        option = "--" + key.replace("_", "-")
        names = (option, "--aug-prob") if key == "probability" else (option,)
        parser.add_argument(*names, type=float, help="default: fmix.AugConfig")
    args = parser.parse_args(argv)
    if args.imgsz < STRIDE or args.imgsz % STRIDE or args.batch < 2:
        parser.error(
            "--imgsz must be a positive multiple of 32 and --batch must be at least 2"
        )
    if not 0 <= args.seed < 2**32 - 1 or (
        args.aug_seed is not None and not 0 <= args.aug_seed < 2**63
    ):
        parser.error("--seed must be in [0, 2**32-1) and --aug-seed in [0, 2**63)")
    if not re.fullmatch(r"(?:cpu|mps|(?:cuda:)?[0-9]+)", args.device):
        parser.error("--device must be cpu, mps, or one CUDA index")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        if any(key in os.environ for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE")):
            raise ValueError("run directly on one device, not under torchrun/DDP")
        staging = args.staging.resolve(strict=True)
        output = args.output.parent.resolve(strict=True) / args.output.name
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output already exists: {output}")
        if staging in output.parents:
            raise ValueError("--output must be outside staging")
        with TemporaryDirectory(prefix="revision-rms-") as temporary:
            work = Path(temporary).resolve()
            os.environ.update(
                YOLO_OFFLINE="true",
                YOLO_AUTOINSTALL="false",
                WANDB_MODE="disabled",
                NO_ALBUMENTATIONS_UPDATE="1",
                YOLO_CONFIG_DIR=str(work / "yolo-config"),
                MPLCONFIGDIR=str(work / "mpl-config"),
            )
            artifact = build_artifact(args, staging, work)
        write_new_json(output, artifact)
    except (OSError, ValueError, RuntimeError, ImportError, FloatingPointError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
