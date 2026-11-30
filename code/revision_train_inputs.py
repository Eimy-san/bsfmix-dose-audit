"""Bind a revision run to the verified staging tree and its RMS calibration."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from calibrate_revision_rms import DATA_SETTINGS, RECIPE_AUG, load_source
from fmix_budget import BandBudget, RMSBudget
from prepare_revision_data import yaml_bytes


def identity(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def bind_revision_augmentation(args, cfg, data, overrides):
    if args.revision_stage is None:
        return cfg, None
    root = Path(args.revision_stage).expanduser().resolve(strict=True)
    if data.parent != root or data.read_bytes() != yaml_bytes(root):
        raise ValueError(
            "Revision --data must be the rendered YAML in --revision-stage"
        )
    if args.imgsz % 32 or args.batch < 2 or args.workers != 0:
        raise ValueError(
            "Revision requires stride-32 image size, batch >= 2 and workers=0"
        )
    source_id, rows = load_source(root)
    evidence = {
        "manifest_sha256": source_id,
        "split_image_and_label_counts": {
            key: sum(row["split"] == key for row in rows)
            for key in ("train", "val", "test")
        },
        "rms_calibration": None,
    }
    if args.mode != "soft-matched":
        return cfg, evidence

    import cv2
    import numpy as np
    import torch
    import ultralytics
    from importlib.metadata import PackageNotFoundError, version
    from ultralytics.cfg import get_cfg

    path = Path(args.rms_budget).expanduser().resolve(strict=True)
    raw = path.read_bytes()
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.get("schema_version") != 1:
        raise ValueError("Expected a version 1 RMS calibration artifact")
    if (
        obj.get("source_id") != source_id
        or obj.get("source", {}).get("split") != "train"
    ):
        raise ValueError(
            "RMS budget must come from the same verified source-train manifest"
        )
    expected = {
        "imgsz": args.imgsz,
        "batch": args.batch,
        **{name: getattr(cfg, name) for name in RECIPE_AUG},
    }
    if obj.get("recipe") != expected:
        raise ValueError("RMS calibration recipe differs from the training recipe")
    solver = obj.get("solver")
    if not isinstance(solver, dict) or set(solver) != {
        "max_scale",
        "bisection_steps",
        "tolerance",
    }:
        raise ValueError("RMS artifact must record the frozen solver settings")
    yolo = get_cfg(overrides=overrides)
    preprocessing = obj.get("preprocessing", {})
    if (
        preprocessing.get("stride") != 32
        or preprocessing.get("channels") != 3
        or preprocessing.get("settings")
        != {key: getattr(yolo, key) for key in DATA_SETTINGS}
    ):
        raise ValueError("RMS calibration preprocessing differs from training")
    try:
        albumentations = version("albumentations")
    except PackageNotFoundError:
        albumentations = None
    runtime = {
        "ultralytics": ultralytics.__version__,
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pillow": version("pillow"),
        "albumentations": albumentations,
    }
    budget_software = obj.get("software", {})
    if any(budget_software.get(k) != v for k, v in runtime.items()):
        raise ValueError(
            "Calibrate and train with identical data-processing library versions"
        )
    expected_device = f"cuda:{args.device}" if args.device.isdigit() else args.device
    if obj.get("device", {}).get("batch") != expected_device:
        raise ValueError("Calibrate and train with the same requested device")
    values = obj.get("budget")
    if (
        not isinstance(values, dict)
        or values.get("schema") != 2
        or set(values.get("bands", {})) != {"low", "high"}
    ):
        raise ValueError("expected a schema-2 conditional RMS budget (low/high bands)")
    bands = {}
    for band in ("low", "high"):
        spec = values["bands"][band]
        if not isinstance(spec, dict) or set(spec) != {"edges", "buckets", "marginal"}:
            raise ValueError(f"invalid {band} band budget structure")
        try:
            bands[band] = BandBudget(
                edges=tuple(spec["edges"]),
                buckets=tuple(tuple(b) for b in spec["buckets"]),
                marginal=tuple(spec["marginal"]),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {band} band budget: {exc}") from exc
    budget = RMSBudget(bands["low"], bands["high"], source_id)
    evidence["rms_calibration"] = {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "n_by_band": {band: len(values["bands"][band]["marginal"]) for band in bands},
        "recipe": expected,
        "solver": solver,
    }
    return (
        replace(
            cfg,
            mode="soft-matched",
            rms_budget=budget,
            budget_max_scale=solver["max_scale"],
            budget_steps=solver["bisection_steps"],
            budget_tolerance=solver["tolerance"],
        ),
        evidence,
    )
