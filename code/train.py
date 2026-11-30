"""New audited detection run. Legacy --fmix P --band low|high|both is supported.

Example: python code/train.py --fmix 0.5 --band both --device 0 --name bs_both_s0
"""

import argparse
import math
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

from fmix import MODES, AugConfig
from fmix_ops import PASTA_STATUS
from fmix_run_audit import COUNT_NOTES, RunAudit, reserve_run
from fmix_trainer import finalize_training, make_trainer, offline_training_integrations
from revision_train_inputs import bind_revision_augmentation, identity


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        default="yolov8n.pt",
        help="local pretrained detection .pt or detector .yaml",
    )
    ap.add_argument(
        "--data",
        default="data/neu_det_yolo/data.yaml",
        help="local source dataset YAML",
    )
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument(
        "--device", default="mps", help="cpu, mps, or one CUDA device, e.g. 0 or cuda:0"
    )
    ap.add_argument("--out", default="runs")
    ap.add_argument(
        "--name", default="yolov8n_neu", help="unused directory name under --out"
    )
    ap.add_argument(
        "--mode", choices=MODES, help="pasta is a provisional PASTA-style adaptation"
    )
    ap.add_argument(
        "--aug-prob",
        type=float,
        help="shared per-image selection probability; default 0.5",
    )
    ap.add_argument("--fmix", type=float, help="legacy hard-band selection probability")
    ap.add_argument(
        "--band", choices=("low", "high", "both"), help="legacy FMix band; default low"
    )
    ap.add_argument("--seed", type=int, default=0, help="seed for model and dataloader")
    ap.add_argument(
        "--aug-seed", type=int, help="dedicated augmentation seed; default --seed"
    )
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--optimizer", choices=("SGD", "AdamW"), default="SGD")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument(
        "--momentum", type=float, default=0.937, help="SGD momentum or AdamW beta1"
    )
    ap.add_argument("--weight-decay", type=float, default=0.0005)
    ap.add_argument(
        "--soft-alpha",
        type=float,
        default=0.5,
        help="planned alpha shared by both soft modes",
    )
    ap.add_argument(
        "--visibility-floor",
        type=float,
        default=0.85,
        help="fraction of source box contrast retained",
    )
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument(
        "--revision-stage",
        type=Path,
        help="verified NEU stage (required with soft-matched)",
    )
    ap.add_argument(
        "--rms-budget", type=Path, help="frozen source-train RMS calibration JSON"
    )
    args = ap.parse_args(argv)

    legacy = args.fmix is not None or args.band is not None
    if legacy and (args.mode is not None or args.aug_prob is not None):
        ap.error("Use --mode/--aug-prob or legacy --fmix/--band, not both")
    if args.band is not None and args.fmix is None:
        ap.error("--band requires --fmix; use --mode none for the baseline")
    p = args.fmix if legacy else args.aug_prob
    mode = (args.band or "low") if legacy and p and p > 0 else (args.mode or "none")
    if (
        min(args.epochs, args.imgsz, args.batch) < 1
        or args.workers < 0
        or not 0 <= args.seed < 2**32 - 1
    ):
        ap.error(
            "epochs/imgsz/batch must be positive; workers >= 0; seed in [0, 2**32-1)"
        )
    if not (
        0 < args.lr0 <= 1
        and 0 <= args.momentum < 1
        and math.isfinite(args.weight_decay)
        and args.weight_decay >= 0
    ):
        ap.error(
            "Expected lr0 in (0,1], momentum in [0,1), and nonnegative finite weight decay"
        )
    if args.optimizer == "SGD" and args.momentum == 0:
        ap.error("Ultralytics SGD uses Nesterov momentum and requires --momentum > 0")
    if not re.fullmatch(r"(?:cpu|mps|(?:cuda:)?[0-9]+)", args.device):
        ap.error(
            "This audited entry point requires exactly one explicit device (no DDP/auto-device)"
        )
    # Ultralytics currently treats a comma as the multi-device separator.
    args.device = args.device.removeprefix("cuda:")
    if mode == "soft-matched" and (not args.revision_stage or not args.rms_budget):
        ap.error("soft-matched requires --revision-stage and --rms-budget")
    if mode != "soft-matched" and args.rms_budget is not None:
        ap.error("--rms-budget is only for soft-matched")
    try:
        # Validate shared settings first; construct the matched arm only after budget provenance is checked.
        cfg = AugConfig(
            mode="soft-free" if mode == "soft-matched" else mode,
            probability=0.5 if p is None else p,
            seed=args.seed if args.aug_seed is None else args.aug_seed,
            soft_alpha=args.soft_alpha,
            visibility_floor=args.visibility_floor,
        )
    except ValueError as exc:
        ap.error(str(exc))
    return args, cfg


def training_overrides(args, model, data, output):
    """Shared recipe. Only the augmentation object, never YOLO settings, varies by mode."""
    return dict(
        model=str(model),
        data=str(data),
        task="detect",
        mode="train",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(output.parent),
        name=output.name,
        seed=args.seed,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        lrf=0.01,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        nbs=64,
        cos_lr=False,
        amp=False,
        deterministic=True,
        plots=not args.no_plots,
        split="val",
        val=True,
        patience=0,
        resume=False,
        exist_ok=False,
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        multi_scale=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        bgr=0.0,
        augmentations=[],
        augment=False,
        cache=False,
    )


def local_file(name, suffixes):
    path = Path(name).resolve()
    if not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError(f"Expected a local {', '.join(suffixes)} file: {name}")
    return path


def main(argv=None):
    args, aug = parse_args(argv)
    model = local_file(args.model, (".pt", ".yaml", ".yml"))
    data = local_file(args.data, (".yaml", ".yml"))
    if any(k in os.environ for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE")):
        raise RuntimeError("Run this entry point directly, not under torchrun/DDP")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["WANDB_MODE"] = "disabled"
    import torch
    import ultralytics

    preview_path = Path(args.out).resolve() / args.name
    overrides = training_overrides(args, model, data, preview_path)
    aug, revision_inputs = bind_revision_augmentation(args, aug, data, overrides)
    if args.mode == "soft-matched" and aug.mode != "soft-matched":
        raise RuntimeError("Frozen RMS budget was not bound to the training recipe")
    run = reserve_run(args.out, args.name)
    aug_meta = asdict(aug)
    aug_meta.pop("rms_budget")
    audit = RunAudit(
        run,
        {
            "schema": 2,
            "augmentation": aug_meta,
            "training": overrides,
            "revision_inputs": revision_inputs,
            "training_inputs": {"model": identity(model), "data_yaml": identity(data)},
            "code": {
                name: identity(Path(__file__).with_name(name))
                for name in (
                    "train.py",
                    "fmix.py",
                    "fmix_ops.py",
                    "fmix_visibility.py",
                    "fmix_budget.py",
                    "fmix_trainer.py",
                    "fmix_run_audit.py",
                    "revision_train_inputs.py",
                    "calibrate_revision_rms.py",
                    "prepare_revision_data.py",
                )
            },
            "torch": str(torch.__version__),
            "ultralytics": ultralytics.__version__,
            "count_notes": COUNT_NOTES,
            "budget_note": "Same Bernoulli draws and singleton policy for active modes; not a claim of equal pixel perturbation or accepted weight.",
            "pasta_status": PASTA_STATUS if aug.mode == "pasta" else None,
            "pasta_reference": "arXiv:2212.00979; prithv1/PASTA (local audit citation only)"
            if aug.mode == "pasta"
            else None,
            "visibility_note": "Sampled source-box contrast proxy; not a label or visibility guarantee.",
        },
    )
    print(
        f"TrainAug mode={aug.mode}, p={aug.probability}, seed={aug.seed}, output={run}",
        flush=True,
    )
    if aug.mode == "pasta":
        print(f"Warning: {PASTA_STATUS}.", file=sys.stderr)
    try:
        with offline_training_integrations():
            trainer = make_trainer(aug, audit, overrides)
            trainer.train()
            finalize_training(audit, trainer, args.epochs)
    except BaseException as error:
        try:
            audit.save("failed", f"{type(error).__name__}: {error}")
        except OSError as save_error:
            print(
                f"Could not persist failed training audit: {save_error}",
                file=sys.stderr,
            )
        raise


if __name__ == "__main__":
    main()
