"""Ultralytics integration scoped to the audited, single-device run."""

import math
import os
import platform
from contextlib import contextmanager
from copy import copy
from importlib.metadata import PackageNotFoundError, version

from fmix import BatchAugment
from fmix_run_audit import check_source_splits
from fmix_run_audit import finalize_training as finalize_training


def _runtime_info(device, requested_device):
    import torch
    import ultralytics

    try:
        torchvision_version = version("torchvision")
    except PackageNotFoundError:
        torchvision_version = None
    gpu = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu = {
            "name": props.name,
            "total_memory_bytes": props.total_memory,
            "compute_capability": f"{props.major}.{props.minor}",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    elif device.type == "mps":
        get_name = getattr(torch.backends.mps, "get_name", None)
        gpu = {"name": get_name() if get_name is not None else "MPS (Metal)"}
    return {
        "device": str(device),
        "device_type": device.type,
        "requested_device": requested_device,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "torch": str(torch.__version__),
        "torchvision": torchvision_version,
        "ultralytics": ultralytics.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version()
        if device.type == "cuda"
        else None,
        "gpu": gpu,
    }


def _require_finite_metrics(metrics, phase):
    if not metrics or not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"{phase} did not return finite metrics")


def make_trainer(aug, audit, overrides):
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import DEFAULT_CFG, LOGGER

    class AuditedDetectionTrainer(DetectionTrainer):
        def __init__(self, cfg, overrides):
            self.batch_augment = BatchAugment(aug)
            super().__init__(cfg=cfg, overrides=overrides)

        def train(self):
            with audit.stage("training", "returned"):
                return super().train()

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            if self.model.training:
                batch["img"], counts, groups = self.batch_augment.apply(
                    batch["img"], batch
                )
                audit.record(counts, groups, self.batch_augment.last_attempts)
                if audit.stages["training"]["status"] == "running":
                    audit.runtime.setdefault(
                        "training_batch_device", str(batch["img"].device)
                    )
            return batch

        def validate(self):
            with audit.stage("validation", "evaluated") as evidence:
                metrics, fitness = super().validate()
                _require_finite_metrics(metrics, "Epoch validation")
                if fitness is None or not math.isfinite(fitness):
                    raise RuntimeError("Epoch validation did not return finite fitness")
                evidence.update(
                    last_epoch=self.epoch + 1, device=str(self.validator.device)
                )
                return metrics, fitness

        def save_metrics(self, metrics):
            with audit.stage("saving", "written", field="csv_status") as evidence:
                super().save_metrics(metrics)
                evidence["csv_last_epoch"] = self.epoch + 1

        def save_model(self):
            with audit.stage("saving", "saved") as evidence:
                result = super().save_model()
                if (
                    result is False
                    or not self.last.is_file()
                    or not self.last.stat().st_size
                ):
                    raise RuntimeError("Trainer did not write last.pt")
                evidence["last_epoch"] = self.epoch + 1
                return result

        def final_eval(self):
            self._final_validation_device = None
            with audit.stage(
                "validation", "evaluated", field="final_status"
            ) as evidence:
                super().final_eval()
                if self._final_validation_device is None:
                    raise RuntimeError(
                        "Final best-checkpoint validation was not observed"
                    )
                _require_finite_metrics(
                    self.metrics, "Final best-checkpoint validation"
                )
                evidence["final_device"] = self._final_validation_device

        def get_dataset(self):
            data = check_det_dataset(self.args.data, autodownload=False, split="val")
            audit.metadata["split_metadata"] = check_source_splits(data, IMG_FORMATS)
            return data

        def _build_train_pipeline(self):
            if getattr(self, "_oom_retries", 0):
                raise RuntimeError(
                    "Automatic OOM batch resizing breaks matched budgets; choose a smaller batch and a new name"
                )
            return super()._build_train_pipeline()

        def _handle_nan_recovery(self, epoch):
            if (self.loss is not None and not bool(self.loss.isfinite().all())) or (
                self.fitness is not None and not math.isfinite(self.fitness)
            ):
                raise FloatingPointError(
                    "Non-finite loss/fitness; audited runs do not retry epochs"
                )
            return False

    # The CLI already reserved this path. Inhibit Ultralytics' index suffixing
    # without granting permission to reuse an older run.
    cfg = copy(DEFAULT_CFG)
    cfg.save_dir = str(audit.run)
    trainer = AuditedDetectionTrainer(cfg, overrides)
    if trainer.save_dir.resolve() != audit.run.resolve() or trainer.world_size > 1:
        raise RuntimeError("Unexpected output path or distributed trainer")
    audit.runtime = _runtime_info(trainer.device, overrides.get("device"))
    audit.save("running")

    def epoch_report(current):
        epoch = current.epoch + 1
        trained_batches, loader_batches = (
            audit.epoch["batches"],
            len(current.train_loader),
        )
        if (
            epoch != audit.epochs + 1
            or trained_batches != loader_batches
            or not trained_batches
        ):
            raise RuntimeError(
                f"Incomplete or out-of-order training epoch {epoch}: "
                f"{trained_batches}/{loader_batches} batches audited"
            )
        audit.stages["training"]["last_full_epoch"] = epoch
        m = audit.finish_epoch(epoch)
        c, r = m["counts"], m["rates"]
        LOGGER.info(
            f"TrainAug[{aug.mode}] epoch {epoch}: selected={c['selected_images']}/{c['seen_images']} "
            f"attempted={c['attempted_images']} transformed={c['transformed_images']} "
            f"changed={c['changed_images']} pre-clamp value rates proposed/applied="
            f"{r['proposed_clipped_values']}/{r['applied_clipped_values']}"
        )

    def validation_end(validator):
        if (
            audit.stages["validation"]["final_status"] == "running"
            and not validator.training
        ):
            trainer._final_validation_device = str(validator.device)

    trainer.add_callback("on_train_epoch_end", epoch_report)
    trainer.add_callback("on_val_end", validation_end)
    return trainer


@contextmanager
def offline_training_integrations():
    """Suppress optional tracking and font fetching for this single-run CLI."""
    from ultralytics.data import utils as data_utils
    from ultralytics.utils import callbacks

    integrations, font = callbacks.add_integration_callbacks, data_utils.check_font

    def no_external_side_effects(*args, **kwargs):
        return None

    # YOLO_OFFLINE alone does not suppress these two optional code paths.
    callbacks.add_integration_callbacks = no_external_side_effects
    data_utils.check_font = no_external_side_effects
    try:
        yield
    finally:
        callbacks.add_integration_callbacks = integrations
        data_utils.check_font = font
