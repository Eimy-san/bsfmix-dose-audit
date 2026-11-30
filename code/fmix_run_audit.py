"""New-run reservation, source split checks, and exact augmentation accounting."""

import csv
import glob
import gzip
import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile, is_zipfile


BATCH_KEYS = (
    "batches",
    "seen_images",
    "selected_images",
    "disabled_draws",
    "singleton_budget_skips",
    "no_donor_skips",
)
ATTEMPT_KEYS = (
    "attempted_images",
    "transformed_images",
    "changed_images",
    "visibility_backoffs",
    "visibility_rejects",
    "visibility_unscorable",
    "visibility_background",
) + tuple(
    f"{p}_{k}"
    for p in ("proposed", "applied")
    for k in ("values", "below_values", "above_values", "pixels", "clipped_pixels")
)
RMS_COUNT_KEYS = (
    "applied_rms_n",
    "applied_rms_zeros",
    "budget_target_n",
    "budget_target_zeros",
    "budget_above_cap",
    "budget_outside_tolerance",
)
RMS_SUM_KEYS = (
    "applied_rms_sum",
    "applied_rms_sum_sq",
    "budget_target_sum",
    "budget_error_sum",
    "budget_abs_error_sum",
)
DOSE_LOG = "augmentation_attempt_doses.jsonl.gz"
DOSE_COLUMNS = ("applied_rms", "budget_target", "budget_cap")
COUNT_NOTES = {
    "seen_images": "Image exposures from successfully audited training preprocessing calls, not unique files. A failing call is not counted; run status records failure.",
    "selected_images": "Bernoulli draws shared across modes. In none these are bookkeeping only.",
    "singleton_budget_skips": "All active controls skip singletons for budget matching. No-donor skips are the paired-mode subset.",
    "attempted_images": "Selected images with a computed proposal; no-donor and none excluded.",
    "transformed_images": "Nonzero accepted weights, including transforms that leave sample values identical.",
    "changed_images": "Images with at least one exactly different returned channel value after clamp and dtype cast.",
    "visibility_backoffs": "Accepted at half of the planned soft alpha. Rejects receive the source image.",
    "visibility_unscorable": "Images with at least one box without a clean sampled ring, a subset of rejects.",
    "visibility_background": "Selected images without any annotated boxes, unconstrained.",
    "proposed": "Full planned pre-clamp proposal, including proposals subsequently reduced or rejected.",
    "applied": "Accepted pre-clamp proposal at its actual strength; rejected images excluded.",
    "clip_rates": "Strict <0 or >1; values count channels separately, pixels count any-channel clipping. Null rate means zero denominator.",
    "groups": "Counts per applied mode/frequency band among attempts; both is independent low/high, not two operations per image.",
    "epoch_totals": "Each line records a training epoch's batches and cumulative metrics, before validation and checkpoint saving. It is not run completion evidence by itself.",
    "rms": "Dose is measured after clipping and dtype cast, over all attempts including zero/rejected doses. Applied RMSE is sqrt(mean(dose squared)); matching errors use applied minus target, on matched attempts only.",
    "dose_distribution": "Gzip JSONL, one row per logged training epoch, with arrays of sample tuples by band and no image IDs. Null target/cap means no budget matching.",
}


def reserve_run(output, name):
    if not name or name in {".", "..", "model"} or "/" in name or "\\" in name:
        raise ValueError("--name must be one non-reserved directory name")
    out = Path(output).resolve() / name
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Run path already exists: {out}; choose a fresh --name"
        ) from exc
    return out


def _split_paths(entries, formats, split):
    if not entries:
        raise ValueError(f"A separate explicit {split} split is required")
    entries = entries if isinstance(entries, list) else [entries]
    images = {}
    for item in entries:
        p = Path(item)
        if p.is_dir():
            candidates = glob.iglob(f"{glob.escape(str(p))}/**/*.*", recursive=True)
        elif p.is_file() and p.suffix[1:].lower() in formats:
            candidates = (str(p),)
        elif p.is_file() and p.suffix.lower() == ".txt":
            candidates = (
                str(p.parent / s[2:]) if s.startswith("./") else s
                for s in p.read_text(encoding="utf-8").strip().splitlines()
            )
        else:
            raise FileNotFoundError(
                f"Expected a local {split} image directory, image or .txt manifest: {p}"
            )
        for candidate in candidates:
            a = Path(candidate)
            if a.suffix[1:].lower() not in formats:
                continue
            st = a.stat()
            if not a.is_file():
                raise ValueError(f"Not a regular image file: {a}")
            # inode identity also catches symlinks and hardlinks to one file.
            ident = (st.st_dev, st.st_ino)
            if ident in images:
                raise ValueError(f"Repeated {split} image (possibly an alias): {a}")
            images[ident] = a
    if not images:
        raise ValueError(f"The {split} split has no local images")
    return images


def check_source_splits(data, formats):
    """Check local train/val membership without decoding any images or accessing test data."""
    train = _split_paths(data.get("train"), formats, "train")
    val = _split_paths(data.get("val"), formats, "val")
    overlap = train.keys() & val.keys()
    if overlap:
        raise ValueError(
            f"Train/val overlap ({len(overlap)} files), e.g. {val[next(iter(overlap))]}"
        )
    # Check declared paths and resolved source members, without enumerating test.
    test = data.get("test") or []
    heldout = [Path(p).resolve() for p in (test if isinstance(test, list) else [test])]
    for split, members in (("train", train), ("val", val)):
        if heldout:
            entries = data[split] if isinstance(data[split], list) else [data[split]]
            for item in (Path(p).resolve() for p in entries):
                if any(
                    t == item or t in item.parents or item in t.parents for t in heldout
                ):
                    raise ValueError(
                        f"Source {split} path overlaps configured test path: {item}"
                    )
            for path in members.values():
                member = path.resolve()
                if any(t == member or t in member.parents for t in heldout):
                    raise ValueError(
                        f"Source {split} member resolves into a test path: {path}"
                    )
    return {"train_files": len(train), "val_files": len(val)}


def _report(counter, grouped=False):
    def ratio(n, d):
        return counter[n] / counter[d] if counter[d] else None

    dose_mse = ratio("applied_rms_sum_sq", "applied_rms_n")
    return {
        "counts": {
            k: counter[k]
            for k in (() if grouped else BATCH_KEYS) + ATTEMPT_KEYS + RMS_COUNT_KEYS
        },
        "sums": {k: float(counter[k]) for k in RMS_SUM_KEYS},
        "rms": {
            "applied_rms_mean": ratio("applied_rms_sum", "applied_rms_n"),
            "applied_rms_rmse": math.sqrt(dose_mse) if dose_mse is not None else None,
            "applied_rms_zero_rate": ratio("applied_rms_zeros", "applied_rms_n"),
            "budget_target_mean": ratio("budget_target_sum", "budget_target_n"),
            "budget_target_zero_rate": ratio("budget_target_zeros", "budget_target_n"),
            "budget_mean_error": ratio("budget_error_sum", "budget_target_n"),
            "budget_mae": ratio("budget_abs_error_sum", "budget_target_n"),
            "budget_above_cap_rate": ratio("budget_above_cap", "budget_target_n"),
            "budget_outside_tolerance_rate": ratio(
                "budget_outside_tolerance", "budget_target_n"
            ),
        },
        "rates": {
            **{
                f"{a}_per_seen": ratio(f"{a}_images", "seen_images")
                for a in ("selected", "attempted", "transformed", "changed")
                if not grouped
            },
            "transformed_per_attempted": ratio(
                "transformed_images", "attempted_images"
            ),
            "changed_per_attempted": ratio("changed_images", "attempted_images"),
            **{
                f"{p}_clipped_values": (
                    (counter[f"{p}_below_values"] + counter[f"{p}_above_values"])
                    / counter[f"{p}_values"]
                    if counter[f"{p}_values"]
                    else None
                )
                for p in ("proposed", "applied")
            },
            **{
                f"{p}_clipped_pixels": ratio(f"{p}_clipped_pixels", f"{p}_pixels")
                for p in ("proposed", "applied")
            },
        },
    }


class RunAudit:
    def __init__(self, run, metadata):
        self.run = Path(run)
        self.metadata = metadata
        self.total, self.epoch = Counter(), Counter()
        self.groups, self.epoch_groups = defaultdict(Counter), defaultdict(Counter)
        self.epochs = 0
        self.epoch_doses = defaultdict(list)
        self.doses_persisted = 0
        self.runtime = None
        self.stages = {
            "training": {"status": "not_started", "last_full_epoch": 0},
            "validation": {
                "status": "not_started",
                "last_epoch": 0,
                "final_status": "not_started",
            },
            "saving": {
                "status": "not_started",
                "last_epoch": 0,
                "csv_status": "not_started",
                "csv_last_epoch": 0,
            },
        }
        self.completion = None
        self.log = self.run / "augmentation_epochs.jsonl"
        self.dose_log = self.run / DOSE_LOG
        with self.log.open("x", encoding="utf-8"):
            pass
        with gzip.open(self.dose_log, "xb"):
            pass
        with (self.run / "augmentation_config.json").open("x", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, allow_nan=False)
        self.save("running")

    def record(self, counts, groups, attempts=None):
        """Record successful preprocessing; older callers may omit per-image samples."""
        if attempts is not None:
            doses = defaultdict(list)
            for sample in attempts:
                values = (sample.rms, sample.target, sample.cap)
                if (
                    sample.rms is None
                    or (sample.target is None) != (sample.cap is None)
                    or any(v is not None and not 0 <= v <= 1 for v in values)
                ):
                    raise ValueError(
                        "Attempt doses must be finite in [0, 1] with paired target/cap"
                    )
                doses[sample.band].append(values)
            if (
                sum(map(len, doses.values())) != counts.get("applied_rms_n", 0)
                or doses.keys() - groups.keys()
                or any(
                    len(doses.get(k, ())) != v.get("applied_rms_n", 0)
                    for k, v in groups.items()
                )
            ):
                raise ValueError(
                    "Attempt doses do not match the overall and per-band sample counts"
                )
            for key, samples in doses.items():
                self.epoch_doses[key].extend(samples)
        self.total.update(counts)
        self.epoch.update(counts)
        for key, values in groups.items():
            self.groups[key].update(values)
            self.epoch_groups[key].update(values)

    def snapshot(self):
        return {
            **_report(self.total),
            "groups": {k: _report(v, grouped=True) for k, v in self.groups.items()},
        }

    def finish_epoch(self, epoch):
        samples = sum(map(len, self.epoch_doses.values()))
        row = {
            "epoch": epoch,
            "epoch_metrics": {
                **_report(self.epoch),
                "dose_samples_logged": samples,
                "groups": {
                    k: _report(v, grouped=True) for k, v in self.epoch_groups.items()
                },
            },
            "cumulative": self.snapshot(),
        }
        with gzip.open(self.dose_log, "at", encoding="utf-8", compresslevel=4) as f:
            f.write(
                json.dumps(
                    {"epoch": epoch, "bands": self.epoch_doses},
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
        self.doses_persisted += samples
        self.epoch_doses.clear()
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        self.epochs += 1
        self.epoch.clear()
        self.epoch_groups.clear()
        self.save("running")
        return row["epoch_metrics"]

    @contextmanager
    def stage(self, name, success, *, field="status"):
        state = self.stages[name]
        state[field] = "running"
        self.save("running")
        evidence = {}
        try:
            yield evidence
        except BaseException:
            state[field] = "failed"
            # The caller persists the failed run without masking the original exception.
            raise
        else:
            state.update(evidence)
            state[field] = success
            self.save("running")

    def save(self, status, error=None):
        if status == "completed" and self.completion is None:
            if self.runtime is not None:
                raise RuntimeError(
                    "Call finalize_training before marking an audited run completed"
                )
            status = (
                "unverified"  # Retain the save API for standalone accounting tests.
            )
        result = {
            "status": status,
            "error": error,
            "epochs_logged": self.epochs,
            "split_metadata": self.metadata.get("split_metadata"),
            "runtime": self.runtime,
            "stages": self.stages,
            "completion": self.completion,
            "dose_distribution": {
                "path": DOSE_LOG,
                "columns": DOSE_COLUMNS,
                "samples_persisted": self.doses_persisted,
                "samples_pending": sum(map(len, self.epoch_doses.values())),
                "attempt_samples": self.total["applied_rms_n"],
            },
            **self.snapshot(),
        }
        pending = self.run / "augmentation_summary.json.tmp"
        f = pending.open("x", encoding="utf-8")
        try:
            with f:
                json.dump(result, f, indent=2, allow_nan=False)
            os.replace(pending, self.run / "augmentation_summary.json")
        except BaseException:
            pending.unlink(missing_ok=True)
            raise


def _artifact(run, trainer, attr, relative):
    path = run / relative
    reported = getattr(trainer, attr, path)
    if Path(reported).resolve() != path or path.resolve() != path or not path.is_file():
        raise RuntimeError(f"Missing or unexpected run artifact: {relative}")
    data = path.read_bytes()
    if not data:
        raise RuntimeError(f"Empty run artifact: {relative}")
    return data, {
        "path": relative,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _check_results_csv(data, expected_epochs):
    try:
        rows = csv.reader(
            io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True
        )
        columns = [v.strip() for v in next(rows)]
        if len(columns) < 2 or not all(columns) or len(set(columns)) != len(columns):
            raise ValueError("expected distinct epoch and metric columns")
        epoch_column = columns.index("epoch")
        epoch = 0
        for i, row in enumerate(rows, 1):
            if len(row) != len(columns):
                raise ValueError(f"incomplete row for epoch {i}")
            values = [float(v) for v in row]
            if values[epoch_column] != i or not all(map(math.isfinite, values)):
                raise ValueError(f"invalid epoch or non-finite metric at row {i}")
            epoch = i
        if epoch != expected_epochs:
            raise ValueError(f"last epoch is {epoch}; expected {expected_epochs}")
    except (ValueError, StopIteration, csv.Error) as exc:
        raise RuntimeError(f"Invalid results.csv: {exc}") from exc


def _check_checkpoint(data, relative):
    import torch

    try:
        payload = io.BytesIO(data)
        if is_zipfile(payload):
            with ZipFile(payload) as archive:
                corrupt = archive.testzip()
                if corrupt is not None:
                    raise ValueError(f"checkpoint archive has a bad CRC: {corrupt}")
        payload.seek(0)
        # Ultralytics checkpoints contain serialized modules. Only load fresh,
        # trusted outputs from this trainer, never an arbitrary user checkpoint.
        ckpt = torch.load(payload, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError("expected an Ultralytics checkpoint dictionary")
        model = ckpt.get("ema")
        if model is None:
            model = ckpt.get("model")
        if not isinstance(model, torch.nn.Module) or not any(
            p.numel() for p in model.parameters()
        ):
            raise ValueError("checkpoint has no parameterized model or EMA")
        if not all(
            torch.isfinite(t).all().item()
            for t in model.state_dict().values()
            if isinstance(t, torch.Tensor)
        ):
            raise ValueError("checkpoint has non-finite weights or buffers")
    except Exception as exc:
        raise RuntimeError(f"Invalid checkpoint {relative}: {exc}") from exc


def finalize_training(audit, trainer, expected_epochs):
    """After trainer.train() returns, verify trusted local outputs and mark completed.

    Raises on any missing evidence; the CLI should persist failed in its exception handler.
    """
    if type(expected_epochs) is not int or expected_epochs < 1:
        raise ValueError("expected_epochs must be a positive integer")
    run = audit.run.resolve()
    if Path(trainer.save_dir).resolve() != run:
        raise RuntimeError("Trainer does not belong to this audit directory")
    stages = audit.stages
    if (
        audit.runtime is None
        or stages["training"]["status"] != "returned"
        or stages["training"]["last_full_epoch"] != expected_epochs
        or audit.epochs != expected_epochs
        or audit.epoch["batches"]
        or audit.doses_persisted != audit.total["applied_rms_n"]
    ):
        raise RuntimeError(
            "Training did not return with all expected epochs and attempt doses logged"
        )
    val, saving = stages["validation"], stages["saving"]
    if (
        val["status"] != "evaluated"
        or val["last_epoch"] != expected_epochs
        or val["final_status"] != "evaluated"
    ):
        raise RuntimeError(
            "Missing final-epoch validation or final best-checkpoint evaluation"
        )
    if (
        saving["status"] != "saved"
        or saving["last_epoch"] != expected_epochs
        or saving["csv_status"] != "written"
        or saving["csv_last_epoch"] != expected_epochs
    ):
        raise RuntimeError(
            "Missing results or checkpoint save in the expected final epoch"
        )
    csv_data, report = _artifact(run, trainer, "csv", "results.csv")
    _check_results_csv(csv_data, expected_epochs)
    artifacts = {"results.csv": report}
    for role in ("best", "last"):
        relative = f"weights/{role}.pt"
        data, artifacts[f"{role}.pt"] = _artifact(run, trainer, role, relative)
        _check_checkpoint(data, relative)
        del data
    report = {
        "expected_epochs": expected_epochs,
        "last_csv_epoch": expected_epochs,
        "artifacts": artifacts,
    }
    audit.completion = report
    try:
        audit.save("completed")
    except BaseException:
        audit.completion = None
        raise
    return report
