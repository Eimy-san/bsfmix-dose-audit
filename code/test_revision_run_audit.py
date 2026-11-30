"""Run-audit tests using tiny tensors and fake trainer loops; no training or network."""

import gzip
import hashlib
import io
import json
import math
import struct
import tempfile
import time
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import torch

from fmix import AugConfig
from fmix_budget import RMSObservation, summarize_rms
from fmix_run_audit import RunAudit
from fmix_trainer import finalize_training, make_trainer


class RunAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.audit = RunAudit(self.run, {})
        self.summary = self.run / "augmentation_summary.json"

    def read_summary(self):
        return json.loads(self.summary.read_text(encoding="utf-8"))

    def record(self, attempts, extra=None):
        groups = {
            band: summarize_rms([a for a in attempts if a.band == band], 0.15)
            for band in ("low", "high")
        }
        counts = {**summarize_rms(attempts, 0.15), "batches": 1, **(extra or {})}
        self.audit.record(counts, groups, attempts)

    def test_epoch_doses_and_cumulative_integer_and_float_metrics(self):
        large = 2**53 + 5
        self.record(
            [
                RMSObservation(11, "low", 0.0, 0.0, 0.25),
                RMSObservation(12, "low", 0.25, 0.125, 0.25),
                RMSObservation(13, "high", 0.125, 0.5, 0.125),
            ],
            {"proposed_values": large},
        )
        first = self.audit.finish_epoch(1)
        low, high = first["groups"]["low"], first["groups"]["high"]
        self.assertEqual(low["rms"]["applied_rms_mean"], 0.125)
        self.assertAlmostEqual(low["rms"]["applied_rms_rmse"], math.sqrt(0.03125))
        self.assertEqual(low["rms"]["applied_rms_zero_rate"], 0.5)
        self.assertEqual(low["rms"]["budget_target_zero_rate"], 0.5)
        self.assertEqual(high["rms"]["budget_mean_error"], -0.375)
        self.assertEqual(high["rms"]["budget_mae"], 0.375)
        self.assertEqual(high["rms"]["budget_above_cap_rate"], 1.0)
        self.assertEqual(high["rms"]["budget_outside_tolerance_rate"], 1.0)

        self.record([RMSObservation(21, "low", 0.5)], {"proposed_values": 2})
        second = self.audit.finish_epoch(2)
        self.assertEqual(second["dose_samples_logged"], 1)
        self.assertIsNone(second["groups"]["low"]["rms"]["budget_mae"])
        self.assertIsNone(second["groups"]["high"]["rms"]["applied_rms_rmse"])
        result = self.read_summary()
        self.assertEqual(result["status"], "running")
        self.assertIsNone(result["completion"])
        self.assertIs(type(result["counts"]["proposed_values"]), int)
        self.assertEqual(result["counts"]["proposed_values"], large + 2)
        self.assertEqual(result["counts"]["applied_rms_n"], 4)
        self.assertEqual(result["counts"]["budget_target_n"], 3)
        self.assertEqual(result["sums"]["budget_error_sum"], -0.25)
        self.assertEqual(result["sums"]["budget_abs_error_sum"], 0.5)
        self.assertEqual(result["groups"]["low"]["rms"]["applied_rms_mean"], 0.25)
        self.assertIs(type(result["groups"]["low"]["sums"]["applied_rms_sum"]), float)
        rows = [json.loads(line) for line in self.audit.log.read_text().splitlines()]
        self.assertEqual(rows[-1]["cumulative"]["groups"], result["groups"])
        dist = result["dose_distribution"]
        self.assertEqual(dist["samples_persisted"], 4)
        self.assertEqual(dist["samples_pending"], 0)
        with gzip.open(self.run / dist["path"], "rt", encoding="utf-8") as f:
            doses = [json.loads(line) for line in f]
        self.assertEqual(
            doses,
            [
                {
                    "epoch": 1,
                    "bands": {
                        "low": [[0.0, 0.0, 0.25], [0.25, 0.125, 0.25]],
                        "high": [[0.125, 0.5, 0.125]],
                    },
                },
                {"epoch": 2, "bands": {"low": [[0.5, None, None]]}},
            ],
        )

    def test_invalid_doses_and_legacy_accounting(self):
        with self.assertRaisesRegex(ValueError, "per-band"):
            self.audit.record(
                {"applied_rms_n": 1},
                {"high": {"applied_rms_n": 1}},
                [RMSObservation(0, "low", 0.25)],
            )
        self.assertEqual(self.audit.snapshot()["counts"]["applied_rms_n"], 0)
        self.audit.record({"batches": 1}, {})
        self.audit.finish_epoch(1)
        self.audit.save(
            "completed"
        )  # Legacy standalone call does not attest to training.
        result = self.read_summary()
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["stages"]["training"]["status"], "not_started")
        self.assertIsNone(result["rms"]["applied_rms_mean"])

    def fake_trainer(self, *, stop_after_log=False, skipped_final=False, partial=False):
        from ultralytics.models.yolo.detect import DetectionTrainer

        audit = self.audit

        def fake_init(trainer, **kwargs):
            trainer.device = torch.device("cpu")
            trainer.save_dir = audit.run
            trainer.world_size = 0
            trainer.csv = audit.run / "results.csv"
            trainer.best = audit.run / "weights/best.pt"
            trainer.last = audit.run / "weights/last.pt"
            trainer.callbacks = defaultdict(list)
            trainer.epoch = 0
            trainer.train_time_start = time.time()
            trainer.train_loader = [None] * (2 if partial else 1)
            trainer.args = SimpleNamespace(multi_scale=0)
            trainer.model = torch.nn.Conv2d(3, 3, 1)
            trainer.validator = SimpleNamespace(device=trainer.device, training=True)

        def fake_train(trainer):
            pixels = torch.arange(2 * 3 * 8 * 8).reshape(2, 3, 8, 8).byte()
            trainer.preprocess_batch({"img": pixels})
            trainer.run_callbacks("on_train_epoch_end")
            if stop_after_log:
                return
            trainer.metrics, trainer.fitness = trainer.validate()
            trainer.save_metrics(trainer.metrics)
            trainer.save_model()
            trainer.final_eval()

        def fake_save_model(trainer):
            trainer.best.parent.mkdir(exist_ok=True)
            torch.save({"model": None, "ema": trainer.model}, trainer.last)
            torch.save({"model": trainer.model, "ema": None}, trainer.best)
            return True

        def fake_final_eval(trainer):
            if not skipped_final:
                trainer.validator.training = False
                for cb in trainer.callbacks["on_val_end"]:
                    cb(trainer.validator)

        patches = patch.multiple(
            DetectionTrainer,
            __init__=fake_init,
            train=fake_train,
            validate=lambda self: ({"metrics/mAP50(B)": 0.5}, 0.5),
            save_model=fake_save_model,
            final_eval=fake_final_eval,
        )
        patches.start()
        self.addCleanup(patches.stop)
        return make_trainer(
            AugConfig(mode="both", probability=1), audit, {"device": "cpu"}
        )

    def test_finalize_requires_real_stage_evidence_before_hashes(self):
        trainer = self.fake_trainer(stop_after_log=True)
        trainer.train()
        result = self.read_summary()
        self.assertEqual(result["epochs_logged"], 1)
        self.assertEqual(result["stages"]["training"]["status"], "returned")
        self.assertEqual(result["stages"]["validation"]["status"], "not_started")
        self.assertEqual(result["stages"]["saving"]["status"], "not_started")
        with self.assertRaisesRegex(RuntimeError, "final-epoch validation"):
            finalize_training(self.audit, trainer, 1)
        with self.assertRaisesRegex(RuntimeError, "finalize_training"):
            self.audit.save("completed")
        self.assertEqual(self.read_summary()["status"], "running")

    def test_partial_epoch_is_not_logged_as_full(self):
        trainer = self.fake_trainer(partial=True)
        with self.assertRaisesRegex(RuntimeError, "1/2 batches audited"):
            trainer.train()
        self.audit.save("failed", "test stopped partway through epoch")
        result = self.read_summary()
        self.assertEqual(result["stages"]["training"]["status"], "failed")
        self.assertEqual(result["epochs_logged"], 0)
        self.assertEqual(result["dose_distribution"]["samples_pending"], 2)

    def test_final_validation_must_not_be_skipped(self):
        trainer = self.fake_trainer(skipped_final=True)
        with self.assertRaisesRegex(RuntimeError, "validation was not observed"):
            trainer.train()
        self.audit.save("failed", "final validation skipped")
        result = self.read_summary()
        self.assertEqual(result["stages"]["training"]["status"], "failed")
        self.assertEqual(result["stages"]["validation"]["final_status"], "failed")
        self.assertEqual(result["stages"]["saving"]["status"], "saved")

    def test_finalize_verifies_artifacts_and_persists_hashes(self):
        trainer = self.fake_trainer()
        trainer.train()
        result = self.read_summary()
        self.assertEqual(result["runtime"]["device"], "cpu")
        self.assertEqual(result["runtime"]["training_batch_device"], "cpu")
        self.assertIsNone(result["runtime"]["gpu"])
        self.assertTrue(result["runtime"]["torch"])
        self.assertTrue(result["runtime"]["ultralytics"])
        self.assertEqual(result["stages"]["validation"]["final_device"], "cpu")
        self.assertEqual(result["stages"]["saving"]["csv_last_epoch"], 1)
        self.assertEqual(result["dose_distribution"]["samples_persisted"], 2)
        self.assertEqual(result["status"], "running")
        with self.assertRaisesRegex(RuntimeError, "expected epochs"):
            finalize_training(self.audit, trainer, 2)
        for path, payload, message in (
            (trainer.csv, b"epoch,time\n", "Invalid results.csv"),
            (trainer.csv, b"epoch,time\n1,NaN\n", "Invalid results.csv"),
            (trainer.csv, b"epoch,time\n1,0.1\n2,0.2\n", "last epoch is 2"),
            (trainer.best, b"", "Empty run artifact: weights/best.pt"),
            (trainer.last, b"not a checkpoint", "Invalid checkpoint weights/last.pt"),
        ):
            with self.subTest(message=message, payload=payload):
                good = path.read_bytes()
                path.write_bytes(payload)
                with self.assertRaisesRegex(RuntimeError, message):
                    finalize_training(self.audit, trainer, 1)
                self.assertIsNone(self.read_summary()["completion"])
                path.write_bytes(good)

        good = trainer.best.read_bytes()
        with ZipFile(io.BytesIO(good)) as archive:
            tensor = next(
                i for i in archive.infolist() if i.filename.endswith("/data/0")
            )
        name_len, extra_len = struct.unpack_from("<HH", good, tensor.header_offset + 26)
        corrupt = bytearray(good)
        corrupt[tensor.header_offset + 30 + name_len + extra_len] ^= 1
        trainer.best.write_bytes(corrupt)
        with self.assertRaisesRegex(RuntimeError, "bad CRC"):
            finalize_training(self.audit, trainer, 1)

        invalid = torch.nn.Conv2d(3, 3, 1)
        with torch.no_grad():
            invalid.weight.fill_(float("nan"))
        torch.save({"model": invalid}, trainer.best)
        with self.assertRaisesRegex(RuntimeError, "non-finite weights"):
            finalize_training(self.audit, trainer, 1)
        trainer.best.write_bytes(good)

        completion = finalize_training(self.audit, trainer, 1)
        result = self.read_summary()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["completion"], completion)
        self.assertEqual(completion["last_csv_epoch"], 1)
        for key, path in (
            ("results.csv", trainer.csv),
            ("best.pt", trainer.best),
            ("last.pt", trainer.last),
        ):
            data = path.read_bytes()
            self.assertEqual(
                completion["artifacts"][key]["sha256"], hashlib.sha256(data).hexdigest()
            )
            self.assertEqual(completion["artifacts"][key]["bytes"], len(data))


if __name__ == "__main__":
    unittest.main()
