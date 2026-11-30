"""Run locally: .venv/bin/python -B -m unittest discover -s code -p test_revision_rms_calibration.py."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

import calibrate_revision_rms as calibration
import prepare_revision_data as revision


SCRIPT = Path(calibration.__file__).resolve()
# Exercise the CLI entry point in a fresh process and fail on any attempt to go online.
OFFLINE_BOOTSTRAP = """
import os, runpy, socket, sys
def deny(*args, **kwargs):
    raise AssertionError('unexpected network access during RMS calibration')
socket.socket.connect = socket.socket.connect_ex = socket.socket.sendto = deny
socket.getaddrinfo = deny
sys.argv.pop(0)
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name='__main__')
"""


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def make_stage(self, *, real=False):
        raw = self.root / "sample source"
        stage = self.root / "verified staging"
        used = set()
        for split, n in (("train", 16), ("val", 1), ("test", 1)):
            images, labels = raw / split / "images", raw / split / "labels"
            images.mkdir(parents=True)
            labels.mkdir()
            if real:
                local = revision.DEFAULTS["neu"] / split
                copied = 0
                for path in sorted((local / "images").glob("*.jpg")):
                    data = path.read_bytes()
                    digest = sha256(data).hexdigest()
                    if digest in used:
                        continue
                    label = local / "labels" / (path.stem + ".txt")
                    if not label.is_file():
                        continue
                    used.add(digest)
                    (images / path.name).write_bytes(data)
                    (labels / label.name).write_bytes(label.read_bytes())
                    copied += 1
                    if copied == n:
                        break
                else:
                    self.skipTest(
                        f"not enough local NEU {split} pairs for the real-data smoke test"
                    )
            else:
                for i in range(n):
                    img = Image.new("L", (28, 16))
                    offset = i + 31 * revision.SPLITS.index(split)
                    img.putdata(
                        [(j * (offset + 1) + offset) % 251 for j in range(28 * 16)]
                    )
                    img.save(images / f"case_{i:02}.png")
                    (labels / f"case_{i:02}.txt").write_text(
                        "0 0.5 0.5 0.5 0.5\n", encoding="ascii"
                    )
        (raw / "data.yaml").write_bytes(revision.yaml_bytes())
        audit = revision.audit_dataset("neu", raw)
        self.assertEqual(audit.issues, [])
        kept, excluded, blockers = revision.stage_selection(audit, False)
        self.assertEqual((excluded, blockers), ([], []))
        revision.write_stage(audit, audit.report(), stage, kept, excluded, [], False)
        self.assertEqual(revision.verify_stage(stage), 18)
        return stage

    def run_cli(self, expected, stage, output, *flags):
        env = dict(os.environ, OMP_NUM_THREADS="1")
        for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
            env.pop(key, None)
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                OFFLINE_BOOTSTRAP,
                str(SCRIPT),
                "--staging",
                str(stage),
                "--output",
                str(output),
                *flags,
            ],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    @staticmethod
    def snapshot(tree):
        return {
            p.relative_to(tree): sha256(p.read_bytes()).hexdigest()
            for p in tree.rglob("*")
            if p.is_file()
        }

    def test_train_only_hash_group_partition_is_repeatable(self):
        stage = self.make_stage()
        _, rows = calibration.load_source(stage)
        original = next(row for row in rows if row["split"] == "train")
        alias = {
            **original,
            "image": {**original["image"], "path": "train/images/alias.png"},
        }
        # The staging writer normally drops duplicates. The splitter must keep
        # identical image bytes together even if handed different IDs for them.
        augmented = rows + [alias]
        pair = calibration.partition_train(augmented, 11, 0.3)
        self.assertEqual(
            pair, calibration.partition_train(list(reversed(augmented)), 11, 0.3)
        )
        self.assertNotEqual(pair, calibration.partition_train(augmented, 12, 0.3))
        left, right = pair
        self.assertTrue(all(r["split"] == "train" for r in left + right))
        self.assertEqual(len(left + right), 17)
        self.assertTrue(
            {r["image"]["sha256"] for r in left}.isdisjoint(
                r["image"]["sha256"] for r in right
            )
        )
        self.assertEqual(original in left, alias in left)
        with self.assertRaisesRegex(ValueError, "four distinct"):
            calibration.partition_train([original, alias], 11, 0.3)

    def test_hash_is_raw_manifest_bytes_and_verification_rejects_tampering(self):
        stage = self.make_stage()
        manifest = stage / revision.MANIFEST
        raw = manifest.read_bytes()
        source_id, members = calibration.load_source(stage)
        self.assertEqual(source_id, sha256(raw).hexdigest())
        changed = raw + b"\n "
        manifest.write_bytes(changed)
        self.assertEqual(
            calibration.load_source(stage), (sha256(changed).hexdigest(), members)
        )
        (stage / members[-1]["label"]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA256/size"):
            calibration.load_source(stage)

    def test_writer_does_not_overwrite_file_or_dangling_link(self):
        output = self.root / "budget.json"
        calibration.write_new_json(output, {"original": True})
        before = output.read_bytes()
        with self.assertRaises(FileExistsError):
            calibration.write_new_json(output, {"original": False})
        self.assertEqual(output.read_bytes(), before)
        link = self.root / "link.json"
        absent = self.root / "missing.json"
        link.symlink_to(absent)
        with self.assertRaises(FileExistsError):
            calibration.write_new_json(link, {})
        self.assertTrue(link.is_symlink())
        self.assertFalse(absent.exists())
        self.assertEqual(set(self.root.iterdir()), {output, link})

    def test_cli_refuses_output_in_staging_and_invalid_imgsz(self):
        stage = self.make_stage()
        before = self.snapshot(stage)
        result = self.run_cli(2, stage, stage / "budget.json")
        self.assertIn("outside staging", result.stderr)
        output = self.root / "budget.json"
        result = self.run_cli(2, stage, output, "--imgsz", "65")
        self.assertIn("multiple of 32", result.stderr)
        self.assertFalse(output.exists())
        self.assertEqual(self.snapshot(stage), before)

    def test_optional_replay_and_missing_band_failure(self):
        stage = self.make_stage()
        output = self.root / "budget.json"
        flags = ("--imgsz", "64", "--batch", "4")
        failed = self.run_cli(2, stage, output, *flags, "--probability", "1e-100")
        self.assertIn("Expected nonempty", failed.stderr)
        self.assertFalse(output.exists())

        self.run_cli(0, stage, output, *flags, "--probability", "1")
        artifact = json.loads(output.read_bytes())
        self.assertFalse(artifact["replay"]["ran"])
        self.assertEqual(len(artifact["replay"]["members"]), 4)
        self.assertNotIn("source_ids_by_batch", artifact["replay"])
        self.assertNotIn("diagnostics", artifact["replay"])

    def test_training_cli_binds_verified_budget_and_fails_on_mismatch(self):
        from train import parse_args, training_overrides
        from revision_train_inputs import bind_revision_augmentation

        stage = self.make_stage(real=True)
        output = self.root / "calibration-for-train.json"
        self.run_cli(
            0, stage, output, "--imgsz", "64", "--batch", "4", "--probability", "1"
        )
        yaml = stage / "data.local.yaml"
        args, cfg = parse_args(
            [
                "--mode",
                "soft-matched",
                "--device",
                "cpu",
                "--imgsz",
                "64",
                "--batch",
                "4",
                "--aug-prob",
                "1",
                "--revision-stage",
                str(stage),
                "--rms-budget",
                str(output),
            ]
        )

        def bind():
            overrides = training_overrides(
                args, Path("not-loaded.pt"), yaml, self.root / "unused"
            )
            return bind_revision_augmentation(args, cfg, yaml, overrides)

        matched, evidence = bind()
        self.assertEqual(matched.mode, "soft-matched")
        self.assertEqual(matched.rms_budget.source_id, evidence["manifest_sha256"])
        self.assertEqual(
            evidence["rms_calibration"]["sha256"],
            sha256(output.read_bytes()).hexdigest(),
        )
        record = json.loads(output.read_text())
        record["recipe"]["visibility_floor"] = 0.1
        output.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "recipe differs"):
            bind()
        record["source_id"] = "0" * 64
        output.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "same verified source-train"):
            bind()

    def test_real_neu_offline_train_batches_and_replay(self):
        stage = self.make_stage(real=True)
        before = self.snapshot(stage)
        output = self.root / "rms budget.json"
        flags = (
            "--imgsz",
            "64",
            "--batch",
            "4",
            "--seed",
            "13",
            "--aug-seed",
            "91",
            "--probability",
            "1",
            "--soft-alpha",
            "0.4",
            "--visibility-floor",
            "0.9",
            "--low-min",
            "0.07",
            "--low-max",
            "0.15",
            "--high-inner",
            "0.22",
            "--high-outer",
            "0.46",
            "--replay-fraction",
            "0.5",
            "--replay",
            "--budget-tolerance",
            "0.0002",
        )
        self.run_cli(0, stage, output, *flags)
        artifact = json.loads(output.read_bytes())
        self.assertEqual(artifact["schema_version"], 1)
        self.assertEqual(artifact["source_id"], before[Path(revision.MANIFEST)])
        self.assertEqual(
            artifact["recipe"],
            {
                "imgsz": 64,
                "batch": 4,
                "probability": 1.0,
                "soft_alpha": 0.4,
                "visibility_floor": 0.9,
                "low_min": 0.07,
                "low_max": 0.15,
                "high_inner": 0.22,
                "high_outer": 0.46,
            },
        )
        self.assertEqual(artifact["budget"]["schema"], 2)
        bands = artifact["budget"]["bands"]
        self.assertEqual(set(bands), {"low", "high"})
        total_doses = 0
        for spec in bands.values():
            doses = spec["marginal"]
            self.assertTrue(doses)
            self.assertEqual(doses, sorted(doses))
            self.assertTrue(all(0 <= v <= 1 for v in doses))
            self.assertEqual(len(spec["buckets"]), len(spec["edges"]) + 1)
            total_doses += len(doses)
        self.assertGreater(
            max(bands["low"]["marginal"] + bands["high"]["marginal"]), 0.0
        )
        self.assertEqual(total_doses, 8)
        self.assertEqual(artifact["device"]["batch"], "cpu")
        self.assertEqual(artifact["seeds"]["calibration_proposal"], 91)
        self.assertNotEqual(artifact["seeds"]["replay_proposal"], 91)
        ids = []
        for key in ("calibration", "replay"):
            part = artifact[key]
            self.assertEqual(part["effective_batch"], 4)
            self.assertIn("RandomHSV", part["transform_classes"])
            self.assertIn("RandomFlip", part["transform_classes"])
            self.assertEqual(
                [len(batch) for batch in part["source_ids_by_batch"]], [4, 4]
            )
            ordered = [p for batch in part["source_ids_by_batch"] for p in batch]
            self.assertCountEqual(
                ordered, [row["image"]["path"] for row in part["members"]]
            )
            self.assertTrue(all(path.startswith("train/images/") for path in ordered))
            ids.append(set(ordered))
        self.assertTrue(ids[0].isdisjoint(ids[1]))
        self.assertTrue(artifact["replay"]["ran"])
        replay = artifact["replay"]["diagnostics"]
        self.assertEqual(replay["tolerance"], 0.0002)
        self.assertEqual(replay["seen_images"], 8)
        self.assertEqual(
            set(replay["modes"]), {"soft-visible", "soft-matched", "soft-free"}
        )
        for bands in replay["modes"].values():
            self.assertEqual(sum(band["n"] for band in bands.values()), 8)
            for band in bands.values():
                if band["n"]:
                    self.assertEqual(band["zero_rate"], band["zero_n"] / band["n"])
                    self.assertTrue(0 <= band["quantiles"]["p50"] <= 1)
        for band in replay["modes"]["soft-matched"].values():
            self.assertEqual(band["n"], band["target"]["n"])
            self.assertTrue(0 <= band["outside_tolerance_n"] <= band["n"])

        original = output.read_bytes()
        repeat = self.root / "repeat.json"
        self.run_cli(0, stage, repeat, *flags)
        self.assertEqual(repeat.read_bytes(), original)
        result = self.run_cli(2, stage, output, *flags)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(self.snapshot(stage), before)


if __name__ == "__main__":
    unittest.main()
