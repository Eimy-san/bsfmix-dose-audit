"""Run with .venv/bin/python -B -m unittest discover -s code -p test_revision_near_duplicates.py."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import audit_revision_near_duplicates as audit


SCRIPT = Path(audit.__file__).resolve()
SOURCE_ONLY_RUNNER = """
import os, runpy, sys
script, stage = sys.argv[1:3]
allowed = {stage + '/' + split + '/images' for split in ('train', 'val')}
write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
def guard(event, args):
    if event not in {'open', 'os.listdir', 'os.scandir'} or not isinstance(args[0], str):
        return
    path = os.path.abspath(args[0])
    if path == stage or path.startswith(stage + '/'):
        if not any(path == d or path.startswith(d + '/') for d in allowed):
            raise AssertionError('read outside source image directories: ' + path)
        if event == 'open' and args[2] & write_flags:
            raise AssertionError('write inside staging: ' + path)
sys.addaudithook(guard)
sys.argv = [script, '--staging', stage]
runpy.run_path(script, run_name='__main__')
"""


class NearDuplicateAuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.stage = self.root / "stage"
        for split in ("train", "val"):
            (self.stage / split / "images").mkdir(parents=True)

    def save(self, split, name, value):
        path = self.stage / split / "images" / name
        image = Image.new("L", (100, 100), value) if isinstance(value, int) else value
        image.save(path)
        return path

    def cli(self, *args, expected=0):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPT),
                "--staging",
                str(self.stage),
                *map(str, args),
            ],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        if expected:
            self.assertEqual(result.stdout, "")
        else:
            self.assertEqual(result.stderr, "")
        return result

    def test_scope_enforced_even_with_unusable_test_and_metadata(self):
        t = self.save("train", "inclusion_1.png", 30)
        v = self.save("val", "inclusion_2.png", 35)
        test = self.stage / "test" / "images"
        test.mkdir(parents=True)
        (test / "poison.jpg").write_bytes(b"not an image")
        (self.stage / "manifest.json").write_bytes(b"invalid manifest")
        (self.stage / "data.yaml").write_bytes(b"invalid yaml")
        (self.stage / "train" / "labels").symlink_to(test, target_is_directory=True)
        before = {p: p.read_bytes() for p in (t, v, test / "poison.jpg")}
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                SOURCE_ONLY_RUNNER,
                str(SCRIPT),
                str(self.stage),
            ],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(
            report["scope"]["stage_image_dirs"], ["train/images", "val/images"]
        )
        self.assertEqual(report["images_scanned"], {"train": 1, "val": 1})
        self.assertEqual(report["cross_split_pairs"], 1)
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_both_gates_sensitivity_exact_bytes_and_concentration(self):
        t = self.save("train", "patches_1.png", 30)
        (self.stage / "val/images/patches_2.png").write_bytes(t.read_bytes())
        self.save("val", "patches_3.png", 35)
        self.save("val", "patches_4.png", 45)
        self.save("val", "patches_5.png", 230)
        report = json.loads(self.cli().stdout)
        self.assertEqual(report["cross_split_pairs"], 4)
        self.assertEqual(report["exact_sha256_cross_split_pairs"], 1)
        self.assertIsNone(report["manually_confirmed_near_duplicates"])
        for profile, hamming, pixel, passed in (
            ("stricter", 8, 0.03, 2),
            ("primary", 12, 0.05, 2),
            ("relaxed", 16, 0.07, 3),
        ):
            self.assertEqual(
                report["thresholds"][profile],
                {
                    "max_hamming": hamming,
                    "max_normalized_pixel_mae": pixel,
                    "hash_candidates": 4,
                    "review_candidates": passed,
                },
            )
        exact, close, relaxed_only, hash_only = report["candidate_pairs"]
        self.assertTrue(exact["same_image_sha256"])
        self.assertFalse(close["same_image_sha256"])
        self.assertEqual(close["normalized_pixel_mae"], 5 / 255)
        self.assertEqual(relaxed_only["passed_both"], ["relaxed"])
        self.assertEqual(hash_only["hamming_distance"], 0)
        self.assertEqual(hash_only["normalized_pixel_mae"], 200 / 255)
        self.assertIn("primary", hash_only["passed_hash"])
        self.assertEqual(hash_only["passed_both"], [])
        concentration = report["concentration"]["primary"]
        self.assertEqual(
            concentration["shared_endpoint_components"],
            [
                {
                    "pairs": 2,
                    "train": ["train/images/patches_1.png"],
                    "val": ["val/images/patches_2.png", "val/images/patches_3.png"],
                }
            ],
        )
        self.assertEqual(
            concentration["pairs_by_filename_prefix_not_label"],
            [
                {"train_prefix": "patches", "val_prefix": "patches", "pairs": 2},
            ],
        )

    def test_perceptual_match_after_jpeg_reencoding_but_not_unrelated_surface(self):
        rng = np.random.default_rng(42)
        surface = Image.fromarray(rng.integers(0, 256, size=(19, 17), dtype=np.uint8))
        surface = surface.resize((200, 200), Image.Resampling.BICUBIC)
        self.save("train", "original.png", surface)
        self.save("val", "reencoded.JPG", surface)
        self.save("val", "flat.png", 128)
        report = json.loads(self.cli().stdout)
        self.assertEqual(report["cross_split_pairs"], 2)
        (pair,) = report["candidate_pairs"]
        self.assertEqual(pair["val"], "val/images/reencoded.JPG")
        self.assertIn("primary", pair["passed_both"])
        self.assertGreater(pair["normalized_pixel_mae"], 0)
        self.assertFalse(pair["same_image_sha256"])

    def test_thresholds_include_equal_scores_and_clamp_probes(self):
        self.save("train", "a.png", 20)
        self.save("val", "b.png", 71)
        report = json.loads(
            self.cli("--max-hamming", "0", "--max-pixel-mae", "0.2").stdout
        )
        (pair,) = report["candidate_pairs"]
        self.assertEqual(pair["hamming_distance"], 0)
        self.assertEqual(pair["normalized_pixel_mae"], 0.2)
        self.assertEqual(pair["passed_both"], ["primary", "relaxed"])
        self.assertEqual(report["thresholds"]["stricter"]["max_hamming"], 0)
        top = json.loads(self.cli("--max-hamming", "63", "--max-pixel-mae", "1").stdout)
        self.assertEqual(top["thresholds"]["relaxed"]["max_hamming"], 63)
        self.assertEqual(top["thresholds"]["relaxed"]["max_normalized_pixel_mae"], 1)

    def test_exclusive_json_output_and_no_writes_via_stage_alias(self):
        self.save("train", "a.png", 30)
        self.save("val", "b.png", 30)
        output = self.root / "new report.json"
        self.assertEqual(self.cli("--output", output).stdout, "")
        original = output.read_bytes()
        self.assertEqual(
            json.loads(original), json.loads(self.cli("--output", "-").stdout)
        )
        self.assertIn("already exists", self.cli("--output", output, expected=2).stderr)
        self.assertEqual(output.read_bytes(), original)
        alias = self.root / "alias"
        alias.symlink_to(self.stage, target_is_directory=True)
        self.assertIn(
            "outside", self.cli("--output", alias / "result.json", expected=2).stderr
        )
        self.assertFalse((self.stage / "result.json").exists())
        dangling = self.root / "dangling.json"
        dangling.symlink_to(self.root / "missing.json")
        self.assertIn(
            "already exists", self.cli("--output", dangling, expected=2).stderr
        )
        self.assertTrue(dangling.is_symlink())
        self.assertFalse(dangling.exists())

    def test_incomplete_or_escaped_source_fails_without_report(self):
        self.save("train", "a.png", 30)
        output = self.root / "report.json"
        self.assertIn("no images", self.cli("--output", output, expected=2).stderr)
        bad = self.stage / "val/images/bad.jpg"
        bad.write_bytes(b"not a JPEG")
        self.assertIn(
            "cannot decode val/images/bad.jpg",
            self.cli("--output", output, expected=2).stderr,
        )
        self.assertFalse(output.exists())
        bad.unlink()
        test = self.stage / "test"
        test.mkdir()
        bad.symlink_to(test / "missing.jpg")
        self.assertIn(
            "unsupported entry", self.cli("--output", output, expected=2).stderr
        )
        bad.unlink()
        bad.parent.rmdir()
        bad.parent.symlink_to(test, target_is_directory=True)
        self.assertIn(
            "expected a real directory", self.cli("--output", output, expected=2).stderr
        )
        self.assertFalse(output.exists())

    def test_invalid_thresholds_are_not_silently_coerced(self):
        for flag, value in (
            ("--max-hamming", "64"),
            ("--max-hamming", "1.5"),
            ("--max-pixel-mae", "NaN"),
            ("--max-pixel-mae", "-0.01"),
        ):
            with self.subTest(flag=flag, value=value):
                self.assertIn(flag, self.cli(flag, value, expected=2).stderr)


if __name__ == "__main__":
    unittest.main()
