"""Run offline with unittest discover -s code -p test_revision_visibility_review.py."""

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

import calibrate_revision_rms as rms
import export_revision_visibility_review as review
import test_revision_rms_calibration as fixture


class VisibilityReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def run_cli(self, script, status, *args):
        env = dict(os.environ, OMP_NUM_THREADS="1")
        for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
            env.pop(key, None)
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                fixture.OFFLINE_BOOTSTRAP,
                str(Path(script.__file__).resolve()),
                *map(str, args),
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result

    def freeze(self, *, real=False, replay=True):
        stage = fixture.CalibrationTests.make_stage(self, real=real)
        artifact = self.root / "frozen.json"
        self.run_cli(
            rms,
            0,
            "--staging",
            stage,
            "--output",
            artifact,
            "--seed",
            13,
            "--replay-fraction",
            0.5,
            "--imgsz",
            64,
            "--batch",
            4,
            "--probability",
            1,
            *(("--replay",) if replay else ()),
        )
        return stage, artifact

    def run_review(self, status, stage, artifact, out, key):
        return self.run_cli(
            review,
            status,
            "--staging",
            stage,
            "--rms-artifact",
            artifact,
            "--output",
            out,
            "--blind-key",
            key,
            "--non-commercial",
        )

    def test_fixed_hash_top_40_per_band_and_duplicate_rejection(self):
        attempts = [
            (
                "high" if i % 2 else "low",
                {
                    "image": {
                        "path": f"train/images/{i}.png",
                        "sha256": sha256(str(i).encode()).hexdigest(),
                    }
                },
            )
            for i in range(201)
        ]
        for sequence in (attempts, reversed(attempts)):
            shortlist = review.Shortlist()
            for band, row in sequence:
                shortlist.offer(band, row)
                self.assertLessEqual(len(shortlist.bands[band]), 40)
            for band in rms.BANDS:
                expected = sorted(
                    (
                        sha256(
                            f"revision-visibility-attempt-v1:{b}:{row['image']['sha256']}".encode()
                        ).hexdigest(),
                        row["image"]["path"],
                    )
                    for b, row in attempts
                    if b == band
                )
                self.assertEqual(shortlist.counts[band], len(expected))
                self.assertEqual(
                    [(a.rank, a.source_id) for a in shortlist.bands[band]],
                    expected[:40],
                )
            original = attempts[0][1]["image"]
            for repeat in (
                original,
                dict(original, path="train/images/alias.png"),
                dict(original, sha256="a" * 64),
            ):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    shortlist.offer("high", {"image": repeat})

    def test_integer_box_boundaries_and_source_contrast_alignment(self):
        self.assertEqual(review.pixel_box((0.5, 0.5, 1.0, 1.0), 32, 17), (0, 0, 32, 17))
        self.assertEqual(
            review.pixel_box((0.96, 0.96, 0.08, 0.08), 32, 17), (29, 15, 32, 17)
        )
        for box in (
            (0.98, 0.5, 0.5, 0.5),
            (0.5, 0.1, 0.2, 0.3),
            (0.5, 0.5, 0, 0.5),
            (float("nan"), 0.5, 0.1, 0.1),
        ):
            with self.assertRaises(ValueError):
                review.pixel_box(box, 32, 17)
        w, h = 24, 16
        left = review.box_record((0, 0, 5, 5), w, h, 0)
        whole = review.box_record((0, 0, w, h), w, h, 0)
        right = review.box_record((15, 10, 19, 14), w, h, 0)
        scored = review.source_contrast([left, right], [0.15, 0.3], False, w, h)
        self.assertEqual([row["source_contrast_rms"] for row in scored], [0.15, 0.3])
        blind = review.source_contrast([whole, left], [], True, w, h)
        self.assertEqual([row["source_contrast_rms"] for row in blind], [None, None])

    def test_offline_cli_writes_blind_pair_sheets_and_refuses_overwrite(self):
        stage, artifact = self.freeze(real=True)
        frozen = json.loads(artifact.read_bytes())
        stage_before = fixture.CalibrationTests.snapshot(stage)
        out, key_path = self.root / "blind review", self.root / "custodian key.json"
        self.run_review(0, stage, artifact, out, key_path)
        key = json.loads(key_path.read_bytes())
        self.assertEqual(key_path.stat().st_mode & 0o077, 0)
        self.assertEqual(
            key["rms_artifact_sha256"], sha256(artifact.read_bytes()).hexdigest()
        )
        self.assertTrue(key["frozen_loader_trace_checked"])
        self.assertEqual(
            key["attempts_by_band"],
            {
                b: frozen["replay"]["diagnostics"]["modes"]["soft-visible"][b]["n"]
                for b in rms.BANDS
            },
        )
        self.assertTrue(all(n > 0 for n in key["selected_by_band"].values()))
        self.assertEqual(key["attempts_by_band"], key["selected_by_band"])
        self.assertEqual(len(key["cases"]), 8)

        case_ids = {case["case_id"] for case in key["cases"]}
        self.assertEqual(
            {p.name for p in out.iterdir()},
            case_ids | {"README.txt", "box_scores.csv", "image_scores.csv"},
        )
        changed = 0
        n_box_ratings = 0
        for case in key["cases"]:
            self.assertRegex(case["case_id"], r"^case-[a-f0-9]{24}$")
            self.assertEqual({case["A"], case["B"]}, {"soft-visible", "soft-matched"})
            batch_members = frozen["replay"]["source_ids_by_batch"][
                case["replay_batch_index"]
            ]
            self.assertEqual(
                batch_members[case["source_batch_slot"]],
                case["source"]["image"]["path"],
            )
            self.assertEqual(
                batch_members[case["donor_batch_slot"]], case["donor"]["image"]["path"]
            )
            self.assertNotEqual(case["source"], case["donor"])
            folder = out / case["case_id"]
            self.assertEqual(
                {p.name for p in folder.iterdir()},
                {"A.png", "B.png", "source.png", "compare.png"},
            )
            pixels = {}
            for name in ("source.png", "A.png", "B.png", "compare.png"):
                self.assertEqual(
                    sha256((folder / name).read_bytes()).hexdigest(),
                    case["png_sha256"][name],
                )
                with Image.open(folder / name) as im:
                    self.assertEqual(im.mode, "RGB")
                    self.assertFalse(im.info)
                    if name == "compare.png":
                        self.assertEqual(im.size, (240, 118))
                        self.assertEqual(
                            im.crop((88, 42, 152, 106)).tobytes(), pixels["A.png"]
                        )
                        self.assertEqual(
                            im.crop((164, 42, 228, 106)).tobytes(), pixels["B.png"]
                        )
                    else:
                        self.assertEqual(im.size, (64, 64))
                        pixels[name] = im.tobytes()
            for view in ("A", "B"):
                if case[case[view].replace("-", "_")]["rms"] == 0:
                    self.assertEqual(pixels[view + ".png"], pixels["source.png"])
                changed += pixels[view + ".png"] != pixels["source.png"]
            for frame in (case["staged_source"], case["aligned_source"]):
                for box in frame["boxes"]:
                    x0, y0, x1, y1 = box["xyxy_px"]
                    self.assertTrue(
                        0 <= x0 < x1 <= frame["width_px"]
                        and 0 <= y0 < y1 <= frame["height_px"]
                    )
                    self.assertEqual(box["area_px"], (x1 - x0) * (y1 - y0))
            for box in case["aligned_source"]["boxes"]:
                contrast = box["source_contrast_rms"]
                self.assertTrue(contrast is None or 0 <= contrast <= 1)
                n_box_ratings += 2
        self.assertGreater(changed, 0)
        self.assertGreater(n_box_ratings, 0)
        for filename, n, prefix in (
            ("box_scores.csv", n_box_ratings, 3),
            ("image_scores.csv", len(case_ids) * 2, 2),
        ):
            text = (out / filename).read_text(encoding="ascii")
            self.assertNotRegex(text, r"soft|rms|train/|band|sha256")
            header, *rows = csv.reader(text.splitlines())
            self.assertEqual(len(rows), n)
            self.assertTrue(all(r[0] in case_ids and r[1] in ("A", "B") for r in rows))
            self.assertTrue(
                all(r[prefix:] == [""] * (len(header) - prefix) for r in rows)
            )

        before = fixture.CalibrationTests.snapshot(out)
        existing_key = key_path.read_bytes()
        for requested_output, requested_key in (
            (out, self.root / "other.json"),
            (self.root / "other", key_path),
        ):
            result = self.run_review(
                2, stage, artifact, requested_output, requested_key
            )
            self.assertIn("already exists", result.stderr)
        self.assertEqual(fixture.CalibrationTests.snapshot(out), before)
        self.assertEqual(key_path.read_bytes(), existing_key)
        self.assertEqual(fixture.CalibrationTests.snapshot(stage), stage_before)

    def test_offline_fixture_and_refuses_mismatched_artifact_or_output_paths(self):
        stage, artifact = self.freeze(replay=False)
        out, key = self.root / "review", self.root / "key.json"
        self.run_review(0, stage, artifact, out, key)
        original_key = json.loads(key.read_bytes())
        self.assertFalse(original_key["frozen_loader_trace_checked"])
        fresh_out, fresh_key = self.root / "review2", self.root / "key2.json"
        self.run_review(0, stage, artifact, fresh_out, fresh_key)
        new_key = json.loads(fresh_key.read_bytes())
        self.assertEqual(
            {case["rank"] for case in original_key["cases"]},
            {case["rank"] for case in new_key["cases"]},
        )
        self.assertTrue(
            {case["case_id"] for case in original_key["cases"]}.isdisjoint(
                {case["case_id"] for case in new_key["cases"]}
            )
        )
        out, key = self.root / "never-created", self.root / "never-created.json"
        self.assertIn(
            "outside", self.run_review(2, stage, artifact, stage / "nested", key).stderr
        )
        self.assertIn("outside", self.run_review(2, stage, artifact, out, out).stderr)

        obj = json.loads(artifact.read_bytes())
        wrong = self.root / "wrong.json"
        wrong.write_text(json.dumps(dict(obj, source_id="0" * 64)))
        self.assertIn(
            "same verified", self.run_review(2, stage, wrong, out, key).stderr
        )
        obj["replay"]["members"].append(obj["replay"]["members"][0])
        wrong.write_text(json.dumps(obj))
        self.assertIn(
            "frozen membership", self.run_review(2, stage, wrong, out, key).stderr
        )
        self.assertFalse(out.exists())
        self.assertFalse(key.exists())


if __name__ == "__main__":
    unittest.main()
