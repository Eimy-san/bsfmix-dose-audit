"""Small local regression tests; synthetic images and detector outputs only."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import eval_transfer
import pilot_wbf
from detector_io import build_gt_coco, coco_eval, new_eval_run, predict, save_eval_json
from shift_suite import shift_seed
from wbf_tta import wbf_merge


class FixtureDetector(torch.nn.Module):
    def forward(self, x):
        # Two overlapping boxes of different classes, plus a separate box.
        scores = [[0.9, 0.1, 0.7], [0.1, 0.8, 0.1]] if x.mean() > 0.2 else [[0] * 3] * 2
        return x.new_tensor(
            [
                [
                    [320, 320, 560],
                    [320, 320, 560],
                    [320, 320, 40],
                    [320, 320, 40],
                    *scores,
                ]
            ]
        )


class EvalProtocolTests(unittest.TestCase):
    def test_nms_groups_candidates_before_detection_cap(self):
        net, x = FixtureDetector(), torch.ones((1, 3, 1, 1))
        legacy = predict(net, x, max_det=2)
        pooled = predict(net, x, max_det=2, agnostic_nms=True)
        np.testing.assert_array_equal(legacy[2], [0, 1])
        np.testing.assert_array_equal(pooled[2], [0, 0])
        np.testing.assert_allclose(pooled[1], [0.9, 0.7])
        self.assertEqual(
            predict(net, torch.zeros_like(x), agnostic_nms=True)[0].shape, (0, 4)
        )

    def test_single_view_identity_keeps_overlaps_order_precision_and_empty_shape(self):
        boxes = np.array([[1.123456789, 1, 10, 10, 0.3, 1], [1, 1, 10, 10, 0.9, 1]])
        for input_boxes in (boxes, np.empty((0, 6), dtype=np.float64)):
            merged = wbf_merge([input_boxes], weights=[0.8])
            np.testing.assert_array_equal(merged, input_boxes)
            self.assertEqual(merged.dtype, input_boxes.dtype)
            self.assertIsNot(merged, input_boxes)
        self.assertEqual(wbf_merge([boxes[:1], boxes[1:]]).shape, (1, 6))

    def test_shared_shift_seed_matches_legacy_eval_and_is_cross_process(self):
        key = "sample_\u03b2"
        legacy = int(hashlib.md5(key.encode()).hexdigest(), 16) % 2**31 + 2 * 7919
        self.assertEqual(shift_seed(key, 2), legacy)
        script = (
            "import hashlib; import numpy as np; from shift_suite import apply_shift; "
            "img=np.full((32,32),128,dtype=np.uint8); "
            "print([hashlib.sha256(apply_shift(n,img,2,key='a').tobytes()).hexdigest() "
            "for n in ('noise','lowfreq_warp')])"
        )
        results = [
            subprocess.check_output(
                [sys.executable, "-B", "-c", script],
                cwd=Path(__file__).resolve().parent,
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
            )
            for seed in ("1", "2")
        ]
        self.assertEqual(*results)

    def make_fixture(self, work, *, transfer):
        root = work / "dataset"
        img_dir = root / ("images/test" if transfer else "test/images")
        lbl_dir = root / ("labels/test" if transfer else "test/labels")
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for stem, val in (("a", 128), ("b", 128), ("c", 0)):
            self.assertTrue(
                cv2.imwrite(
                    str(img_dir / f"{stem}.jpg"), np.full((32, 32), val, np.uint8)
                )
            )
        for stem in ("a", "b"):
            (lbl_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        weights = work / "mock.pt"
        weights.write_bytes(b"local checkpoint fixture")
        out = work / "results"
        out.mkdir()
        (out / "gc10_source.json").write_text("legacy\n")
        return root, img_dir, lbl_dir, weights, out

    def test_transfer_scores_only_the_selected_gt_and_refuses_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            root, img_dir, lbl_dir, weights, out = self.make_fixture(
                Path(d), transfer=True
            )
            args = [
                "--weights",
                str(weights),
                "--methods",
                "source",
                "--limit",
                "2",
                "--out",
                str(out),
                "--run-id",
                "folded",
                "--post-collapse-nms",
            ]
            run = out / "folded"
            with (
                patch.object(eval_transfer, "GC10_ROOT", root),
                patch.object(
                    eval_transfer, "load_model", return_value=(None, FixtureDetector())
                ) as loader,
                patch.object(torch.backends.mps, "is_available", return_value=False),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()) as stderr,
            ):
                eval_transfer.main(args)
                before = {p.name: p.read_bytes() for p in run.iterdir()}
                with self.assertRaises(SystemExit) as err:
                    eval_transfer.main(args)
                self.assertEqual(err.exception.code, 2)
                self.assertIn("File exists", stderr.getvalue())
                loader.assert_called_once_with(str(weights.resolve()))
                self.assertEqual(
                    before, {p.name: p.read_bytes() for p in run.iterdir()}
                )
                dets = json.loads(before["dets_gc10_source.json"])
                full_gt, all_names = build_gt_coco(
                    single_class=True, img_dir=img_dir, lbl_dir=lbl_dir
                )
                self.assertLess(
                    coco_eval(full_gt, dets, all_names, single_class=True)["AP50"], 0.6
                )
            manifest = json.loads(before["manifest.json"])
            self.assertEqual(
                manifest["weights"]["sha256"],
                hashlib.sha256(weights.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                manifest["stream"]["images"], ["images/test/c.jpg", "images/test/a.jpg"]
            )
            self.assertEqual(
                manifest["detector"]["nms_mode"], "post_collapse_class_agnostic"
            )
            self.assertIn("low-frequency-dominated", manifest["interpretation"])
            self.assertEqual(list(dets), ["c", "a"])
            self.assertEqual(dets["c"], [])
            self.assertEqual(len(dets["a"]), 2)
            self.assertTrue(all(row[-1] == 0 for row in dets["a"]))
            gt = json.loads(before["gt.json"])
            self.assertEqual(
                [im["file_name"] for im in gt["images"]], ["a.jpg", "c.jpg"]
            )
            self.assertEqual(len(gt["annotations"]), 1)
            metrics = json.loads(before["gc10_source.json"])
            self.assertEqual(metrics["n_images"], 2)
            self.assertAlmostEqual(metrics["AP50"], 1.0)
            self.assertIn("complete.json", before)
            self.assertEqual((out / "gc10_source.json").read_text(), "legacy\n")

    def test_wbf_saves_paired_source_predictions_without_rerunning_orig(self):
        with tempfile.TemporaryDirectory() as d:
            root, _, _, weights, out = self.make_fixture(Path(d), transfer=False)
            run = out / "pilot"
            with (
                patch.object(pilot_wbf, "DATA_ROOT", root),
                patch.object(
                    pilot_wbf, "load_model", return_value=(None, FixtureDetector())
                ),
                patch.object(pilot_wbf, "predict", wraps=predict) as infer,
                patch.object(
                    pilot_wbf, "apply_shift", wraps=pilot_wbf.apply_shift
                ) as corrupt,
                patch.object(torch.backends.mps, "is_available", return_value=False),
                redirect_stdout(io.StringIO()),
            ):
                pilot_wbf.main(
                    [
                        "--weights",
                        str(weights),
                        "--shifts",
                        "clean,noise",
                        "--limit",
                        "2",
                        "--out",
                        str(out),
                        "--run-id",
                        "pilot",
                    ]
                )
            self.assertEqual(infer.call_count, 6)
            self.assertEqual(
                [call.kwargs["key"] for call in corrupt.call_args_list], ["c", "a"]
            )
            manifest = json.loads((run / "manifest.json").read_text())
            self.assertEqual(
                manifest["stream"]["images"], ["test/images/c.jpg", "test/images/a.jpg"]
            )
            clean, noise = manifest["conditions"]
            self.assertEqual(clean["variants"], ["orig"])
            self.assertEqual(noise["variants"], ["orig", "unsharp"])
            for kind in ("detections", "metrics"):
                self.assertEqual(
                    (run / clean["source"][kind]).read_bytes(),
                    (run / clean["wbf"][kind]).read_bytes(),
                )
            for arm in ("source", "wbf"):
                self.assertEqual(
                    list(json.loads((run / noise[arm]["detections"]).read_text())),
                    ["c", "a"],
                )
                self.assertEqual(
                    json.loads((run / noise[arm]["metrics"]).read_text())["n_images"], 2
                )
            self.assertTrue((run / "complete.json").exists())

    def test_generated_run_ids_and_exclusive_json(self):
        with tempfile.TemporaryDirectory() as d:
            first, second = new_eval_run(d), new_eval_run(d)
            self.assertNotEqual(first, second)
            target = first / "metrics.json"
            save_eval_json(target, {"value": "old"})
            with self.assertRaises(FileExistsError):
                save_eval_json(target, {"value": "new"})
            self.assertEqual(json.loads(target.read_text()), {"value": "old"})


if __name__ == "__main__":
    unittest.main()
