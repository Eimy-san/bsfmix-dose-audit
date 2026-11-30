"""Local NEU evaluator regression tests; no training, downloads, or checkpoints needed."""

import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import eval_tta
from detector_io import build_gt_coco, coco_eval
from prepare_revision_data import cli as revision_data_cli, yaml_bytes


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_digest(rows):
    return digest(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FixtureDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm2d(3)
        self.calls = []

    def forward(self, x):
        torch.testing.assert_close(x[:, :1].expand_as(x), x, rtol=0, atol=0)
        batches = self.bn.num_batches_tracked
        assert batches is not None
        self.calls.append(
            (
                self.bn.training,
                self.bn.momentum,
                int(batches),
                digest(x.cpu().numpy().tobytes()),
            )
        )
        # BSE's forward increments num_batches_tracked even with momentum=0.
        self.bn(x)
        score = 0.9 if x.mean() > 0.2 else 0.0
        # One class-0 box with IoU 2/3 against the centered GT on a square image.
        return x.new_tensor([[[384], [320], [320], [320], [score], *([[0]] * 5)]])


class MainNEUEvalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "NEU relocated tree"
        self.output = self.work / "new results"
        self.weights = self.work / "source-a.pt"
        self.weights.write_bytes(b"synthetic checkpoint a")
        self.images = self.root / "val/images"
        self.labels = self.root / "val/labels"
        self.images.mkdir(parents=True)
        self.labels.mkdir(parents=True)
        self.root.joinpath("data.yaml").write_text("path: /not/a/real/data/root\n")
        for stem, color in (
            ("a", (0, 240, 90)),
            ("b", (130, 130, 130)),
            ("c", (0, 0, 0)),
        ):
            pixels = np.full((32, 32, 3), color, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(self.images / f"{stem}.jpg"), pixels))
            self.labels.joinpath(f"{stem}.txt").write_text(
                "" if stem == "c" else "0 0.5 0.5 0.5 0.5\n"
            )
        self.loaded = []

    def mock_load(self, path):
        net = FixtureDetector()
        self.loaded.append((path, net))
        return None, net

    def args(self, run="run", *, root=None, weights=None, limit="2", extra=()):
        return [
            "--data-root",
            str(root or self.root),
            "--split",
            "val",
            "--device",
            "cpu",
            "--weights",
            str(weights or self.weights),
            "--out",
            str(self.output),
            "--run-id",
            run,
            "--limit",
            limit,
            *extra,
        ]

    def launch(self, args):
        with (
            patch.object(eval_tta, "load_model", side_effect=self.mock_load),
            redirect_stdout(io.StringIO()),
        ):
            eval_tta.main(args)

    def invalid(self, args, text):
        calls = len(self.loaded)
        with (
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as caught,
        ):
            self.launch(args)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(text, stderr.getvalue())
        self.assertEqual(len(self.loaded), calls)

    def test_source_alias_matches_legacy_coco_and_exact_selected_gt(self):
        with patch.object(
            eval_tta, "TTAMethod", side_effect=AssertionError("source must not adapt")
        ):
            self.launch(self.args())
        run = self.output / "run"
        manifest = read_json(run / "manifest.json")
        self.assertEqual(manifest["protocol"], "neu_source_evaluation")
        self.assertEqual(manifest["split"], "val")
        stream_paths = ["val/images/c.jpg", "val/images/a.jpg"]
        self.assertEqual(manifest["stream"]["images"], stream_paths)
        self.assertEqual(
            manifest["weights"]["sha256"], digest(self.weights.read_bytes())
        )
        for name, row in manifest["code"].items():
            self.assertEqual(
                row["sha256"], digest(Path(row["path"]).read_bytes()), name
            )

        inventory = {
            row["image"]["path"]: row for row in manifest["split_inventory"]["samples"]
        }
        self.assertEqual(len(inventory), 3)
        for row in inventory.values():
            for role in ("image", "label"):
                record = row[role]
                self.assertEqual(
                    record["sha256"], digest((self.root / record["path"]).read_bytes())
                )
            gray = cv2.imread(
                str(self.root / row["image"]["path"]), cv2.IMREAD_GRAYSCALE
            )
            assert gray is not None
            self.assertEqual(row["gray_sha256"], digest(gray.tobytes()))
        self.assertEqual(
            manifest["stream"]["sha256"],
            canonical_digest([inventory[p] for p in stream_paths]),
        )

        gt, names = build_gt_coco(
            "val", root=self.root, image_paths=[self.root / p for p in stream_paths]
        )
        self.assertEqual(read_json(run / "gt.json"), gt)
        dets = read_json(run / "dets_source_clean.json")
        self.assertEqual(list(dets), names)
        self.assertEqual(dets["c"], [])
        metrics = read_json(run / "metrics_source_clean.json")
        with redirect_stdout(io.StringIO()):
            old_metrics = coco_eval(gt, dets, names)
        self.assertAlmostEqual(metrics["AP50"], 1.0)
        self.assertAlmostEqual(metrics["AP50:95"], 0.4)
        self.assertEqual(metrics["AP50:95"], metrics["AP"])
        self.assertEqual({k: metrics[k] for k in old_metrics}, old_metrics)
        self.assertEqual(metrics["n_images"], len(stream_paths))
        self.assertEqual(read_json(run / "complete.json")["status"], "complete")

    def test_different_weights_use_same_frozen_stream_without_overwriting(self):
        self.output.mkdir()
        legacy = self.output / "metrics_source_clean.json"
        legacy.write_bytes(b"legacy result")
        self.launch(self.args())
        first = self.output / "run"
        before = {p.name: p.read_bytes() for p in first.iterdir()}
        manifest = json.loads(before["manifest.json"])
        expected = manifest["stream"]["sha256"]
        weights_b = self.work / "source-b.pt"
        weights_b.write_bytes(b"synthetic checkpoint b")
        root_b = self.work / "NEU moved again"
        shutil.copytree(self.root, root_b)
        same = ("--expect-stream-sha256", expected)
        self.invalid(
            self.args(root=root_b, weights=weights_b, extra=same), "File exists"
        )
        self.launch(self.args("other", root=root_b, weights=weights_b, extra=same))
        second = self.output / "other"
        manifest_b = read_json(second / "manifest.json")
        self.assertEqual(manifest_b["stream"], manifest["stream"])
        self.assertEqual(
            manifest_b["weights"]["sha256"], digest(weights_b.read_bytes())
        )
        self.assertNotEqual(
            manifest_b["weights"]["sha256"], manifest["weights"]["sha256"]
        )
        self.assertEqual(
            (second / "inputs_clean.json").read_bytes(), before["inputs_clean.json"]
        )
        self.assertEqual({p.name: p.read_bytes() for p in first.iterdir()}, before)
        self.assertEqual(legacy.read_bytes(), b"legacy result")
        (root_b / "val/labels/a.txt").write_text("0 0.5 0.5 0.4 0.5\n")
        self.invalid(
            self.args("changed", root=root_b, extra=same), "Stream SHA256 mismatch"
        )
        self.assertFalse((self.output / "changed").exists())

    def test_all_conditions_share_pre_adaptation_inputs_and_reload_models(self):
        options = (
            "--methods",
            "bse,source,bn_stats",
            "--allow-adaptation",
            "--shifts",
            "noise,clean",
            "--severities",
            "2,3",
        )
        with patch.object(eval_tta, "apply_shift", wraps=eval_tta.apply_shift) as shift:
            self.launch(self.args(extra=options))
        self.assertEqual(
            [(call.args[2], call.kwargs["key"]) for call in shift.call_args_list],
            [(2, "c"), (2, "a"), (3, "c"), (3, "a")],
        )
        run = self.output / "run"
        manifest = read_json(run / "manifest.json")
        self.assertEqual(manifest["protocol"], "neu_tta_diagnostic")
        self.assertEqual(len(self.loaded), 9)
        self.assertEqual(len({id(net) for _, net in self.loaded}), 9)
        self.assertEqual(
            {path for path, _ in self.loaded}, {str(self.weights.resolve())}
        )
        for i in range(0, len(self.loaded), 3):
            group = manifest["conditions"][i : i + 3]
            inputs = read_json(run / group[0]["inputs"])
            self.assertEqual(inputs["sha256"], canonical_digest(inputs["frames"]))
            self.assertEqual([row[0] for row in inputs["frames"]], ["c.jpg", "a.jpg"])
            bse, source, bn_stats = (net.calls for _, net in self.loaded[i : i + 3])
            self.assertEqual([r[:3] for r in bse], [(True, 0.0, 0), (True, 0.0, 1)])
            self.assertEqual([r[:3] for r in source], [(False, 0.1, 0)] * 2)
            self.assertEqual(
                [r[:3] for r in bn_stats],
                [(True, 0.1, 0), (False, 0.1, 1), (True, 0.1, 1), (False, 0.1, 2)],
            )
            self.assertEqual([r[3] for r in source], [r[3] for r in bse])
            self.assertEqual([r[3] for r in source], [r[3] for r in bn_stats[1::2]])
            for condition in group:
                self.assertEqual(condition["inputs"], group[0]["inputs"])
                self.assertEqual(
                    list(read_json(run / condition["detections"])), ["c", "a"]
                )
                metrics = read_json(run / condition["metrics"])
                self.assertEqual(metrics["input_stream_sha256"], inputs["sha256"])
                self.assertEqual(metrics["stream_sha256"], manifest["stream"]["sha256"])

    def test_validation_does_not_skip_out_of_prefix_images_or_labels(self):
        # At seed 0, b is outside the --limit 2 prefix.
        label = self.labels / "b.txt"
        good_label = label.read_bytes()
        label.unlink()
        self.invalid(self.args(), "Missing label")
        for bad in (
            b"0 only two",
            b"6 0.5 0.5 0.5 0.5",
            b"0 nan .5 .5 .5",
            b"0 .5 .5 -1 .5",
        ):
            with self.subTest(label=bad):
                label.write_bytes(bad)
                self.invalid(self.args(), "Invalid label")
        label.write_bytes(good_label)
        image = self.images / "b.jpg"
        good_image = image.read_bytes()
        image.unlink()
        self.invalid(self.args(), "Orphan label")
        image.write_bytes(good_image[:-2])
        self.invalid(self.args(), "Cannot decode image")
        image.write_bytes(good_image)
        self.assertTrue(
            cv2.imwrite(str(self.images / "b.png"), np.zeros((32, 32), np.uint8))
        )
        self.invalid(self.args(), "Duplicate images stem")
        self.assertFalse(self.output.exists())

    def test_cli_requires_explicit_split_and_root_and_adaptation_opt_in(self):
        args = self.args()
        self.invalid(args[2:], "--data-root")
        self.invalid(args[:2] + args[4:], "--split")
        self.invalid(
            self.args(extra=("--methods", "source,bse")), "only permits source"
        )
        self.invalid(self.args(weights=self.work / "missing.pt"), "missing.pt")
        self.invalid(self.args(extra=("--shifts", "clean,clean")), "--shifts")
        self.invalid(self.args(extra=("--severities", "2,2")), "--severities")
        self.invalid(self.args("../outside"), "--run-id")
        self.assertFalse(self.output.exists())

    def test_staged_stream_survives_relocation_and_detects_tampering(self):
        (self.root / "data.yaml").write_bytes(yaml_bytes())
        for split, color in (("train", 71), ("test", 191)):
            split_root = self.root / split
            (split_root / "images").mkdir(parents=True)
            (split_root / "labels").mkdir()
            self.assertTrue(
                cv2.imwrite(
                    str(split_root / "images/frame.png"),
                    np.full((32, 32), color, np.uint8),
                )
            )
            (split_root / "labels/frame.txt").write_text("")
        stage = self.work / "frozen NEU"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                revision_data_cli(
                    ["stage-neu", "--neu-root", str(self.root), "--output", str(stage)]
                ),
                0,
            )
        shifts = ("--shifts", "noise", "--severities", "2")
        self.launch(self.args(root=stage, extra=shifts))
        first = self.output / "run"
        manifest = read_json(first / "manifest.json")
        self.assertEqual(
            manifest["staging_manifest"]["sha256"],
            digest((stage / "manifest.json").read_bytes()),
        )
        stage = stage.rename(self.work / "relocated stage")
        same = ("--expect-stream-sha256", manifest["stream"]["sha256"])
        self.launch(self.args("moved", root=stage, extra=(*shifts, *same)))
        second = self.output / "moved"
        relocated = read_json(second / "manifest.json")
        self.assertNotEqual(manifest["dataset_root"], relocated["dataset_root"])
        self.assertEqual(manifest["stream"], relocated["stream"])
        self.assertEqual(manifest["split_inventory"], relocated["split_inventory"])
        self.assertEqual(
            manifest["staging_manifest"]["sha256"],
            relocated["staging_manifest"]["sha256"],
        )
        for name in ("inputs_noise_s2.json", "gt.json", "dets_source_noise_s2.json"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        self.assertEqual(self.loaded[0][1].calls, self.loaded[1][1].calls)
        (stage / "val/images/b.jpg").unlink()
        (stage / "val/labels/b.txt").unlink()
        self.invalid(self.args("missing", root=stage), "b.jpg")
        self.assertFalse((self.output / "missing").exists())

    def test_label_spacing_accepted_by_validator_is_used_by_ground_truth(self):
        (self.labels / "a.txt").write_bytes(b"0\x0b0.5 0.5 0.5 0.5\r\n")
        self.launch(self.args())
        annotations = read_json(self.output / "run/gt.json")["annotations"]
        self.assertEqual(len(annotations), 1)
        self.assertEqual(annotations[0]["bbox"], [8.0, 8.0, 16.0, 16.0])

    def test_empty_predictions_preserve_coco_zero_vs_undefined(self):
        no_boxes = (np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int))
        with patch.object(eval_tta, "predict", return_value=no_boxes):
            self.launch(self.args("with-gt"))
            (self.labels / "a.txt").write_bytes(b"")
            self.launch(self.args("background-only"))
        for run, ap in (("with-gt", 0.0), ("background-only", -1.0)):
            with self.subTest(run=run):
                metrics = read_json(self.output / run / "metrics_source_clean.json")
                for key in ("AP", "AP50", "AP50:95", "AP75", "AR100"):
                    self.assertEqual(metrics[key], ap, key)
                self.assertEqual(metrics["APl"], -1.0)

    def test_checkpoint_change_during_load_does_not_complete_run(self):
        def mutate(path):
            result = self.mock_load(path)
            self.weights.write_bytes(b"new checkpoint bytes")
            return result

        with (
            patch.object(eval_tta, "load_model", side_effect=mutate),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "Checkpoint changed while loading"):
                eval_tta.main(self.args())
        run = self.output / "run"
        self.assertTrue((run / "manifest.json").is_file())
        self.assertFalse((run / "complete.json").exists())
        self.assertFalse((run / "metrics_source_clean.json").exists())


if __name__ == "__main__":
    unittest.main()
