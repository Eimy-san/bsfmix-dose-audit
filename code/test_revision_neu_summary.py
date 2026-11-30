"""Offline tests using small JSON artifacts shaped like eval_tta.py output."""

import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import summarize_revision_neu as summary


SHIFTS = (
    "brightness",
    "gamma",
    "contrast",
    "lowfreq_warp",
    "blur",
    "noise",
    "jpeg",
    "defocus",
)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record_hash(obj):
    return sha(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    )


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_id(path, content):
    return {
        "path": path,
        "size_bytes": len(content.encode("utf-8")),
        "sha256": sha(content),
    }


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "evals"
        self.root.mkdir()
        self.out = self.work / "summary.json"
        self.mapping = self.work / "weights.json"

    def make_run(
        self,
        arm="base",
        seed=4,
        *,
        grid=False,
        declare=True,
        values=None,
        reverse=False,
    ):
        if values is None:
            values = {}
        run_id = f"{arm}-s{seed}"
        run = self.root / run_id
        run.mkdir()
        names = ["a.jpg", "b.jpg"]
        categories = [
            "crazing",
            "inclusion",
            "patches",
            "pitted_surface",
            "rolled-in_scale",
            "scratches",
        ]
        samples = [
            {
                "image": file_id(f"test/images/{name}", f"picture {name}"),
                "label": file_id(f"test/labels/{Path(name).stem}.txt", label),
                "gray_shape_hw": [16, 24],
                "gray_sha256": sha(f"gray {name}"),
            }
            for name, label in zip(names, ("", "0 0.5 0.5 0.5 0.5\n"))
        ]
        ordered = samples[::-1]
        clean_frames = [[name, [16, 24], sha(f"gray {name}")] for name in names[::-1]]
        stream_hash = record_hash(ordered)
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "protocol": "neu_source_evaluation",
            "split": "test",
            "weights": file_id(f"/relocated/{run_id}/best.pt", run_id),
            "code": {
                name: file_id(f"/relocated/{run_id}/{name}", name)
                for name in (
                    "eval_tta.py",
                    "detector_io.py",
                    "prepare_revision_data.py",
                    "shift_suite.py",
                )
            },
            "device": "cpu",
            "software": {"pycocotools": "fixture"},
            "dataset_root": f"/relocated/{run_id}/dataset",
            "stream": {
                "selection": "sorted filenames, NumPy default_rng permutation, then limit (0 = all)",
                "seed": 0,
                "limit": 0,
                "n_images": len(ordered),
                "images": [sample["image"]["path"] for sample in ordered],
                "sha256": stream_hash,
                "hash_scheme": "SHA256 of ordered split_inventory sample records (JSON sorted keys, compact, ASCII)",
            },
            "split_inventory": {"sha256": record_hash(samples), "samples": samples},
            "detector": {"image_size": 640, "nms_mode": "class_aware"},
            "evaluation": {
                "metric": "pycocotools COCOeval bbox",
                "max_detections": [1, 10, 100],
                "gt_file": "gt.json",
                "categories": categories,
            },
            "corruption_seed": "md5(UTF-8 image stem) as big-endian int % 2**31 + severity * 7919",
            "conditions": [],
        }
        if declare:
            manifest.update(arm=arm, training_seed=seed)
        gt = {
            "images": [
                {"id": i, "file_name": name, "width": 24, "height": 16}
                for i, name in enumerate(names, 1)
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [6.0, 4.0, 12.0, 8.0],
                    "area": 96.0,
                    "iscrowd": 0,
                }
            ],
            "categories": [
                {"id": i, "name": name} for i, name in enumerate(categories, 1)
            ],
        }
        cells = [
            ("clean", 0),
            *((s, v) for s in SHIFTS for v in ((1, 2, 3) if grid else (2,))),
        ]
        for shift, sev in reversed(cells) if reverse else cells:
            tag = "clean" if shift == "clean" else f"{shift}_s{sev}"
            condition = {
                "method": "source",
                "shift": shift,
                "severity": sev,
                "inputs": f"inputs_{tag}.json",
                "metrics": f"metrics_trial_source_{tag}.json",
                "detections": f"dets_trial_source_{tag}.json",
            }
            manifest["conditions"].append(condition)
            frames = (
                clean_frames
                if not sev
                else [
                    [name, shape, sha(f"{tag} {name}")]
                    for name, shape, _ in clean_frames
                ]
            )
            input_hash = record_hash(frames)
            write_json(
                run / condition["inputs"],
                {
                    "shift": shift,
                    "severity": sev,
                    "sha256": input_hash,
                    "stream_sha256": stream_hash,
                    "columns": ["filename", "gray_shape_hw", "gray_sha256"],
                    "frames": frames,
                },
            )
            ap50 = values.get(tag, 0.75 if sev else 0.5)
            write_json(
                run / condition["metrics"],
                {
                    "AP50": ap50,
                    "AP": ap50 / 2,
                    "AP50:95": ap50 / 2,
                    "AP75": ap50 / 2,
                    "APs": -1.0,
                    "APm": -1.0,
                    "APl": -1.0,
                    "AR100": ap50 / 2,
                    "runtime_s": 0.01,
                    "n_images": len(names),
                    "stream_sha256": stream_hash,
                    "input_stream_sha256": input_hash,
                },
            )
            write_json(
                run / condition["detections"], {"b": [[6, 4, 18, 12, 0.9, 0]], "a": []}
            )
        write_json(run / "manifest.json", manifest)
        write_json(run / "gt.json", gt)
        write_json(
            run / "complete.json", {"status": "complete", "n_conditions": len(cells)}
        )
        return run

    def args(self, *, arms="base", seeds="4", reference="base", extra=()):
        return [
            "--root",
            str(self.root),
            "--arms",
            arms,
            "--seeds",
            seeds,
            "--reference",
            reference,
            "--split",
            "test",
            "--out",
            str(self.out),
            *extra,
        ]

    def mutate(self, run, name, func):
        path = run / name
        original = read_json(path)
        changed = read_json(path)
        func(changed)
        write_json(path, changed)
        return lambda: write_json(path, original)

    def fails(self, message, args=None, *, existing=None):
        with (
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as context,
        ):
            summary.main(self.args() if args is None else args)
        self.assertEqual(context.exception.code, 2)
        self.assertIn(message, err.getvalue())
        if existing is None:
            self.assertFalse(self.out.exists())
        else:
            self.assertEqual(self.out.read_bytes(), existing)

    def test_primary_summary_sample_sd_and_pairing_by_training_seed(self):
        self.make_run(seed=11, values={"clean": 0.5, "noise_s2": 0.25})
        self.make_run(seed=4, values={"clean": 0.625, "defocus_s2": 0.5})
        self.make_run(
            "trial", 11, reverse=True, values={"clean": 0.625, "noise_s2": 0.5}
        )
        self.make_run(
            "trial", 4, values={"clean": 0.875, "noise_s2": 0.25, "blur_s2": 0.25}
        )
        summary.main(self.args(arms="trial,base", seeds="11,4"))
        report = read_json(self.out)
        self.assertEqual(
            [c["id"] for c in report["reported_conditions"]],
            ["clean", *(f"{s}_s2" for s in SHIFTS)],
        )
        self.assertEqual(report["reference"], "base")
        self.assertEqual(report["shared_provenance"]["ordered_stream"]["seed"], 0)
        trial = report["arms"]["trial"]
        first, second = trial["per_seed"]
        self.assertEqual([first["training_seed"], second["training_seed"]], [11, 4])
        self.assertEqual(
            second["metrics"]["AP50"]["severity2_worst"],
            {"value": 0.25, "conditions": ["blur_s2", "noise_s2"]},
        )
        self.assertEqual(
            first["metrics"]["AP50"]["severity2_mean"], (7 * 0.75 + 0.5) / 8
        )
        self.assertEqual(
            second["paired_delta_vs_reference"]["AP50"]["severity2_worst_value"], -0.25
        )
        self.assertEqual(
            second["paired_delta_vs_reference"]["AP50:95"]["conditions"]["clean"], 0.125
        )
        aggregate = trial["aggregate"]["AP50"]
        clean = aggregate["paired_delta_vs_reference"]["conditions"]["clean"]
        self.assertEqual(clean["n"], 2)
        self.assertEqual(clean["mean"], 0.1875)
        self.assertAlmostEqual(clean["sample_sd"], 0.125 / math.sqrt(2))
        self.assertEqual(aggregate["severity2_worst_per_seed"]["mean"], 0.375)
        self.assertEqual(
            aggregate["severity2_worst_single_corruption_by_mean"],
            {"value": 0.375, "conditions": ["noise_s2"]},
        )
        self.assertEqual(
            report["arms"]["base"]["aggregate"]["AP50"]["paired_delta_vs_reference"][
                "conditions"
            ]["clean"],
            {"n": 2, "mean": 0, "sample_sd": 0},
        )

    def test_map_for_actual_evaluator_manifest_and_exclusive_output(self):
        run = self.make_run(declare=False)
        self.fails("provide --weight-map")
        weight_map = {run.name: sha("another checkpoint")}
        write_json(self.mapping, weight_map)
        args = self.args(extra=("--weight-map", str(self.mapping)))
        self.fails("weights SHA256 does not match", args)
        weight_map[run.name] = sha(run.name)
        write_json(self.mapping, weight_map)
        subprocess.run([sys.executable, "-B", summary.__file__, *args], check=True)
        result = read_json(self.out)["arms"]["base"]
        self.assertEqual(result["per_seed"][0]["arm_seed_declared_by"], "weight_map")
        self.assertEqual(result["per_seed"][0]["weights"]["sha256"], sha(run.name))
        self.assertIsNone(result["aggregate"]["AP50"]["severity2_mean"]["sample_sd"])
        self.fails("File exists", args, existing=self.out.read_bytes())

    def test_checkpoint_reused_across_seeds_even_with_different_paths_and_arms(self):
        self.make_run(seed=4)
        self.make_run(seed=11)
        self.make_run("trial", 4)
        last = self.make_run("trial", 11)
        self.mutate(
            last,
            "manifest.json",
            lambda doc: doc["weights"].update(sha256=sha("base-s4")),
        )
        self.fails(
            "reused across training seeds", self.args(arms="base,trial", seeds="4,11")
        )

    def test_manifest_declarations_cannot_be_overridden_by_map(self):
        run = self.make_run()
        write_json(self.mapping, {run.name: sha(run.name)})
        args = self.args(extra=("--weight-map", str(self.mapping)))
        for label, value, message in (
            ("training_seed", 0, "training_seed does not match"),
            ("seed", 0, "manifest seed does not match"),
            ("arm", "other", "manifest arm does not match"),
            ("run_id", "copied-s4", "run_id does not match"),
            ("split", "val", "expected split test"),
        ):
            with self.subTest(label=label):
                reset = self.mutate(
                    run, "manifest.json", lambda doc: doc.update({label: value})
                )
                self.fails(message, args)
                reset()

    def test_full_grid_is_optional_and_does_not_affect_primary_scores(self):
        self.make_run(grid=True, values={"noise_s1": 0.0, "noise_s3": 0.0})
        summary.main(self.args())
        primary = read_json(self.out)
        self.out.unlink()
        summary.main(self.args(extra=("--full-grid",)))
        report = read_json(self.out)
        self.assertEqual(len(report["reported_conditions"]), 25)
        self.assertTrue(report["full_grid_included"])
        scores = report["arms"]["base"]["aggregate"]["AP50"]
        self.assertEqual(scores["conditions"]["noise_s3"]["mean"], 0)
        self.assertEqual(
            scores["severity2_mean"],
            primary["arms"]["base"]["aggregate"]["AP50"]["severity2_mean"],
        )
        self.assertEqual(scores["severity2_worst_per_seed"]["mean"], 0.75)

    def test_requires_all_conditions_and_completion(self):
        run = self.make_run()
        self.fails("missing conditions", self.args(extra=("--full-grid",)))
        for output in (
            "complete.json",
            "metrics_trial_source_noise_s2.json",
            "inputs_noise_s2.json",
            "gt.json",
            "dets_trial_source_noise_s2.json",
        ):
            with self.subTest(output=output):
                path = run / output
                hidden = path.with_suffix(".hidden")
                path.rename(hidden)
                self.fails(output)
                hidden.rename(path)
        reset = self.mutate(
            run, "complete.json", lambda doc: doc.update(n_conditions=8)
        )
        self.fails("completion marker or condition count")
        reset()
        self.mutate(run, "manifest.json", lambda doc: doc["conditions"].pop())
        self.fails("missing conditions: defocus_s2")

    def test_rejects_partial_extra_grid_and_mismatched_grids(self):
        self.make_run()
        run = self.make_run("trial", grid=True)
        args = self.args(arms="base,trial")
        self.fails("condition_input_sha256 mismatch", args)
        self.mutate(run, "manifest.json", lambda doc: doc["conditions"].pop())
        self.fails("additional severities must form the full grid", args)

    def test_rejects_non_source_limited_unsafe_or_malformed_runs(self):
        run = self.make_run()
        self.fails(
            "base-s11: expected an independent run directory", self.args(seeds="4,11")
        )
        cases = [
            (
                "manifest.json",
                lambda doc: doc.update(protocol="neu_tta_diagnostic"),
                "expected source-only",
            ),
            (
                "manifest.json",
                lambda doc: doc["conditions"][0].update(method="bse"),
                "non-source condition",
            ),
            ("manifest.json", lambda doc: doc["stream"].update(limit=2), "full split"),
            (
                "manifest.json",
                lambda doc: doc["conditions"][0].update(metrics="../private.json"),
                "invalid or reused metrics",
            ),
            (
                "manifest.json",
                lambda doc: doc["conditions"].append(doc["conditions"][0]),
                "duplicate condition",
            ),
            (
                "dets_trial_source_clean.json",
                lambda doc: doc.pop("b"),
                "incomplete detections",
            ),
            (
                "metrics_trial_source_clean.json",
                lambda doc: doc.update(AP50=-1),
                "undefined or invalid AP50",
            ),
            (
                "metrics_trial_source_clean.json",
                lambda doc: doc.update(AP50=float("nan")),
                "non-finite",
            ),
            (
                "metrics_trial_source_clean.json",
                lambda doc: doc.update(AP=0.1),
                "AP alias mismatch",
            ),
            (
                "gt.json",
                lambda doc: doc["images"][0].update(width=25),
                "GT images do not match",
            ),
        ]
        for name, mutate, message in cases:
            with self.subTest(message=message):
                reset = self.mutate(run, name, mutate)
                self.fails(message)
                reset()

    def test_hash_validation_and_global_pairing(self):
        self.make_run()
        run = self.make_run("trial")
        args = self.args(arms="base,trial")
        cases = [
            (
                "manifest.json",
                lambda doc: doc["split_inventory"]["samples"][0]["label"].update(
                    size_bytes=2
                ),
                "split inventory SHA256 mismatch",
            ),
            (
                "manifest.json",
                lambda doc: doc["stream"]["images"].reverse(),
                "stream SHA256 mismatch",
            ),
            (
                "manifest.json",
                lambda doc: doc["stream"].update(seed=9),
                "ordered_stream mismatch",
            ),
            (
                "manifest.json",
                lambda doc: doc["code"]["eval_tta.py"].update(
                    sha256=sha("another version")
                ),
                "evaluator_code mismatch",
            ),
            (
                "metrics_trial_source_noise_s2.json",
                lambda doc: doc.update(input_stream_sha256=sha("wrong")),
                "metrics image count or stream/input SHA256 mismatch",
            ),
            (
                "inputs_noise_s2.json",
                lambda doc: doc["frames"][0].__setitem__(2, sha("changed")),
                "input SHA256 mismatch",
            ),
            (
                "gt.json",
                lambda doc: doc["annotations"][0]["bbox"].__setitem__(0, 6.5),
                "gt_sha256 mismatch",
            ),
        ]
        for name, mutate, message in cases:
            with self.subTest(message=message):
                reset = self.mutate(run, name, mutate)
                self.fails(message, args)
                reset()

        inputs = read_json(run / "inputs_noise_s2.json")
        inputs["frames"][0][2] = sha("new pixels")
        inputs["sha256"] = record_hash(inputs["frames"])
        write_json(run / "inputs_noise_s2.json", inputs)
        self.mutate(
            run,
            "metrics_trial_source_noise_s2.json",
            lambda doc: doc.update(input_stream_sha256=inputs["sha256"]),
        )
        self.fails("condition_input_sha256 mismatch", args)


if __name__ == "__main__":
    unittest.main()
