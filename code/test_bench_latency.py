"""Local latency protocol tests; no real checkpoint loading or detector passes."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import torch

with patch.dict(os.environ, {"YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"}):
    import bench_latency as bench


class LatencyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.images = root / "data" / "test" / "images"
        self.images.mkdir(parents=True)
        for name in ("a", "b", "c"):
            (self.images / f"{name}.jpg").write_bytes(name.encode())
        self.baseline = root / "baseline.pt"
        self.fmix = root / "fmix.pt"
        self.baseline.write_bytes(b"baseline checkpoint fixture")
        self.fmix.write_bytes(b"FMix checkpoint fixture")
        self.out = root / "outputs" / "latency.json"
        self.args = [
            "--baseline-weights",
            str(self.baseline),
            "--fmix-weights",
            str(self.fmix),
            "--data-root",
            str(root / "data"),
            "--out",
            str(self.out),
        ]

    def test_paired_runs_record_same_samples_and_distinct_checkpoints(self):
        # Use the real sampler and JSON output, but substitute synthetic latencies.
        device = torch.device("cuda:1")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(
                torch.cuda, "get_device_name", return_value="fixture GPU"
            ) as name,
            patch.object(
                bench,
                "measure_arm",
                return_value=[
                    {"image_index": 0, "ms": 2.0},
                    {"image_index": 1, "ms": 6.0},
                ],
            ) as measure,
            redirect_stdout(io.StringIO()),
        ):
            bench.main(
                self.args
                + ["--device", "cuda:1", "--n", "2", "--warmup", "3", "--repeats", "2"]
            )

        name.assert_called_once_with(device)
        frame_ids = ("c.jpg", "a.jpg")
        frames = [self.images / p for p in frame_ids]
        warm = [frames[0], frames[1], frames[0]]
        order = ["source", "fmix", "sd_bn", "sd_tent"]
        arms = {
            "source": (self.baseline, "source"),
            "fmix": (self.fmix, "source"),
            "sd_bn": (self.baseline, "sd_bn"),
            "sd_tent": (self.baseline, "sd_tent"),
        }
        run_order = [order, order[1:] + order[:1]]
        self.assertEqual(
            measure.call_args_list,
            [
                call(str(arms[arm][0].resolve()), arms[arm][1], frames, warm, device)
                for run in run_order
                for arm in run
            ],
        )
        result = json.loads(self.out.read_text())
        self.assertEqual(result["device"], "cuda:1")
        self.assertEqual(result["cuda_device_name"], "fixture GPU")
        self.assertEqual(result["execution_order"], run_order)
        self.assertEqual(result["stream"]["warmup_image_indices"], [0, 1, 0])
        for key, p in (("baseline", self.baseline), ("fmix", self.fmix)):
            self.assertEqual(result["weights"][key], self.identity(p))
        self.assertEqual(
            result["stream"]["images"],
            [
                {"relative_path": f"test/images/{p.name}", **self.identity(p)}
                for p in frames
            ],
        )
        for key, arm in result["arms"].items():
            self.assertEqual(arm["weights"], "fmix" if key == "fmix" else "baseline")
            self.assertEqual(arm["method"], arms[key][1])
            self.assertEqual(arm["summary"], {"n": 4, "median_ms": 4.0, "p95_ms": 6.0})
            self.assertEqual(
                arm["trials"],
                [
                    {
                        "repeat": i,
                        "samples": [
                            {"image_index": 0, "ms": 2.0},
                            {"image_index": 1, "ms": 6.0},
                        ],
                    }
                    for i in (1, 2)
                ],
            )

    def test_timing_boundary_and_bn_reset_use_warmup_without_timing_it(self):
        device = torch.device("cuda:1")
        net = torch.nn.BatchNorm2d(1)
        frames = [self.images / "a.jpg", self.images / "b.jpg"]
        tensor = object()
        events, bn_at_predict = [], []

        def preprocess(path, dev):
            self.assertEqual(dev, device)
            events.append(path.name)
            return (tensor,)

        def adapt(model, x):
            self.assertIs(model, net)
            self.assertIs(x, tensor)
            self.assertFalse(net.weight.requires_grad)
            events.append("adapt")
            with torch.no_grad():
                net.running_mean.add_(1)
                net.weight.add_(1)
            net.weight.grad = torch.ones_like(net.weight)

        def predict(model, x):
            self.assertIs(model, net)
            self.assertIs(x, tensor)
            events.append("predict")
            bn_at_predict.append(
                (float(net.running_mean.item()), float(net.weight.item()))
            )

        ticks = iter([1_000_000, 3_000_000, 3_000_000, 8_000_000])

        def clock():
            if events.count("clock") == 0:
                self.assertIsNone(net.weight.grad)
            events.append("clock")
            return next(ticks)

        with (
            patch.object(net, "to", return_value=net) as to_device,
            patch.object(bench, "load_model", return_value=(None, net)),
            patch.dict(
                bench.METHODS, {"sd_tent": lambda: SimpleNamespace(adapt_image=adapt)}
            ),
            patch.object(bench, "preprocess", side_effect=preprocess),
            patch.object(bench, "predict", side_effect=predict),
            patch.object(
                torch.cuda, "synchronize", side_effect=lambda dev: events.append(dev)
            ),
            patch.object(bench.time, "perf_counter_ns", side_effect=clock),
        ):
            samples = bench.measure_arm("fixture.pt", "sd_tent", frames, frames, device)

        to_device.assert_called_once_with(device)
        self.assertEqual(
            samples, [{"image_index": 0, "ms": 2.0}, {"image_index": 1, "ms": 5.0}]
        )
        self.assertEqual(bn_at_predict, [(1.0, 2.0), (2.0, 3.0)] * 2)
        self.assertEqual(
            events,
            [
                "a.jpg",
                "adapt",
                "predict",
                "b.jpg",
                "adapt",
                "predict",
                device,
                device,
                "clock",
                "a.jpg",
                "adapt",
                "predict",
                device,
                "clock",
                device,
                "clock",
                "b.jpg",
                "adapt",
                "predict",
                device,
                "clock",
            ],
        )

    def test_device_validation_and_synchronization_dispatch(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(torch.mps, "synchronize") as mps_sync,
            patch.object(torch.cuda, "synchronize") as cuda_sync,
        ):
            self.assertEqual(bench.resolve_device("auto"), torch.device("mps"))
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                bench.resolve_device("cuda:1")
            bench.synchronize(bench.resolve_device("mps"))
            bench.synchronize(bench.resolve_device("cpu"))
            mps_sync.assert_called_once_with()
            cuda_sync.assert_not_called()
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=2),
        ):
            self.assertEqual(bench.resolve_device("auto"), torch.device("cuda:0"))
            with self.assertRaisesRegex(ValueError, "index 2"):
                bench.resolve_device("cuda:2")

    def test_no_overwrite_at_cli_or_write_time(self):
        bench.write_new_json(self.out, {"original": True})
        before = self.out.read_bytes()
        self.reject(self.args, "output already exists")
        with self.assertRaises(FileExistsError):
            bench.write_new_json(self.out, {"replacement": True})
        self.assertEqual(self.out.read_bytes(), before)

    def test_invalid_local_inputs_fail_before_loading(self):
        self.reject(self.args + ["--n", "0"], "must be positive")
        self.reject(self.args + ["--warmup", "0"], "must be positive")
        self.reject(self.args + ["--repeats", "0"], "must be positive")
        self.reject(
            self.args + ["--device", "cpu", "--baseline-weights", str(self.out)],
            "No such file",
        )
        self.fmix.write_bytes(self.baseline.read_bytes())
        self.reject(self.args + ["--device", "cpu"], "checkpoints must differ")
        self.fmix.write_bytes(b"different")
        for p in self.images.iterdir():
            p.unlink()
        self.reject(self.args + ["--device", "cpu"], "No JPG images")
        self.assertFalse(self.out.exists())

    def test_quantile_convention_and_single_sample(self):
        summary = bench.summarize([10, 2, 6, 4])
        self.assertEqual(summary["median_ms"], 5.0)
        self.assertAlmostEqual(summary["p95_ms"], 9.4)
        self.assertEqual(bench.summarize([3])["p95_ms"], 3)

    def reject(self, args, message):
        with (
            patch.object(bench, "load_model") as load,
            redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as failure,
        ):
            bench.main(args)
        self.assertEqual(failure.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        load.assert_not_called()

    @staticmethod
    def identity(p):
        data = p.read_bytes()
        return {
            "path": str(p.resolve()),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }


if __name__ == "__main__":
    unittest.main()
