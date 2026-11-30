"""Training-only unit tests. No model training, eval loop, or real images."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from fmix import (
    MODES,
    AugConfig,
    BatchAugment,
    BatchSchedule,
    calibrate_source_train_budget,
)
from fmix_budget import RMSBudget, solve_rms_scale
from fmix_ops import frequency_grid, pasta_multiplier, post_cast_rms, spectral_delta
from fmix_run_audit import RunAudit, check_source_splits, reserve_run
from fmix_visibility import BoxContrast, constrain_delta
from train import (
    make_trainer,
    offline_training_integrations,
    parse_args,
    training_overrides,
)


EMPTY_BOXES = {"bboxes": torch.empty(0, 4), "batch_idx": torch.empty(0)}
TEST_BUDGET = RMSBudget.from_marginal((0.002,), (0.003,), "synthetic-source-train")


def mode_config(mode, **kwargs):
    return AugConfig(
        mode=mode, rms_budget=TEST_BUDGET if mode == "soft-matched" else None, **kwargs
    )


def sample(device="cpu", dtype=torch.float32):
    return torch.rand((5, 3, 15, 18), generator=torch.Generator().manual_seed(23)).to(
        device, dtype
    )


class AugmentTest(unittest.TestCase):
    def test_draw_plan_has_no_fixed_point_and_matches_modes(self):
        states = [BatchSchedule(mode_config(m, seed=913)) for m in MODES]
        global_state = torch.random.get_rng_state()
        for n in (1, 2, 3, 17, 16, 7, 1, 6):
            plans = [s.draw(n) for s in states]
            self.assertTrue(all(torch.equal(plans[0].donor, p.donor) for p in plans))
            for p in plans[1:]:
                self.assertEqual(p.noise_seed, plans[0].noise_seed)
                for field in ("selected", "high", "radius", "uniform", "vertical"):
                    self.assertTrue(
                        torch.equal(getattr(p, field), getattr(plans[0], field))
                    )
            d = plans[0].donor
            if n > 1:
                self.assertTrue(torch.equal(d.sort().values, torch.arange(n)))
                self.assertFalse(torch.any(d == torch.arange(n)))
            else:
                self.assertEqual(d.item(), -1)
        self.assertTrue(torch.equal(global_state, torch.random.get_rng_state()))

    def test_exact_one_selected_still_mixes_from_other_sample(self):
        cfg = next(
            c
            for seed in range(100)
            if len(
                BatchSchedule(c := AugConfig(mode="both", seed=seed)).draw(2).selected
            )
            == 1
        )
        x = sample()[:2]
        plan = BatchSchedule(cfg).draw(2)
        donor = 1 - int(plan.selected.item())
        for mode in ("both", "fact-as-partial", "found-pfa"):
            with self.subTest(mode=mode):
                aug = BatchAugment(replace(cfg, mode=mode))
                y, counts, bands = aug.apply(x, {})
                self.assertEqual(counts["attempted_images"], 1)
                self.assertEqual(counts["changed_images"], 1)
                self.assertEqual(sum(b["attempted_images"] for b in bands.values()), 1)
                self.assertTrue(torch.equal(x[donor], y[donor]))
                if mode != "both":
                    self.assertEqual(tuple(bands), (mode,))
                    self.assertEqual(aug.last_attempts[0].band, mode)

    def test_found_pfa_uses_unscaled_fact_am_draw(self):
        x = sample()
        cfg = AugConfig(mode="fact-global", seed=42, probability=1)
        am, am_subunit, pfa = (
            BatchAugment(c)
            for c in (
                cfg,
                replace(cfg, fact_max_weight=0.25),
                replace(cfg, mode="found-pfa", fact_max_weight=0.25),
            )
        )
        for images in (x, x.flip(-2)):
            expected, counts, groups = am.apply(images, None)
            actual, pfa_counts, pfa_groups = pfa.apply(images, None)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(pfa_counts, counts)
            self.assertEqual(pfa_groups, {"found-pfa": groups["fact-global"]})
            self.assertFalse(torch.equal(actual, am_subunit.apply(images, None)[0]))

    def _all_modes(self, device):
        x = sample(device)
        before = x.clone()
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
        for m in MODES:
            cfg = mode_config(m, probability=1)
            with self.subTest(mode=m, device=device):
                aug = BatchAugment(cfg)
                y, counts, bands = aug.apply(x, EMPTY_BOXES)
                y2, c2, b2 = BatchAugment(cfg).apply(x, EMPTY_BOXES)
                self.assertEqual((counts, bands), (c2, b2))
                torch.testing.assert_close(y, y2, rtol=0, atol=0)
                self.assertEqual(y.device, x.device)
                self.assertEqual(y.dtype, x.dtype)
                self.assertEqual(counts["selected_images"], len(x))
                self.assertTrue(bool((y >= 0).all() & (y <= 1).all()))
                manual = (y.cpu().double() - x.cpu().double()).square().flatten(1)
                torch.testing.assert_close(
                    torch.tensor(aug.last_rms, dtype=torch.float64),
                    manual.mean(1).sqrt(),
                    rtol=2e-6,
                    atol=0,
                )
                if m == "none":
                    self.assertIs(y, x)
                    self.assertEqual(counts["disabled_draws"], len(x))
                else:
                    self.assertEqual(counts["attempted_images"], len(x))
                    self.assertEqual(
                        counts["changed_images"], int((y != x).flatten(1).any(1).sum())
                    )
                    self.assertEqual(
                        counts["applied_values"],
                        counts["transformed_images"] * x[0].numel(),
                    )
                    self.assertEqual(counts["applied_rms_n"], len(x))
                    self.assertEqual(
                        counts["applied_rms_zeros"], aug.last_rms.count(0.0)
                    )
                    single = x[:1]
                    out, clip, _ = aug.apply(single, EMPTY_BOXES)
                    self.assertIs(out, single)
                    self.assertEqual(clip["singleton_budget_skips"], 1)
                    if m in {"fact-as-partial", "found-pfa"}:
                        self.assertEqual(clip["no_donor_skips"], 1)
                    self.assertEqual(aug.last_rms, (0.0,))
                    self.assertFalse(aug.last_attempts)
        self.assertTrue(torch.equal(before, x))
        self.assertTrue(torch.equal(cpu_rng, torch.random.get_rng_state()))
        if cuda_rng is not None:
            self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))

    def test_all_modes_cpu(self):
        self._all_modes("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_all_modes_mps(self):
        self._all_modes("mps")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_all_modes_cuda(self):
        self._all_modes("cuda")

    def test_spectral_controls_against_full_fft_reference(self):
        ids, donor = torch.tensor([0, 1]), torch.tensor([1, 0])
        radius, high = torch.tensor([0.15, 0.15]), torch.tensor([False, True])
        for h, w in ((17, 18), (18, 17)):
            x = torch.rand(2, 3, h, w, generator=torch.Generator().manual_seed(42))
            f = torch.fft.fft2(x.double())
            amp, phase = f.abs(), torch.angle(f)
            fy = (torch.fft.fftfreq(h, d=1 / h) / min(h, w)).abs()[:, None]
            fx = (torch.fft.fftfreq(w, d=1 / w) / min(h, w)).abs()[None, :]
            rr = (fy.square() + fx.square()).sqrt()
            for mode in ("both", "fact-local", "fact-global", "found-pfa", "apr-p"):
                cfg = AugConfig(mode=mode)
                if mode == "both":
                    masks = torch.stack(
                        [
                            rr <= radius[0],
                            (rr >= cfg.high_inner) & (rr <= cfg.high_outer),
                        ]
                    )
                elif mode == "fact-local":
                    masks = torch.maximum(fy, fx)[None] <= radius[:, None, None]
                else:
                    masks = torch.ones(2, h, w)
                weight = (
                    torch.tensor([0.35, 0.7])
                    if mode in {"fact-local", "fact-global", "found-pfa"}
                    else torch.ones(2)
                )
                target_amp = amp + weight[:, None, None, None] * masks[:, None] * (
                    amp[donor] - amp
                )
                expected = torch.fft.ifft2(torch.polar(target_amp, phase)).real
                actual = x + spectral_delta(
                    x, ids, donor, high, radius, weight, cfg, 41
                )
                # Full-spectrum phase is sensitive to fp32 FFT roundoff in
                # near-zero bins. Bound absolute error in [0,1] image units.
                torch.testing.assert_close(actual.double(), expected, atol=5e-6, rtol=0)

    def test_fact_as_partial_against_shifted_full_fft_reference(self):
        cfg = AugConfig(mode="fact-as-partial", fact_max_weight=0.25)
        ids, donor = torch.tensor([0, 1]), torch.tensor([1, 0])
        for h, w, b, active in (
            (17, 18, 1, cfg),
            (18, 17, 1, cfg),
            (9, 11, 0, cfg),
            (20, 24, 2, replace(cfg, fact_as_radius=0.10)),
        ):
            with self.subTest(h=h, w=w, half_width=b):
                x = torch.rand(2, 3, h, w, generator=torch.Generator().manual_seed(42))
                f = torch.fft.fft2(x.double())
                amp = torch.fft.fftshift(f.abs(), dim=(-2, -1))
                expected_amp = amp.clone()
                sy = slice(h // 2 - b, h // 2 + b + 1)
                sx = slice(w // 2 - b, w // 2 + b + 1)
                expected_amp[..., sy, sx] = amp[donor, :, sy, sx]
                expected = torch.fft.ifft2(
                    torch.polar(
                        torch.fft.ifftshift(expected_amp, dim=(-2, -1)), f.angle()
                    )
                ).real
                actual = x + spectral_delta(
                    x,
                    ids,
                    donor,
                    torch.tensor([False, True]),
                    torch.tensor([0.32, 0.37]),
                    torch.tensor([0.0, 0.27]),
                    active,
                    41,
                )
                torch.testing.assert_close(actual.double(), expected, atol=5e-6, rtol=0)

    def test_pasta_preserves_conjugates_and_dc_at_zero_offset(self):
        for w in (18, 19):
            x = sample()[..., :1, :1].expand(5, 3, 15, w)
            shape = (*x.shape[:-1], w // 2 + 1)
            g = pasta_multiplier(
                shape, (15, w), x.device, 63, 1, 2, 0, frequency_grid(x)[2]
            )
            self.assertTrue(torch.equal(g[..., 0, 0], torch.ones_like(g[..., 0, 0])))
            self.assertTrue(torch.equal(g[..., 1:, 0], g[..., 1:, 0].flip(-1)))
            if w % 2 == 0:
                self.assertTrue(torch.equal(g[..., 1:, -1], g[..., 1:, -1].flip(-1)))

    def _visibility_backoff_and_unchanged_ablation_when_admitted(self, device):
        x = torch.full((3, 1, 16, 16), 0.25, device=device)
        x[0, :, 4:8, 4:8] = 0.75
        ids = torch.arange(3)
        boxes = BoxContrast.from_batch(
            x,
            ids,
            torch.tensor(
                [[0.375, 0.375, 0.25, 0.25], [0.5, 0.5, 1.0, 1.0]], device=device
            ),
            torch.tensor([0, 1], device=device),
        )
        delta = torch.zeros_like(x)
        delta[0, :, 4:8, 4:8] = -0.30
        self.assertEqual(
            constrain_delta(x, delta, boxes, 0.65).tolist(), [0.5, 0.0, 1.0]
        )
        self.assertEqual(
            constrain_delta(x, delta, boxes, 0.9).tolist(), [0.0, 0.0, 1.0]
        )
        cfg = AugConfig(mode="soft-visible", probability=1)
        free = BatchAugment(replace(cfg, mode="soft-free"))
        guarded, gv, _ = BatchAugment(cfg).apply(x, EMPTY_BOXES)
        unguarded, gu, _ = free.apply(x, EMPTY_BOXES)
        torch.testing.assert_close(guarded, unguarded, rtol=0, atol=0)
        self.assertEqual(gv["visibility_background"], len(x))
        self.assertEqual(gv["proposed_values"], gu["proposed_values"])

    def test_visibility_backoff_and_unchanged_ablation_when_admitted(self):
        self._visibility_backoff_and_unchanged_ablation_when_admitted("cpu")

    def test_clipping_integer_accounting_and_noop(self):
        x = torch.tensor(
            [[[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]]]
        ).repeat(2, 3, 1, 1)
        aug = BatchAugment(AugConfig(mode="spatial", probability=1))
        p = aug.schedule.draw(len(x))
        y, c, groups = BatchAugment(aug.cfg).apply(x, {})
        horizontal = int((~p.vertical).sum())
        self.assertTrue(torch.equal(x, y))
        self.assertEqual(c["transformed_images"], 2)
        self.assertEqual(c["changed_images"], 0)
        self.assertEqual(c["applied_rms_n"], 2)
        self.assertEqual(c["applied_rms_zeros"], 2)
        self.assertEqual(c["applied_rms_sum"], 0.0)
        self.assertEqual(c["applied_below_values"], horizontal * 18)
        self.assertEqual(c["applied_above_values"], horizontal * 9)
        self.assertEqual(c["applied_clipped_pixels"], horizontal * 9)
        with tempfile.TemporaryDirectory() as d:
            run = reserve_run(d, "run")
            audit = RunAudit(run, {})
            audit.record(c, groups)
            audit.finish_epoch(1)
            audit.save("completed")
            data = json.loads((run / "augmentation_summary.json").read_text())
            self.assertEqual(data["rates"]["applied_clipped_values"], horizontal / 2)
            self.assertEqual(data["rates"]["applied_clipped_pixels"], horizontal / 2)
            self.assertEqual(data["groups"]["spatial"]["counts"]["attempted_images"], 2)
            self.assertNotIn("selected_images", data["groups"]["spatial"]["counts"])
            row = json.loads((run / "augmentation_epochs.jsonl").read_text())
            self.assertEqual(row["cumulative"]["counts"], data["counts"])
            with self.assertRaises(FileExistsError):
                reserve_run(d, "run")

    def _soft_pair_same_proposal_rejects_without_background_ring(self, device):
        x = sample(device, dtype=torch.float16)[:2]
        batch = {
            "bboxes": torch.tensor([[0.5, 0.5, 1.0, 1.0]], device=device),
            "batch_idx": torch.tensor([0], device=device),
        }
        original_boxes = batch["bboxes"].clone()
        cfg = AugConfig(mode="soft-visible", probability=1, seed=42)
        visible, v, vg = BatchAugment(cfg).apply(x, batch)
        free, f, fg = BatchAugment(replace(cfg, mode="soft-free")).apply(x, batch)
        self.assertTrue(torch.equal(original_boxes, batch["bboxes"]))
        self.assertTrue(torch.equal(visible[0], x[0]))
        self.assertTrue(torch.equal(visible[1], free[1]))
        self.assertFalse(torch.equal(free[0], x[0]))
        self.assertEqual(v["transformed_images"], f["transformed_images"] - 1)
        self.assertEqual(v["applied_values"], f["applied_values"] - x[0].numel())
        self.assertEqual(v["visibility_rejects"], v["visibility_unscorable"])
        self.assertEqual(v["applied_rms_zeros"], 1)
        self.assertEqual(f["applied_rms_zeros"], 0)
        for band in vg:
            self.assertEqual(
                {k: w for k, w in vg[band].items() if k.startswith("proposed_")},
                {k: w for k, w in fg[band].items() if k.startswith("proposed_")},
            )

    def test_soft_pair_same_proposal_rejects_without_background_ring(self):
        self._soft_pair_same_proposal_rejects_without_background_ring("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_box_path_backoff_and_fp16_reject(self):
        self._visibility_backoff_and_unchanged_ablation_when_admitted("cuda")
        self._soft_pair_same_proposal_rejects_without_background_ring("cuda")

    def test_actual_rms_after_clipping_cast_and_unselected_zero(self):
        x = torch.tensor([0, 0.5, 1.0], dtype=torch.float16).reshape(1, 1, 1, 3)
        raw = x.float() + torch.tensor([[[[-1.0, 0.0001, 1.0]]]])
        self.assertGreater(post_cast_rms(x, raw.clamp(0, 1)).item(), 0)
        self.assertEqual(post_cast_rms(x, raw.clamp(0, 1).to(x.dtype)).item(), 0)

        cfg = AugConfig(mode="soft-free", probability=0.5, seed=0)
        aug = BatchAugment(cfg)
        x = sample()
        aug.apply(x, None)
        self.assertTrue(0 < len(aug.last_attempts) < len(x))
        selected = {r.index for r in aug.last_attempts}
        self.assertTrue(
            all(v == 0 for i, v in enumerate(aug.last_rms) if i not in selected)
        )

    def test_source_train_budget_freezes_sorted_reference_doses_with_zeros(self):
        cfg = AugConfig(mode="soft-visible", probability=1, seed=42)
        x = sample(dtype=torch.float16)
        labels = {
            "bboxes": torch.tensor([[0.5, 0.5, 1.0, 1.0]]),
            "batch_idx": torch.tensor([0]),
        }
        batches = [(x, labels), (x[0:1].expand_as(x), EMPTY_BOXES)]
        cal = calibrate_source_train_budget(
            cfg, iter(batches), source_id="source-train-v1"
        )
        expected = {"low": [], "high": []}
        visible = BatchAugment(cfg)
        for images, batch in batches:
            returned, _, _ = visible.apply(images, batch)
            exact = (
                (returned.double() - images.double()).square().flatten(1).mean(1).sqrt()
            )
            for r in visible.last_attempts:
                expected[r.band].append(exact[r.index].item())
        for band in expected:
            values = cal.marginal[band]
            self.assertIn(0.0, values)
            self.assertEqual(values, tuple(sorted(values)))
            merged = sorted(
                v for bucket in cal.__getattribute__(band).buckets for v in bucket
            )
            # Budget doses pass through float32 direction RMS; compare in fp32.
            torch.testing.assert_close(
                torch.tensor(merged, dtype=torch.float64),
                torch.tensor(sorted(expected[band]), dtype=torch.float64),
                atol=1e-6,
                rtol=0,
            )
            torch.testing.assert_close(
                torch.tensor(values), torch.tensor(sorted(expected[band]))
            )
        with self.assertRaisesRegex(ValueError, "nonempty low"):
            calibrate_source_train_budget(cfg, [], source_id="source-train-v1")
        with self.assertRaisesRegex(ValueError, "requires a frozen RMSBudget"):
            AugConfig(mode="soft-matched")

    def test_matched_targets_are_reproducible_independent_and_box_free(self):
        cfg = AugConfig(
            mode="soft-matched",
            probability=1,
            seed=42,
            budget_seed=1234,
            rms_budget=RMSBudget.from_marginal(
                (0, 0.002, 0.004), (0, 0.006, 0.008), "source-train-v1"
            ),
        )
        matched, repeat, other = (
            BatchAugment(cfg),
            BatchAugment(cfg),
            BatchAugment(replace(cfg, budget_seed=4321)),
        )
        free = BatchAugment(replace(cfg, mode="soft-free"))
        target_runs = [[], []]
        for x in (sample(), sample().flip(-2), sample().flip(-1)):
            y, counts, groups = matched.apply(
                x, None
            )  # No labels are required or read.
            repeat.apply(x * 0.5, {"bboxes": "not a box", "batch_idx": None})
            _, other_counts, _ = other.apply(x, None)
            _, _, free_groups = free.apply(x, None)
            for i, aug in enumerate((matched, other)):
                target_runs[i].extend(r.target for r in aug.last_attempts)
            self.assertEqual(
                [(r.band, r.target) for r in matched.last_attempts],
                [(r.band, r.target) for r in repeat.last_attempts],
            )
            self.assertEqual(counts["selected_images"], other_counts["selected_images"])
            self.assertEqual(counts["budget_target_n"], len(x))
            self.assertEqual(counts["budget_outside_tolerance"], 0)
            self.assertEqual(counts["visibility_rejects"], 0)
            self.assertEqual(counts["applied_rms_zeros"], counts["budget_target_zeros"])
            for r in matched.last_attempts:
                self.assertLessEqual(abs(r.rms - r.target), cfg.budget_tolerance)
                if r.target == 0:
                    self.assertTrue(torch.equal(y[r.index], x[r.index]))
            for band in groups:
                self.assertEqual(
                    {
                        k: v
                        for k, v in groups[band].items()
                        if k.startswith("proposed_")
                    },
                    {
                        k: v
                        for k, v in free_groups[band].items()
                        if k.startswith("proposed_")
                    },
                )
        self.assertNotEqual(*target_runs)
        self.assertIn(0.0, target_runs[0])

    def test_bounded_rms_solver_quantization_and_cap(self):
        x = torch.tensor(
            [[0.9, 0.1], [0.5, 0.5], [0, 1], [0.5, 0.5], [0.5, 0.5]]
        ).reshape(5, 1, 1, 2)
        delta = torch.tensor(
            [[0.8, -0.8], [0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, -0.5]]
        ).reshape_as(x)
        target = torch.tensor([0.05, 0.125, 0.2, 0, 0.9])
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                source = x.to(dtype).float()
                scale, cap = solve_rms_scale(
                    source, delta, target, dtype, max_scale=0.5, steps=18
                )
                returned = (
                    (source + scale[:, None, None, None] * delta).clamp(0, 1).to(dtype)
                )
                actual = post_cast_rms(source, returned)
                torch.testing.assert_close(actual[:2], target[:2], atol=0.002, rtol=0)
                torch.testing.assert_close(actual[2:], torch.tensor([0.0, 0.0, 0.25]))
                self.assertEqual(scale[2:].tolist(), [0.0, 0.0, 0.5])
                self.assertEqual(
                    (target > cap).tolist(), [False, False, True, False, True]
                )
        impossible = RMSBudget.from_marginal((1.0,), (1.0,), "source-train-v1")
        aug = BatchAugment(
            AugConfig(mode="soft-matched", probability=1, rms_budget=impossible)
        )
        x = sample()[0:1].expand_as(sample())
        y, c, _ = aug.apply(x, None)
        self.assertTrue(torch.equal(y, x))
        self.assertEqual(c["budget_above_cap"], len(x))
        self.assertEqual(c["budget_outside_tolerance"], len(x))
        self.assertEqual(c["budget_abs_error_sum"], float(len(x)))
        self.assertEqual(c["applied_rms_zeros"], len(x))
        self.assertEqual(c["visibility_rejects"], 0)


class TrainerTest(unittest.TestCase):
    def test_cli_recipe_equality_and_legacy_mapping(self):
        legacy, old = parse_args(
            ["--fmix", ".5", "--band", "both", "--device", "cuda:0"]
        )
        self.assertEqual((old.mode, old.probability, legacy.device), ("both", 0.5, "0"))
        p = Path("/nonexistent/run")
        expected = training_overrides(legacy, "m", "d", p)
        for mode in MODES:
            if (
                mode == "soft-matched"
            ):  # This recipe requires an explicit frozen budget.
                continue
            args, cfg = parse_args(["--mode", mode, "--device", "0"])
            self.assertEqual(training_overrides(args, "m", "d", p), expected)
            self.assertEqual(cfg, replace(old, mode=mode))
        self.assertEqual(expected["optimizer"], "SGD")
        self.assertEqual(expected["split"], "val")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--mode", "none", "--fmix", "0.1"])

    def test_source_split_overlap_and_disjoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a, b, test = (root / s for s in ("train", "val", "test"))
            a.mkdir()
            b.mkdir()
            (a / "1.png").touch()
            (b / "2.png").touch()
            splits = {"train": str(a), "val": str(b), "test": str(test)}
            self.assertEqual(
                check_source_splits(splits, {"png"}), {"train_files": 1, "val_files": 1}
            )
            (b / "alias.png").symlink_to(a / "1.png")
            with self.assertRaisesRegex(ValueError, "Train/val overlap"):
                check_source_splits(splits, {"png"})
            with self.assertRaisesRegex(ValueError, "test path"):
                check_source_splits(
                    {**splits, "val": str(b / "2.png"), "test": str(b)}, {"png"}
                )
            test.mkdir()
            (test / "withheld.png").touch()
            (a / "withheld-link.png").symlink_to(test / "withheld.png")
            with self.assertRaisesRegex(ValueError, "resolves into a test path"):
                check_source_splits({**splits, "val": str(b / "2.png")}, {"png"})

    def test_actual_trainer_and_validator_preprocessing_no_training(self):
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        try:
            from ultralytics.models.yolo.detect import (
                DetectionTrainer,
                DetectionValidator,
            )
            from ultralytics.utils.torch_utils import unset_deterministic
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        vanilla = DetectionTrainer.preprocess_batch
        self.addCleanup(unset_deterministic)
        with tempfile.TemporaryDirectory() as d, offline_training_integrations():
            root = Path(d)
            for split in ("train", "val"):
                (root / split).mkdir()
                (
                    root / split / "img.png"
                ).touch()  # Metadata preflight only; no image decode.
            yaml = root / "data.yaml"
            yaml.write_text(
                f"path: {root}\ntrain: train\nval: val\ntest: not-used\nnames: [defect]\n"
            )
            args, cfg = parse_args(
                ["--device", "cpu", "--mode", "low", "--aug-prob", "1"]
            )
            run = reserve_run(root, "run")
            audit = RunAudit(run, {})
            trainer = make_trainer(
                cfg, audit, training_overrides(args, root / "weights.pt", yaml, run)
            )
            self.assertIs(DetectionTrainer.preprocess_batch, vanilla)
            trainer.model = torch.nn.Conv2d(3, 3, 1)
            x = (sample() * 255).byte()
            y = trainer.preprocess_batch({"img": x})["img"]
            self.assertFalse(torch.equal(y, x.float() / 255))
            self.assertEqual(audit.total["seen_images"], len(x))
            trainer.model.eval()
            guarded = trainer.preprocess_batch({"img": x})["img"]
            torch.testing.assert_close(guarded, x.float() / 255, rtol=0, atol=0)
            trainer.test_loader = (
                None  # Only the validator's preprocessing is exercised.
            )
            validator = trainer.get_validator()
            self.assertIs(type(validator).preprocess, DetectionValidator.preprocess)
            self.assertEqual(validator.args.split, "val")
            validator.device = trainer.device
            validated = validator.preprocess(
                {"img": x, **EMPTY_BOXES, "cls": torch.empty(0, 1)}
            )["img"]
            torch.testing.assert_close(validated, x.float() / 255, rtol=0, atol=0)
            self.assertEqual(audit.total["seen_images"], len(x))
            opt = trainer.build_optimizer(
                trainer.model,
                name=trainer.args.optimizer,
                lr=trainer.args.lr0,
                momentum=trainer.args.momentum,
                decay=trainer.args.weight_decay,
            )
            self.assertIsInstance(opt, torch.optim.SGD)
            self.assertTrue(
                all(
                    g["lr"] == 0.01 and g["momentum"] == 0.937 for g in opt.param_groups
                )
            )
            trainer.model.train()
            trainer.batch_augment = BatchAugment(replace(cfg, mode="soft-visible"))
            with self.assertRaisesRegex(KeyError, "bboxes"):
                trainer.preprocess_batch({"img": x})
            self.assertEqual(audit.total["seen_images"], len(x))


if __name__ == "__main__":
    unittest.main()
