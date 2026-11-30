"""Per-run, train-only batch augmentation with a mode-independent draw plan."""

from dataclasses import dataclass

import torch

from fmix_budget import RMSBudget, RMSObservation, solve_rms_scale, summarize_rms
from fmix_ops import post_cast_rms, spatial_delta, spectral_delta
from fmix_visibility import BoxContrast, constrain_delta

MODES = (
    "none",
    "low",
    "high",
    "both",
    "fact-local",
    "fact-as-partial",
    "fact-global",
    "found-pfa",
    "apr-p",
    "pasta",
    "spatial",
    "soft-visible",
    "soft-free",
    "soft-matched",
)
PAIR_MODES = frozenset(MODES) - {"none", "pasta", "spatial"}
SOFT_MODES = frozenset({"soft-visible", "soft-free", "soft-matched"})


@dataclass(frozen=True)
class AugConfig:
    mode: str = "none"
    probability: float = 0.5
    seed: int = 0
    low_min: float = 0.06
    low_max: float = 0.16
    high_inner: float = 0.20
    high_outer: float = 0.45
    fact_max_weight: float = 1.0
    pasta_scale: float = 1.0
    pasta_power: float = 2.0
    pasta_offset: float = 0.0
    spatial_strength: float = 0.25
    soft_alpha: float = 0.5
    visibility_floor: float = 0.85
    rms_budget: RMSBudget | None = None
    budget_seed: int | None = None
    budget_max_scale: float = 1.0
    budget_steps: int = 12
    budget_tolerance: float = 1e-4
    fact_as_radius: float = 0.09

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unknown augmentation mode: {self.mode}")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**63:
            raise ValueError("Augmentation seed must be an integer in [0, 2**63)")
        limits = (
            self.probability,
            self.soft_alpha,
            self.visibility_floor,
            self.fact_max_weight,
            self.pasta_scale,
            self.pasta_offset,
            self.spatial_strength,
        )
        if not all(0 <= x <= 1 for x in limits) or min(limits[1:4]) == 0:
            raise ValueError(
                "Probabilities and strengths must be in [0,1]; soft alpha, floor and FACT weight > 0"
            )
        if not (
            0 < self.low_min <= self.low_max < self.high_inner < self.high_outer <= 0.5
        ):
            raise ValueError("Expected disjoint ordered low and high radii in (0, 0.5]")
        if not 0 < self.fact_as_radius < 0.5:
            raise ValueError("FACT AS-partial radius must be in (0, 0.5)")
        if not 0 < self.pasta_power <= 8:
            raise ValueError("PASTA radial power must be in (0,8]")
        if self.mode == "pasta" and self.pasta_scale + self.pasta_offset == 0:
            raise ValueError("PASTA needs nonzero noise strength")
        if self.mode == "spatial" and self.spatial_strength == 0:
            raise ValueError("Spatial sharpening needs nonzero strength")
        if self.mode == "soft-matched" and not isinstance(self.rms_budget, RMSBudget):
            raise ValueError(
                "soft-matched requires a frozen RMSBudget from source train"
            )
        if self.budget_seed is not None and (
            not isinstance(self.budget_seed, int)
            or not 0 <= self.budget_seed < 2**63
            or (self.budget_seed & 0xFFFFFFFF) == (self.seed & 0xFFFFFFFF)
        ):
            raise ValueError(
                "Budget seed must be an integer in [0, 2**63) with distinct "
                "low 32 bits from the proposal seed"
            )
        if not (
            0 < self.budget_max_scale <= torch.finfo(torch.float32).max
            and self.budget_max_scale * self.soft_alpha <= 1
        ):
            raise ValueError(
                "Budget scale cap must be positive, fit fp32, and keep alpha <= 1"
            )
        if not isinstance(self.budget_steps, int) or not 1 <= self.budget_steps <= 32:
            raise ValueError("Budget bisection steps must be an integer in [1,32]")
        if not 0 <= self.budget_tolerance <= 1:
            raise ValueError("Budget RMS tolerance must be in [0,1]")


@dataclass
class BatchPlan:
    selected: torch.Tensor
    donor: torch.Tensor
    high: torch.Tensor
    radius: torch.Tensor
    uniform: torch.Tensor
    vertical: torch.Tensor
    noise_seed: int


class BatchSchedule:
    """Fixed CPU RNG consumption per batch, independent of mode and fallback."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

    def draw(self, n):
        rnd = torch.rand((5, n), device="cpu", generator=self.rng)
        order = torch.randperm(n, device="cpu", generator=self.rng)
        donor = torch.full((n,), -1, device="cpu", dtype=torch.long)
        if n >= 2:
            # A single random cycle is a bijection without fixed points. Donors
            # come from the original whole batch, regardless of selection/band.
            donor[order] = order.roll(-1)
        cfg = self.cfg
        return BatchPlan(
            (rnd[0] < cfg.probability).nonzero().flatten(),
            donor,
            rnd[1] < 0.5,
            cfg.low_min + (cfg.low_max - cfg.low_min) * rnd[2],
            rnd[3],
            rnd[4] < 0.5,
            int(torch.randint(2**63 - 1, (), generator=self.rng, device="cpu")),
        )


def register():
    """Reject the unsafe legacy global hook instead of silently resuming without it."""
    raise RuntimeError(
        "The global FMix hook was removed. Use code/train.py with a new --name; "
        "the legacy resume script does not preserve the new augmentation state."
    )


def _clip_counts(raw, prefix):
    lo, hi = raw < 0, raw > 1
    n, c, h, w = raw.shape

    def per_image(a):
        return a.flatten(1).sum(1)

    return {
        f"{prefix}_values": torch.full(
            (n,), c * h * w, dtype=torch.long, device=raw.device
        ),
        f"{prefix}_below_values": per_image(lo),
        f"{prefix}_above_values": per_image(hi),
        f"{prefix}_pixels": torch.full(
            (n,), h * w, dtype=torch.long, device=raw.device
        ),
        f"{prefix}_clipped_pixels": per_image((lo | hi).any(1)),
    }


class BatchAugment:
    def __init__(self, cfg):
        self.cfg = cfg
        self.schedule = BatchSchedule(cfg)
        self.budget_rng = None
        if cfg.mode == "soft-matched":
            seed = cfg.budget_seed
            if seed is None:
                seed = cfg.seed ^ 0x5EDA2B47583A9FE1
            self.budget_rng = torch.Generator(device="cpu").manual_seed(seed)
        self.last_rms = ()
        self.last_dir_rms = ()
        self.last_attempts = ()

    @torch.no_grad()
    def apply(self, img, batch):
        """Return BCHW and additive metrics. last_rms includes non-attempted zeros."""
        if (
            img.ndim != 4
            or img.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or min(img.shape) < 1
        ):
            raise ValueError(
                "Expected a nonempty normalized BCHW fp32/fp16/bf16 training batch"
            )
        cfg = self.cfg
        plan = self.schedule.draw(len(img))
        ids = plan.selected
        self.last_rms = (0.0,) * len(img)
        self.last_dir_rms = (0.0,) * len(img)
        self.last_attempts = ()
        draws = None
        if self.budget_rng is not None:
            # One separate variate per scheduled row even when no proposal is used.
            draws = torch.rand(
                len(img), generator=self.budget_rng, device="cpu", dtype=torch.float64
            )
        counts = {
            "batches": 1,
            "seen_images": len(img),
            "selected_images": len(ids),
        }
        if cfg.mode == "none" or not len(ids):
            counts["disabled_draws"] = len(ids) if cfg.mode == "none" else 0
            counts.update(summarize_rms((), cfg.budget_tolerance))
            return img, counts, {}
        if len(img) == 1:
            counts["singleton_budget_skips"] = len(ids)
            counts["no_donor_skips"] = len(ids) if cfg.mode in PAIR_MODES else 0
            counts.update(summarize_rms((), cfg.budget_tolerance))
            return img, counts, {}

        # Native fp32 FFT on CUDA/CPU; explicit MPS CPU route, never a fallback
        # on error. Transfer only the images actually needed for the proposal.
        dev = torch.device("cpu") if img.device.type == "mps" else img.device
        img_ids = ids.to(img.device)
        high_cpu = (
            plan.high[ids]
            if cfg.mode in SOFT_MODES or cfg.mode == "both"
            else torch.full_like(ids, cfg.mode == "high", dtype=torch.bool)
        )
        high = high_cpu.to(dev)
        weight = torch.ones(len(ids), device=dev, dtype=torch.float32)
        if cfg.mode in {"fact-local", "fact-global"}:
            weight = plan.uniform[ids].to(dev) * cfg.fact_max_weight
        elif cfg.mode == "found-pfa":
            # FOUND v1 Sec. 4.2 uses U(0,1), not Algorithm 1's Beta. Same operator
            # as FACT AM at eta=1, with shared per-image triggers and in-batch
            # instead of source-dataset donors. PFA only, no CLIP or vMF.
            weight = plan.uniform[ids].to(dev)
        if cfg.mode in SOFT_MODES:
            weight *= cfg.soft_alpha
        if cfg.mode in PAIR_MODES:
            donor = plan.donor[ids]
            pool_ids = torch.cat((ids, donor)).unique(sorted=True)
            src, dst = (torch.searchsorted(pool_ids, ix).to(dev) for ix in (ids, donor))
            pool = img.index_select(0, pool_ids.to(img.device)).to(
                device=dev, dtype=torch.float32
            )
            x = pool.index_select(0, src)
        else:
            x = pool = img.index_select(0, img_ids).to(device=dev, dtype=torch.float32)
            src = dst = torch.arange(len(ids), device=dev)
        if cfg.mode == "spatial":
            delta = spatial_delta(x, plan.vertical[ids].to(dev), cfg.spatial_strength)
        else:
            delta = spectral_delta(
                pool,
                src,
                dst,
                high,
                plan.radius[ids].to(dev),
                weight,
                cfg,
                plan.noise_seed,
            )
        raw = x + delta
        # Direction strength is mode-independent: the matched arm reads it, the
        # visible arm's gating does not change it, and no box label enters it.
        direction = delta.flatten(1).pow(2).mean(1).sqrt()
        applied = raw
        scale = torch.ones_like(weight)
        blind = background = torch.zeros_like(weight, dtype=torch.bool)
        backoffs = rejects = torch.zeros_like(blind)
        match = None
        if cfg.mode == "soft-visible":
            boxes = BoxContrast.from_batch(x, ids, batch["bboxes"], batch["batch_idx"])
            scale = constrain_delta(x, delta, boxes, cfg.visibility_floor)
            blind, background = boxes.blind, boxes.background
            backoffs, rejects = scale == 0.5, scale == 0
            applied = x + scale[:, None, None, None] * delta
        elif cfg.mode == "soft-matched":
            assert cfg.rms_budget is not None and draws is not None
            target = cfg.rms_budget.sample(draws[ids], high_cpu, direction.cpu()).to(
                dev
            )
            scale, cap = solve_rms_scale(
                x,
                delta,
                target,
                img.dtype,
                max_scale=cfg.budget_max_scale,
                steps=cfg.budget_steps,
            )
            match = (target, cap)
            applied = x + scale[:, None, None, None] * delta
        accepted = (scale > 0) & (weight > 0)
        out = applied.clamp(0, 1).to(img.dtype)
        proposed = _clip_counts(raw, "proposed")
        applied_clip = (
            _clip_counts(applied, "applied")
            if applied is not raw
            else {
                key.replace("proposed_", "applied_", 1): value
                for key, value in proposed.items()
            }
        )
        # Float round-off alone does not count as changed when the exact
        # returned dtype represents the same sample.
        metrics = {
            "attempted_images": torch.ones_like(scale, dtype=torch.long),
            "transformed_images": accepted,
            "changed_images": (out != x.to(img.dtype)).flatten(1).any(1),
            "visibility_backoffs": backoffs,
            "visibility_rejects": rejects,
            "visibility_unscorable": blind,
            "visibility_background": background,
            "nonfinite_images": ~raw.isfinite().flatten(1).all(1),
            **proposed,
            **{k: v * accepted for k, v in applied_clip.items()},
        }
        if cfg.mode in SOFT_MODES or cfg.mode in {"low", "high", "both"}:
            groups = ("low", "high")
            masks = (~high, high)
            attempt_groups = ["high" if h else "low" for h in high_cpu.tolist()]
        else:
            groups = (cfg.mode,)
            masks = (torch.ones_like(accepted),)
            attempt_groups = [cfg.mode] * len(ids)
        values = torch.stack(tuple(metrics.values())).long()
        # Keep integer bookkeeping exact, separate from the floating RMS samples.
        rows = torch.stack([(values * mask).sum(1) for mask in masks]).tolist()
        bands = dict(zip(groups, (dict(zip(metrics, row)) for row in rows)))
        counts.update({key: sum(b[key] for b in bands.values()) for key in metrics})
        if counts.pop("nonfinite_images"):
            raise FloatingPointError(
                f"Non-finite {cfg.mode} training augmentation proposal"
            )
        for b in bands.values():
            b.pop("nonfinite_images")
        rms = post_cast_rms(x, out)
        directions = direction.tolist()
        if match is None:
            doses = ((r, None, None, d) for r, d in zip(rms.tolist(), directions))
        else:
            doses = torch.stack((rms, *match), dim=1).tolist()
            doses = [row + [d] for row, d in zip(doses, directions)]
        self.last_attempts = tuple(
            RMSObservation(i, band, *dose)
            for i, band, dose in zip(ids.tolist(), attempt_groups, doses, strict=True)
        )
        batch_rms = [0.0] * len(img)
        batch_dir = [0.0] * len(img)
        for r in self.last_attempts:
            batch_rms[r.index] = r.rms
            batch_dir[r.index] = r.direction_rms
        self.last_rms = tuple(batch_rms)
        self.last_dir_rms = tuple(batch_dir)
        counts.update(summarize_rms(self.last_attempts, cfg.budget_tolerance))
        for band, b in bands.items():
            attempts = [r for r in self.last_attempts if r.band == band]
            b.update(summarize_rms(attempts, cfg.budget_tolerance))
        result = img.clone()
        result.index_copy_(0, img_ids, out.to(img.device))
        return result, counts, bands


def calibrate_source_train_budget(cfg, source_train_batches, *, source_id):
    """Fit once on (normalized BCHW, labels) from the caller's source-train loader.

    Caller must verify split provenance and keep the reference preprocessing and
    proposal recipe fixed. No model, optimizer, val/test data, or online updates.
    """
    if cfg.mode != "soft-visible":
        raise ValueError("Calibrate RMS with the soft-visible reference configuration")
    observations = {"low": [], "high": []}
    reference = BatchAugment(cfg)
    for img, batch in source_train_batches:
        reference.apply(img, batch)
        for r in reference.last_attempts:
            observations[r.band].append((r.direction_rms, r.rms))
    return RMSBudget.build(observations, source_id)
