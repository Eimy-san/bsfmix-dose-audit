"""Frozen empirical RMS targets and a box-independent bounded matching kernel.

v1b: targets are sampled from the calibration distribution conditioned on the
shared proposal direction strength (RMS of the unscaled per-image delta). The
direction is derived from source and donor amplitudes only, never from box
labels, so the matched arm stays box-blind.
"""

import bisect
import math
from dataclasses import dataclass

import torch

from fmix_ops import post_cast_rms


DEFAULT_BUCKETS = 8


@dataclass(frozen=True)
class BandBudget:
    """Doses bucketed by calibration direction strength, with a marginal fallback."""

    edges: tuple[float, ...]
    buckets: tuple[tuple[float, ...], ...]
    marginal: tuple[float, ...]

    def __post_init__(self):
        for name in ("edges", "marginal"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(
                isinstance(v, float) for v in value
            ):
                raise ValueError(f"Band {name} must be a tuple of floats")
        if not isinstance(self.buckets, tuple) or not all(
            isinstance(bucket, tuple) and all(isinstance(v, float) for v in bucket)
            for bucket in self.buckets
        ):
            raise ValueError("Band buckets must be a tuple of float tuples")
        if not self.marginal or not all(0 <= v <= 1 for v in self.marginal):
            raise ValueError("Expected nonempty doses in [0, 1]")
        if tuple(sorted(self.marginal)) != self.marginal:
            raise ValueError("Marginal doses must be sorted")
        if len(self.buckets) != len(self.edges) + 1:
            raise ValueError("Expected one bucket per edge interval")
        for bucket in self.buckets:
            if tuple(sorted(bucket)) != bucket or any(not 0 <= v <= 1 for v in bucket):
                raise ValueError("Bucket doses must be sorted and in [0, 1]")
        if list(self.edges) != sorted(self.edges) or len(set(self.edges)) != len(
            self.edges
        ):
            raise ValueError("Bucket edges must be strictly increasing")

    def bucket_for(self, direction_rms):
        """Inclusive upper edges; values above the last edge use the last bucket."""
        return bisect.bisect_right(self.edges, direction_rms)


@dataclass(frozen=True)
class RMSBudget:
    """Frozen source-train dose distribution, conditional on direction strength."""

    low: BandBudget
    high: BandBudget
    source_id: str
    n_buckets: int = DEFAULT_BUCKETS

    @classmethod
    def from_marginal(cls, low, high, source_id):
        """Single-bucket budget for tests and degenerate calibrations."""

        def marginal(values):
            doses = tuple(sorted(float(v) for v in values))
            return BandBudget((), (doses,), doses)

        return cls(marginal(low), marginal(high), source_id, 1)

    @classmethod
    def build(cls, observations, source_id, n_buckets=DEFAULT_BUCKETS):
        """observations: band -> iterable of (direction_rms, applied_rms) pairs."""
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(
                "An identifier for the source-train calibration is required"
            )
        if not isinstance(n_buckets, int) or not 1 <= n_buckets <= 64:
            raise ValueError("n_buckets must be an integer in [1, 64]")
        bands = {}
        for band in ("low", "high"):
            pairs = [
                (float(d), float(r))
                for d, r in observations.get(band, ())
                if 0 <= float(d) <= 1 and 0 <= float(r) <= 1
            ]
            if not pairs:
                raise ValueError(f"Expected nonempty {band} RMS calibration in [0, 1]")
            doses = sorted(r for _, r in pairs)
            if n_buckets == 1:
                bands[band] = BandBudget((), (tuple(doses),), tuple(doses))
                continue
            ordered = sorted(pairs)
            k = len(ordered)
            edges, buckets, start = [], [], 0
            for i in range(1, n_buckets):
                cut = (k * i) // n_buckets
                if cut <= start or cut >= k:
                    continue
                edge = (ordered[cut - 1][0] + ordered[cut][0]) / 2
                if edges and edge <= edges[-1]:
                    # Tied direction strengths cannot separate buckets; merge.
                    continue
                edges.append(edge)
                buckets.append(tuple(sorted(r for _, r in ordered[start:cut])))
                start = cut
            buckets.append(tuple(sorted(r for _, r in ordered[start:])))
            bands[band] = BandBudget(tuple(edges), tuple(buckets), tuple(doses))
        return cls(bands["low"], bands["high"], source_id, n_buckets)

    @property
    def marginal(self):
        return {"low": self.low.marginal, "high": self.high.marginal}

    def sample(self, uniform, high, direction_rms):
        """With replacement from the frozen conditional CDF; CPU draws only."""
        values = []
        directions = (
            direction_rms.tolist()
            if torch.is_tensor(direction_rms)
            else list(direction_rms)
        )
        for u, h, d in zip(uniform.tolist(), high.tolist(), directions, strict=True):
            band = self.high if h else self.low
            bucket = band.buckets[band.bucket_for(d)] or band.marginal
            values.append(bucket[int(u * len(bucket))])
        return torch.tensor(values, dtype=torch.float32, device="cpu")


@dataclass(frozen=True)
class RMSObservation:
    index: int
    band: str
    rms: float
    target: float | None = None
    cap: float | None = None
    direction_rms: float | None = None


def summarize_rms(observations, tolerance):
    """Additive counters; the per-band denominator is attempted, not accepted."""
    rms = [r.rms for r in observations]
    metrics = {
        "applied_rms_n": len(rms),
        "applied_rms_zeros": rms.count(0.0),
        "applied_rms_sum": math.fsum(rms),
        "applied_rms_sum_sq": math.fsum(v * v for v in rms),
    }
    matched = [r for r in observations if r.target is not None]
    errors = [r.rms - r.target for r in matched]
    metrics.update(
        budget_target_n=len(matched),
        budget_target_zeros=sum(r.target == 0 for r in matched),
        budget_target_sum=math.fsum(r.target for r in matched),
        budget_error_sum=math.fsum(errors),
        budget_abs_error_sum=math.fsum(map(abs, errors)),
        budget_above_cap=sum(r.target > r.cap for r in matched),
        budget_outside_tolerance=sum(abs(e) > tolerance for e in errors),
    )
    return metrics


@torch.no_grad()
def solve_rms_scale(source, delta, target, dtype, *, max_scale, steps):
    """Choose the closer final bracket endpoint on [0, max_scale] after clamp/cast.

    Inputs are aligned float32 normalized images/directions and valid per-image
    targets. Along a fixed direction, clamped and rounded absolute differences
    from the source are nondecreasing, but can be flat or jump. Return the cap
    RMS as well as the scale so the caller can distinguish saturation from error.
    """
    if not 0 < max_scale <= torch.finfo(torch.float32).max:
        raise ValueError("max_scale must be positive and fit fp32")
    if not isinstance(steps, int) or not 1 <= steps <= 32:
        raise ValueError("steps must be an integer in [1,32]")

    def rms_at(scale):
        out = (source + scale[:, None, None, None] * delta).clamp(0, 1).to(dtype)
        return post_cast_rms(source, out)

    lo = torch.zeros_like(target)
    hi = limit = torch.full_like(target, max_scale)
    lo_rms = torch.zeros_like(target)
    hi_rms = cap_rms = rms_at(hi)
    for _ in range(steps):
        mid = lo + (hi - lo) * 0.5
        mid_rms = rms_at(mid)
        below = mid_rms < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        lo_rms = torch.where(below, mid_rms, lo_rms)
        hi_rms = torch.where(below, hi_rms, mid_rms)
    nearest = torch.where(target - lo_rms <= hi_rms - target, lo, hi)
    nearest = torch.where(target > cap_rms, limit, nearest)
    scale = torch.where((target == 0) | (cap_rms == 0), 0.0, nearest)
    return scale, cap_rms
