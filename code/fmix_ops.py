"""Numerical kernels for training-only amplitude and spatial controls."""

import math

import torch
from torch.nn import functional as F


# The local audit notes confirm the qualitative PASTA mechanism only. Do not
# report this as the verified ICCV detection recipe until checked against source.
PASTA_STATUS = "PASTA-style Gaussian radial multiplier; primary formula, settings and implementation not locally verified"


def post_cast_rms(source, returned):
    """Per-image RMS in [0,1] image units, over all channels and pixels."""
    diff = (returned.float() - source.float()).flatten(1)
    peak = diff.abs().amax(1).clamp_min(torch.finfo(diff.dtype).tiny)
    # Rescale before squaring so small, representable changes do not square to 0.
    return peak * (diff / peak[:, None]).square().mean(1).sqrt()


def spatial_delta(x, vertical, strength):
    """Directional local sharpening; no geometry or evaluation corruption is reused."""
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    y = (padded[..., :-2, 1:-1] + padded[..., 2:, 1:-1]) * 0.5
    z = (padded[..., 1:-1, :-2] + padded[..., 1:-1, 2:]) * 0.5
    return (x - torch.where(vertical[:, None, None, None], y, z)) * strength


def frequency_grid(x):
    h, w = x.shape[-2:]
    m = min(h, w)
    ky = (
        torch.fft.fftfreq(h, d=1 / h, device=x.device, dtype=torch.float32) / m
    ).abs()[:, None]
    kx = (torch.fft.rfftfreq(w, d=1 / w, device=x.device, dtype=torch.float32) / m)[
        None, :
    ]
    return ky, kx, ky.square() + kx.square()


def pasta_multiplier(shape, size, device, seed, scale, power, offset, radius2):
    """N(1, sigma^2) with sigma = offset + scale * normalized_radius**power.

    Use one independent draw per conjugate pair and channel, with no image
    renormalization. This matches neither an asserted paper setting nor budget
    in output-space magnitude. Negative draws are signed spectral gains.
    """
    h, w = size
    corner = math.hypot(h // 2, w // 2) / min(h, w)
    r = radius2.sqrt() / (corner or 1.0)
    sigma = offset + scale * r.pow(power)
    g = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(shape, device=device, generator=g, dtype=torch.float32)
    # rFFT stores both vertical conjugates only on the DC/Nyquist columns.
    k = torch.arange(h, device=device)
    pair = torch.minimum(k, (-k) % h)
    noise[..., :, 0] = noise[..., pair, 0]
    if w % 2 == 0:
        noise[..., :, -1] = noise[..., pair, -1]
    return 1 + sigma * noise


def spectral_delta(pool, source, donor, high, radius, weight, cfg, noise_seed):
    """Compute an image-space delta so zero amplitude change is exactly a no-op."""
    size = pool.shape[-2:]
    spectrum = torch.fft.rfft2(pool)
    current = spectrum.index_select(0, source)
    amp = current.abs()
    if cfg.mode == "pasta":
        radius2 = frequency_grid(pool)[2]
        gain = pasta_multiplier(
            amp.shape,
            size,
            pool.device,
            noise_seed,
            cfg.pasta_scale,
            cfg.pasta_power,
            cfg.pasta_offset,
            radius2,
        )
        diff = amp * (gain - 1)
    else:
        diff = spectrum.index_select(0, donor).abs() - amp
        if cfg.mode == "fact-as-partial":
            # FACT v1 Sec. 4.6 gives r=0.09. Our discrete window uses an inclusive
            # DC-centered square with half-width floor(r*min(H,W)) in FFT bins.
            # The hard swap uses no scheduled radius or interpolation weight.
            h, w = size
            b = math.floor(cfg.fact_as_radius * min(size))
            row = torch.arange(h, device=pool.device)
            col = torch.arange(w // 2 + 1, device=pool.device)
            mask = (torch.minimum(row, h - row)[:, None] <= b) & (col[None] <= b)
            diff = torch.where(mask, diff, 0)
        else:
            if cfg.mode not in {"fact-global", "found-pfa", "apr-p"}:
                ky, kx, rr2 = frequency_grid(pool)
                radius = radius[:, None, None]
                if cfg.mode == "fact-local":
                    mask = torch.maximum(ky, kx) <= radius
                else:
                    low = rr2 <= radius.square()
                    hi = (rr2 >= cfg.high_inner**2) & (rr2 <= cfg.high_outer**2)
                    mask = torch.where(high[:, None, None], hi, low)
                diff = diff * mask[:, None]
            diff = diff * weight[:, None, None, None]
    # For a zero coefficient use phase zero. For nonzero coefficients the
    # original unit phasor (including signed real DC/Nyquist bins) is exact.
    phase = torch.where(amp > 0, current / torch.where(amp > 0, amp, 1), 1 + 0j)
    return torch.fft.irfft2(diff * phase, s=size)
