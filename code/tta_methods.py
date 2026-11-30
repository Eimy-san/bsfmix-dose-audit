"""Test-time adaptation methods for lightweight defect detectors.

Methods:
  source      : no adaptation
  bn_stats    : BN running-stat update on ORIGINAL test views (naive)
  tent        : entropy minimization on BN affine, ORIGINAL views (Wang et al. 2021)
  sd_bn       : OURS  -- BN stats estimated from LOW-PASS-filtered views only
  sd_tent     : OURS  -- sd_bn + gated entropy on affine params from low-pass views

All methods mutate a freshly loaded detector in place; `snapshot`/`restore`
guarantee identical source state across runs.
"""

import copy

import torch
import torch.nn as nn

from detector_io import predict, IMGSZ


def find_bn_modules(net):
    return [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def low_pass(x: torch.Tensor, sigma: float = 8.0) -> torch.Tensor:
    """Gaussian low-pass of the letterboxed input (style-dominant component)."""
    k = int(6 * sigma) | 1
    ax = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    g = g / g.sum()
    pad = k // 2
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
    xp = torch.nn.functional.conv2d(xp, g.view(1, 1, 1, k).expand(3, 1, 1, k), groups=3)
    xp = torch.nn.functional.conv2d(xp, g.view(1, 1, k, 1).expand(3, 1, k, 1), groups=3)
    return xp


class TTAState:
    """Snapshot/restore of everything a TTA method may touch."""

    def __init__(self, net):
        self.bns = find_bn_modules(net)
        self.buf = [
            (
                m.running_mean.clone(),
                m.running_var.clone(),
                m.num_batches_tracked.clone(),
                m.weight.detach().clone(),
                m.bias.detach().clone(),
            )
            for m in self.bns
        ]

    def restore(self):
        for m, (rm, rv, nb, w, b) in zip(self.bns, self.buf):
            m.running_mean.copy_(rm)
            m.running_var.copy_(rv)
            m.num_batches_tracked.copy_(nb)
            m.weight.copy_(w)
            m.bias.copy_(b)


def _bn_forward_update(net, x, momentum):
    bns = find_bn_modules(net)
    saved = [(m, m.training, m.momentum) for m in bns]
    for m in bns:
        m.training = True
        m.momentum = momentum
    try:
        with torch.no_grad():
            net(x)
    finally:
        for m, t, mom in saved:
            m.training = t
            m.momentum = mom


def _cls_entropy_loss(net, x, tau=0.05):
    out = net(x)
    y = out[0] if isinstance(out, (list, tuple)) else out
    if isinstance(y, (list, tuple)):
        y = y[0]
    scores = y[0, 4:]  # (nc, N) post-sigmoid
    pmax, _ = scores.max(0)
    mask = pmax > tau
    if mask.sum() < 1:
        return None
    p = scores[:, mask].clamp_min(1e-6)
    ent = -(p * p.log()).sum(0)
    w = p.max(0).values.detach()
    return (w * ent).sum() / w.sum()


class TTAMethod:
    def __init__(
        self,
        name,
        blur_sigma=8.0,
        bn_momentum=0.1,
        tent_lr=1e-4,
        tent_tau=0.05,
        tent_steps=1,
    ):
        self.name = name
        self.blur_sigma = blur_sigma
        self.bn_momentum = bn_momentum
        self.tent_lr = tent_lr
        self.tent_tau = tent_tau
        self.tent_steps = tent_steps
        # BSE: predict with the frame's own batch statistics (buffers frozen)
        self.predict_with_batch_stats = name == "bse"

    def enable_bse(self, net):
        for m in find_bn_modules(net):
            m.training = True
            m.momentum = 0.0

    def adapt_image(self, net, x):
        if self.name == "source":
            return 0.0
        if self.name == "bse":
            return 1.0  # handled by enable_bse + predict_with_batch_stats
        if self.name in ("bn_stats", "sd_bn"):
            view = x if self.name == "bn_stats" else low_pass(x, self.blur_sigma)
            _bn_forward_update(net, view, self.bn_momentum)
            return 1.0
        if self.name in ("tent", "sd_tent"):
            view = x if self.name == "tent" else low_pass(x, self.blur_sigma)
            if self.name == "sd_tent":
                _bn_forward_update(net, view, self.bn_momentum)
            bns = find_bn_modules(net)
            for m in bns:
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
            opt = torch.optim.SGD(
                [p for m in bns for p in (m.weight, m.bias)],
                lr=self.tent_lr,
                momentum=0.9,
            )
            net.eval()
            loss_val = 0.0
            for _ in range(self.tent_steps):
                opt.zero_grad()
                loss = _cls_entropy_loss(net, view, self.tent_tau)
                if loss is None:
                    break
                loss.backward()
                opt.step()
                loss_val = float(loss.detach())
            for m in bns:
                m.weight.requires_grad_(False)
                m.bias.requires_grad_(False)
            return loss_val
        raise ValueError(self.name)


METHODS = {
    "source": lambda: TTAMethod("source"),
    "bn_stats": lambda: TTAMethod("bn_stats"),
    "tent": lambda: TTAMethod("tent"),
    "sd_bn": lambda: TTAMethod("sd_bn"),
    "sd_tent": lambda: TTAMethod("sd_tent"),
    "bse": lambda: TTAMethod("bse"),
}
