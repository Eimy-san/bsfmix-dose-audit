"""Source-box contrast check, not an annotation or defect-visibility guarantee."""

import math
from dataclasses import dataclass

import torch


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _points(rect, width, probes):
    x0, y0, x1, y1 = rect
    nx, ny = min(probes, x1 - x0), min(probes, y1 - y0)
    return [
        (y0 + (2 * i + 1) * (y1 - y0) // (2 * ny)) * width
        + x0
        + (2 * j + 1) * (x1 - x0) // (2 * nx)
        for i in range(ny)
        for j in range(nx)
    ]


@dataclass
class BoxContrast:
    """Fixed, bounded probes in a box and its nearby unlabeled ring strips.

    Contrast is RMS distance of inside grayscale values from the sampled local
    background mean. Noise and unannotated neighbors can fool this proxy.
    Whole (clipped) strips overlapping other GT boxes are conservatively omitted.
    """

    rows: torch.Tensor
    inside: torch.Tensor
    in_mask: torch.Tensor
    ring: torch.Tensor
    ring_mask: torch.Tensor
    blind: torch.Tensor
    background: torch.Tensor

    @classmethod
    def from_batch(cls, x, selected, bboxes, batch_idx, probes=5):
        h, w = x.shape[-2:]
        dev = x.device
        if bboxes.ndim != 2 or bboxes.shape != (batch_idx.numel(), 4):
            raise ValueError(
                "Expected aligned YOLO normalized xywh bboxes and batch_idx"
            )
        local = {int(k): i for i, k in enumerate(selected.tolist())}
        by_image = [[] for _ in local]
        for k, box in zip(
            batch_idx.detach().cpu().reshape(-1).tolist(),
            bboxes.detach().cpu().tolist(),
        ):
            if k not in local:
                continue
            cx, cy, bw, bh = box
            if (
                not all(map(math.isfinite, box))
                or min(bw, bh) <= 0
                or min(box) < 0
                or max(box) > 1.00001
            ):
                raise ValueError(f"Invalid normalized source bbox: {box}")
            x0, x1 = (
                max(0, math.floor((cx - bw / 2) * w)),
                min(w, math.ceil((cx + bw / 2) * w)),
            )
            y0, y1 = (
                max(0, math.floor((cy - bh / 2) * h)),
                min(h, math.ceil((cy + bh / 2) * h)),
            )
            if x0 >= x1 or y0 >= y1:
                raise ValueError(f"Source bbox has no image support: {box}")
            by_image[local[k]].append((x0, y0, x1, y1))

        rows, insides, rings = [], [], []
        blind = [False] * len(local)
        for i, boxes in enumerate(by_image):
            for j, (x0, y0, x1, y1) in enumerate(boxes):
                dx, dy = (
                    max(1, math.ceil((x1 - x0) / 4)),
                    max(1, math.ceil((y1 - y0) / 4)),
                )
                l, t, r, b = (
                    max(0, x0 - dx),
                    max(0, y0 - dy),
                    min(w, x1 + dx),
                    min(h, y1 + dy),
                )
                strips = [
                    (l, t, r, y0),
                    (l, y1, r, b),
                    (l, y0, x0, y1),
                    (x1, y0, r, y1),
                ]
                ring = [
                    p
                    for s in strips
                    if s[0] < s[2]
                    and s[1] < s[3]
                    and not any(
                        j != k and _overlap(s, other) for k, other in enumerate(boxes)
                    )
                    for p in _points(s, w, probes)
                ]
                if not ring:
                    blind[i] = True
                    continue
                rows.append(i)
                insides.append(_points(boxes[j], w, probes))
                rings.append(ring)

        def pack(points, columns):
            indices = [p + [0] * (columns - len(p)) for p in points]
            mask = [[j < len(p) for j in range(columns)] for p in points]
            return (
                torch.tensor(indices, device=dev, dtype=torch.long).reshape(
                    -1, columns
                ),
                torch.tensor(mask, device=dev, dtype=torch.bool).reshape(-1, columns),
            )

        return cls(
            torch.tensor(rows, device=dev, dtype=torch.long),
            *pack(insides, probes**2),
            *pack(rings, 4 * probes**2),
            torch.tensor(blind, device=dev),
            torch.tensor([not b for b in by_image], device=dev),
        )

    def score2(self, x):
        """Squared RMS; gather pixels before averaging channels to limit cost."""
        plane = x.flatten(2).transpose(1, 2)
        ring = plane[self.rows[:, None], self.ring].mean(-1)
        mean = (ring * self.ring_mask).sum(1) / self.ring_mask.sum(1)
        inner = plane[self.rows[:, None], self.inside].mean(-1)
        return ((inner - mean[:, None]).square() * self.in_mask).sum(
            1
        ) / self.in_mask.sum(1)

    def passes(self, x, threshold2):
        # Evaluate every scorable box; one failure rejects the whole image.
        bad = self.blind.clone()
        bad[self.rows[self.score2(x) + 1e-12 < threshold2].unique()] = True
        return ~bad


def constrain_delta(x, delta, boxes, floor):
    """Try full and half of the planned weight, then fall back to the source.

    Check what the detector would see (after clipping). Same spectral delta,
    no additional FFT, and no data-dependent RNG calls. For an annotated image
    with an unscorable box, use the unchanged image; no-box images are ungated.
    """
    threshold2 = boxes.score2(x) * floor**2
    full = boxes.passes((x + delta).clamp(0, 1), threshold2)
    scale = full.to(x.dtype)
    if bool((~full & ~boxes.blind).any()):
        half = boxes.passes((x + 0.5 * delta).clamp(0, 1), threshold2)
        scale = torch.where(~full & half, 0.5, scale)
    return scale
