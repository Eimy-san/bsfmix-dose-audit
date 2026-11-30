"""Prediction-level TTA: frequency-aware input-variant ensemble + WBF merge.

The spectral diagnosis selects the variant set:
  style-dominant shifts -> photometric variants (gamma down/up, CLAHE)
  detail-dominant shifts -> sharpening variant
  always includes the original view (highest fusion weight).
Multi-view fusion uses this project's existing IoU-connected clustering,
not the reference WBF implementation.
"""

import cv2
import numpy as np

from shift_suite import DETAIL_SHIFTS, STYLE_SHIFTS


def _gamma(img, g):
    x = np.clip(img.astype(np.float32) / 255.0, 0, 1)
    return np.clip(np.power(x, g) * 255, 0, 255).astype(np.uint8)


def _clahe(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def _unsharp(img, amount=1.2):
    blur = cv2.GaussianBlur(img, (5, 5), 1.0)
    f = img.astype(np.float32)
    return np.clip(f + amount * (f - blur), 0, 255).astype(np.uint8)


def _identity(img):
    return img


STYLE_VARIANTS = [
    ("orig", _identity),
    ("gamma_dn", lambda x: _gamma(x, 0.75)),
    ("gamma_up", lambda x: _gamma(x, 1.35)),
    ("clahe", _clahe),
]
DETAIL_VARIANTS = [("orig", _identity), ("unsharp", _unsharp)]


def variants_for(shift):
    if shift == "clean":
        return ["orig"]
    if shift in STYLE_SHIFTS:
        fam = STYLE_VARIANTS
    elif shift in DETAIL_SHIFTS:
        fam = DETAIL_VARIANTS
    else:
        raise ValueError(f"Unknown shift: {shift}")
    return [v for v, _ in fam]


def make_variant(img, name):
    table = dict(STYLE_VARIANTS + DETAIL_VARIANTS)
    return table[name](img)


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(ua, 1e-9)


def wbf_merge(box_lists, weights=None, iou_thr=0.55):
    """Weighted Box Fusion across variant detections.

    box_lists: list of (N_i, 6) arrays [x1,y1,x2,y2,score,cls], same frame.
    Returns (M, 6) array. A single input view is returned unchanged (copied).
    """
    if len(box_lists) == 1:
        return box_lists[0].copy()
    if weights is None:
        weights = [1.0] * len(box_lists)
    boxes_cls_score = []
    cls_set = set()
    for bl in box_lists:
        if len(bl):
            cls_set |= {int(c) for c in bl[:, 5]}
    for c in sorted(cls_set):
        B, S, W = [], [], []
        for bl, w in zip(box_lists, weights):
            if len(bl) == 0:
                continue
            m = bl[:, 5].astype(int) == c
            if not m.any():
                continue
            B.append(bl[m, :4].tolist())
            S.append(bl[m, 4].tolist())
            W.append(w)
        if not B:
            continue
        for b, s in _wbf_single_class(B, S, W, iou_thr):
            boxes_cls_score.append([b[0], b[1], b[2], b[3], s, c])
    if not boxes_cls_score:
        return np.zeros((0, 6), np.float32)
    return np.array(boxes_cls_score, dtype=np.float32)


def _wbf_single_class(B, S, W, iou_thr):
    all_boxes, all_scores, all_w = [], [], []
    for li, (bl, sl) in enumerate(zip(B, S)):
        for b, s in zip(bl, sl):
            all_boxes.append(b)
            all_scores.append(s)
            all_w.append(W[li])
    order = np.argsort(-np.asarray(all_scores))
    used = np.zeros(len(all_boxes), bool)
    results = []
    for idx in order:
        if used[idx]:
            continue
        cluster = [idx]
        used[idx] = True
        grew = True
        while grew:
            grew = False
            for j in range(len(all_boxes)):
                if used[j]:
                    continue
                if any(_iou(all_boxes[j], all_boxes[k]) > iou_thr for k in cluster):
                    cluster.append(j)
                    used[j] = True
                    grew = True
        ws = np.array([all_w[i] for i in cluster])
        bs = np.array([all_boxes[i] for i in cluster])
        ss = np.array([all_scores[i] for i in cluster])
        fused = (bs * ws[:, None]).sum(0) / ws.sum()
        score = float((ss * ws).sum() / ws.sum())
        results.append((fused.tolist(), score))
    return results
