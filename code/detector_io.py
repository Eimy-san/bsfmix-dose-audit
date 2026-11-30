"""Detector I/O layer: model loading, preprocessing, online prediction, COCO eval.

Replicates Ultralytics letterbox preprocessing so that adaptation forwards and
evaluation forwards see identical inputs. Predictions are collected per image
and evaluated offline with pycocotools (AP50, AP50-95, size-split APs).
"""

import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

from ultralytics import YOLO

DATA_ROOT = Path("data/neu_det_yolo")
CLS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
IMGSZ = 640
CONF = 0.001  # keep low conf for COCO eval
IOU_NMS = 0.7
MAX_DET = 300


def load_model(weights="runs/yolov8n_neu/weights/best.pt"):
    y = YOLO(weights)
    net = y.model
    net.eval().to("cpu")
    return y, net


def letterbox(img_bgr, new_shape=IMGSZ, color=114):
    """Ultralytics-style letterbox for square target (scaleup allowed)."""
    h, w = img_bgr.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh, dw = (new_shape - nh) // 2, (new_shape - nw) // 2
    dh2, dw2 = new_shape - nh - dh, new_shape - nw - dw
    out = cv2.copyMakeBorder(
        resized, dh, dh2, dw, dw2, cv2.BORDER_CONSTANT, value=(color,) * 3
    )
    return out, r, dw, dh


def preprocess(path_or_img, device="cpu"):
    """NEU-DET grayscale jpg -> normalized RGB tensor (1,3,640,640)."""
    if isinstance(path_or_img, (str, Path)):
        img = cv2.imread(str(path_or_img), cv2.IMREAD_GRAYSCALE)
    else:
        img = path_or_img
    if img is None:
        raise ValueError(f"Cannot decode evaluation image: {path_or_img}")
    img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    lb, r, dx, dy = letterbox(img3)
    x = lb[:, :, ::-1].astype(np.float32) / 255.0  # BGR->RGB
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    return x, img, r, dx, dy


@torch.no_grad()
def predict(net, x, conf=CONF, iou=IOU_NMS, max_det=MAX_DET, *, agnostic_nms=False):
    """Return boxes, max-class scores and source class IDs in letterbox coords."""
    out = net(x)
    # v8 DetectionModel eval forward returns (y, ...) with y=(preds, extra)
    if isinstance(out, (list, tuple)):
        y = out[0]
        if isinstance(y, (list, tuple)):
            y = y[0]
    else:
        y = out
    # y: (1, 4+nc, N) in xywh(0..1 cxcywh? actually xywh abs on letterbox grid /8..)
    pred = y[0]  # (4+nc, N)
    boxes = pred[:4].T  # N x 4 (cx, cy, w, h) letterbox pixels
    cls_scores = pred[4:].T  # N x nc
    scores, cls_id = cls_scores.max(1)
    keep = scores > conf
    boxes, scores, cls_id = boxes[keep], scores[keep], cls_id[keep]
    # cxcywh -> xyxy
    xy = torch.stack(
        [
            boxes[:, 0] - boxes[:, 2] / 2,
            boxes[:, 1] - boxes[:, 3] / 2,
            boxes[:, 0] + boxes[:, 2] / 2,
            boxes[:, 1] + boxes[:, 3] / 2,
        ],
        1,
    )
    # A single NMS group is equivalent to folding the argmax IDs before NMS.
    keep = nms(xy, scores, iou, max_det, None if agnostic_nms else cls_id)
    xy, scores, cls_id = xy[keep], scores[keep], cls_id[keep]
    return xy.cpu().numpy(), scores.cpu().numpy(), cls_id.cpu().numpy()


def nms(boxes, scores, iou_thr, max_det, cls_id=None):
    from torchvision.ops import nms as tv_nms

    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    if cls_id is not None:  # class-aware NMS via coordinate offset
        off = cls_id.float().unsqueeze(1) * 4096.0
        boxes = boxes + off
    keep = tv_nms(boxes, scores, iou_thr)
    return keep[:max_det]


def unletterbox(xy, r, dx, dy, orig_w, orig_h):
    if len(xy) == 0:
        return xy
    out = xy.copy().astype(np.float64)
    out[:, [0, 2]] = (out[:, [0, 2]] - dx) / r
    out[:, [1, 3]] = (out[:, [1, 3]] - dy) / r
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, orig_w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, orig_h)
    return out


# ---------------- COCO ground truth ----------------
def build_gt_coco(
    split="test",
    root=None,
    single_class=False,
    img_dir=None,
    lbl_dir=None,
    *,
    image_paths=None,
):
    """Build COCO-style GT.

    Default layout (NEU): {root}/{split}/images + {root}/{split}/labels.
    GC10 layout: pass img_dir=.../images/{split}, lbl_dir=.../labels/{split}.
    With image_paths, build GT for exactly those paths and return their stream order.
    """
    root = Path(root) if root else DATA_ROOT
    if img_dir is None:
        img_dir = root / split / "images"
    if lbl_dir is None:
        lbl_dir = root / split / "labels"
    img_dir, lbl_dir = Path(img_dir), Path(lbl_dir)
    gt = {
        "images": [],
        "annotations": [],
        "categories": (
            [{"id": 1, "name": "defect"}]
            if single_class
            else [{"id": i + 1, "name": n} for i, n in enumerate(CLS_NAMES)]
        ),
    }
    ann_id = 1
    img_files = (
        sorted(img_dir.glob("*.jpg"))
        if image_paths is None
        else [Path(p) for p in image_paths]
    )
    if image_paths is not None:
        if not img_files:
            raise ValueError("GT image selection is empty")
        if len({p.stem for p in img_files}) != len(img_files):
            raise ValueError("GT image selection contains duplicate image stems")
    # Preserve the legacy filename tie order in COCOeval, independent of the stream.
    for idx, p in enumerate(
        sorted(img_files) if image_paths is not None else img_files
    ):
        iid = idx + 1
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None and image_paths is not None:
            raise ValueError(f"Cannot decode selected image: {p}")
        h, w = im.shape[:2] if im is not None else (200, 200)
        gt["images"].append({"id": iid, "file_name": p.name, "width": w, "height": h})
        lbl = lbl_dir / (p.stem + ".txt")
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, cx, cy, bw, bh = map(float, parts)
                gt["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": iid,
                        "category_id": 1 if single_class else int(c) + 1,
                        "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h],
                        "area": bw * bh * w * h,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
    return gt, [p.stem for p in img_files]


def coco_eval(gt, dets_by_image, img_names, single_class=False):
    """dets_by_image: stem -> list of [x1,y1,x2,y2,score,cls]. Returns dict."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_id = {}
    for im in gt["images"]:
        gt_id[Path(im.get("file_name", "")).stem] = im["id"]
    missing = [n for n in img_names if n not in gt_id]
    if missing:
        raise KeyError(f"images not in GT: {missing[:5]}")
    used_ids = [gt_id[n] for n in img_names]
    dets = []
    for name, ds in dets_by_image.items():
        iid = gt_id[name]
        for x1, y1, x2, y2, s, c in ds:
            dets.append(
                {
                    "image_id": iid,
                    "category_id": 1 if single_class else int(c) + 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(s),
                }
            )
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    if not dets:
        return {"AP50": 0.0, "AP": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0}
    dt = coco.loadRes(dets)
    ev = COCOeval(coco, dt, "bbox")
    ev.params.imgIds = sorted(set(used_ids))
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {
        "AP": float(s[0]),
        "AP50": float(s[1]),
        "AP75": float(s[2]),
        "APs": float(s[3]),
        "APm": float(s[4]),
        "APl": float(s[5]),
        "AR100": float(s[8]),
    }


def save_dets(path: Path, dets_by_image):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dets_by_image))


def load_dets(path: Path):
    return json.loads(path.read_text())


def eval_image_stream(img_dir, limit, seed):
    """Shuffle a sorted JPG list before taking the evaluation prefix."""
    if limit < 0 or seed < 0:
        raise ValueError("--limit and --stream-seed must be non-negative")
    images = sorted(img_dir.glob("*.jpg"))
    if not images:
        raise ValueError(f"No JPG images found in {img_dir}")
    order = np.random.default_rng(seed).permutation(len(images))
    return [images[i] for i in (order[:limit] if limit else order)]


def file_identity(path):
    """Fingerprint an existing local input; never fall back to a model alias."""
    path = Path(path).expanduser().resolve(strict=True)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest, "size_bytes": path.stat().st_size}


def eval_weights_identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix != ".pt":
        raise ValueError("--weights must point to an existing local .pt file")
    return file_identity(path)


def new_eval_run(out_root, run_id=None):
    if run_id is None:
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"{now}-{uuid4().hex[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError(
            "--run-id must start with an alphanumeric and use only A-Z, 0-9, _ or -"
        )
    out_root = Path(out_root).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / run_id
    run_dir.mkdir(exist_ok=False)
    return run_dir


def save_eval_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=None if path.name.startswith("dets_") else 2)
        f.write("\n")


def eval_provenance(
    run_dir, weights, root, images, limit, stream_seed, device, scripts
):
    return {
        "schema_version": 1,
        "run_id": run_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "weights": weights,
        "code": {p.name: file_identity(p) for p in map(Path, scripts)},
        "software": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            **{
                pkg: version(pkg)
                for pkg in (
                    "numpy",
                    "torch",
                    "torchvision",
                    "ultralytics",
                    "pycocotools",
                )
            },
        },
        "device": device,
        "dataset_root": str(root.resolve()),
        "split": "test",
        "stream": {
            "selection": "sorted JPGs, NumPy default_rng permutation, then limit (0 = all)",
            "seed": stream_seed,
            "limit": limit,
            "n_images": len(images),
            "images": [p.relative_to(root).as_posix() for p in images],
        },
        "detector": {
            "image_size": IMGSZ,
            "confidence_threshold_exclusive": CONF,
            "nms_iou_threshold": IOU_NMS,
            "max_detections": MAX_DET,
            "nms_coordinates": "letterbox, before unletterbox/clipping",
        },
        "evaluation": {
            "metric": "pycocotools COCOeval bbox",
            "max_detections": [1, 10, 100],
            "gt_scope": "exact evaluation stream",
            "gt_file": "gt.json",
            "gt_id_order": "sorted filenames, independent of stream order",
        },
    }
