"""Convert official NEU-DET (VOC XML) to Ultralytics YOLO format.

Official split: per class, images 1-240 -> train, 241-300 -> test.
A 10% stratified validation split is carved out of the train images.

Usage:
    python code/data_prep.py [--src data/neu_kaggle/NEU-DET] [--out data/neu_det_yolo]
"""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def _txt(node, tag: str) -> str:
    v = node.findtext(tag)
    assert v is not None
    return v


def parse_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    assert size is not None, xml_path
    w = int(_txt(size, "width"))
    h = int(_txt(size, "height"))
    boxes = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        b = obj.find("bndbox")
        assert b is not None, xml_path
        xmin = max(0, float(_txt(b, "xmin")))
        ymin = max(0, float(_txt(b, "ymin")))
        xmax = min(w, float(_txt(b, "xmax")))
        ymax = min(h, float(_txt(b, "ymax")))
        bw, bh = xmax - xmin, ymax - ymin
        if bw <= 1 or bh <= 1:
            continue
        cx, cy = (xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h
        boxes.append((CLASS_TO_ID[name], cx, cy, bw / w, bh / h))
    return boxes


def collect(src: Path, split: str):
    """Return list of (image_path, boxes) for a split dir with per-class subfolders."""
    items = []
    for cls in CLASSES:
        img_dir = src / split / "images" / cls
        ann_dir = src / split / "annotations"
        for img in sorted(img_dir.glob("*.jpg")):
            stem = img.stem
            xml = ann_dir / f"{stem}.xml"
            if not xml.exists():
                xml = src / split / "annotations" / cls / f"{stem}.xml"
            boxes = parse_voc(xml) if xml.exists() else []
            items.append((img, boxes))
    return items


def write_split(items, out_dir: Path, name: str, rng=None, val_frac=0.0):
    d_img = out_dir / name / "images"
    d_lbl = out_dir / name / "labels"
    d_img.mkdir(parents=True, exist_ok=True)
    d_lbl.mkdir(parents=True, exist_ok=True)
    for img, boxes in items:
        if rng is not None and rng.random() < val_frac:
            split = "val"
        else:
            split = name
        shutil.copy(img, d_img / img.name)
        lbl = d_lbl / (img.stem + ".txt")
        if split == name:
            lines = ["%d %.6f %.6f %.6f %.6f" % b for b in boxes]
            lbl.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/neu_kaggle/NEU-DET")
    ap.add_argument("--out", default="data/neu_det_yolo")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    rng = random.Random(args.seed)

    train_items = collect(src, "train")
    test_items = collect(src, "validation")

    # stratified val split by class prefix
    def cls_of(p: Path):
        stem = p.stem
        for c in CLASSES:
            if stem.startswith(c):
                return c
        return "unknown"

    by_cls = {}
    for it in train_items:
        by_cls.setdefault(cls_of(it[0]), []).append(it)
    train, val = [], []
    for c, items in sorted(by_cls.items()):
        items.sort(key=lambda x: x[0].stem)
        n_val = max(1, round(len(items) * args.val_frac))
        val_ids = set(rng.sample(range(len(items)), n_val))
        for i, it in enumerate(items):
            (val if i in val_ids else train).append(it)

    write_split(train, out, "train")
    write_split(val, out, "val")
    write_split(test_items, out, "test")

    (out / "data.yaml").write_text(
        "path: %s\ntrain: train/images\nval: val/images\ntest: test/images\n"
        "nc: 6\nnames: %s\n" % (out.resolve(), str(CLASSES).replace("'", ""))
    )

    n_train_box = sum(len(b) for _, b in train)
    n_test_box = sum(len(b) for _, b in test_items)
    print(
        f"train {len(train)} imgs / {n_train_box} boxes; "
        f"val {len(val)}; test {len(test_items)} imgs / {n_test_box} boxes"
    )


if __name__ == "__main__":
    main()
