"""Export a local, non-commercial NEU source-train visibility review.

Share only the review directory (PNG and blank CSVs). Keep the separately
written blind key with a non-reviewer until scoring is locked.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
import hmac
from importlib.metadata import PackageNotFoundError, version
import io
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import calibrate_revision_rms as rms
from fmix_budget import BandBudget, RMSBudget
from prepare_revision_data import DEFAULTS, NAMES, decode_label, read_checked


LIMIT = 40
RANK_DOMAIN = "revision-visibility-attempt-v1"
TRACE_FIELDS = (
    "loader_generator_seed",
    "effective_batch",
    "num_workers",
    "drop_last",
    "sampler",
    "transform_classes",
    "albumentations_active",
    "source_ids_by_batch",
)
README = """NEU SOURCE-TRAIN VISIBILITY REVIEW - NON-COMMERCIAL USE ONLY

Open <case ID>/compare.png for the pixel-aligned comparison. Source is the
same pre-FMix replay input used for A and B, not the unprocessed dataset scan.
Only the source on the comparison sheet has numbered box outlines; untouched
source.png and individual A.png / B.png are provided. PNG samples use 8-bit RGB.

For each numbered source box, enter yes/no/uncertain for discernibility of
the same original defect and for boundary blur relative to the source. Enter
new defect-like artifact counts in image_scores.csv (0 if none). Use uncertain
when in doubt; do not infer visibility success when there are no source boxes.
Score all assigned views. They can be identical to the source or each other.

Review only this directory. Do not consult the blind key, RMS artifact or
source identifiers until scores have been locked. These are blank worksheets,
not reviewer evidence or a finding of preserved visibility.
"""


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key in RMS artifact")
    return obj


def load_inputs(staging, artifact):
    raw = artifact.read_bytes()
    obj = json.loads(raw, object_pairs_hook=unique_object)
    if (
        not isinstance(obj, dict)
        or type(obj.get("schema_version")) is not int
        or obj["schema_version"] != 1
    ):
        raise ValueError("expected a version 1 frozen RMS artifact")
    source_id, rows = rms.load_source(staging)
    if obj["source"]["split"] != "train" or obj["source_id"] != source_id:
        raise ValueError(
            "RMS artifact is not from the same verified NEU source-train staging"
        )

    seeds = obj["seeds"]
    split, proposal = seeds["split"], seeds["calibration_proposal"]
    if (
        any(type(value) is not int for value in seeds.values())
        or not 0 <= split < 2**32 - 1
        or not 0 <= proposal < 2**63
        or seeds != rms.run_seeds(split, proposal)
    ):
        raise ValueError("invalid frozen calibration/replay seeds")
    left, right = rms.partition_train(rows, split, obj["partition"]["replay_fraction"])
    replay = obj["replay"]
    members = replay["members"]
    if members != right or obj["calibration"]["members"] != left:
        raise ValueError(
            "frozen membership does not match the verified source-train partition"
        )
    if len({row["image"]["sha256"] for row in members}) != len(members):
        raise ValueError("duplicate image bytes in the frozen replay membership")
    if type(replay["ran"]) is not bool:
        raise ValueError("invalid frozen replay status")
    if replay["ran"] and any(
        field not in replay for field in (*TRACE_FIELDS, "diagnostics")
    ):
        raise ValueError("incomplete frozen replay trace")
    return obj, sha256(raw).hexdigest()


def replay_context(obj):
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from fmix import AugConfig, RMSBudget

    try:
        albumentations = version("albumentations")
    except PackageNotFoundError:
        albumentations = None
    software = dict(
        python=sys.version.split()[0],
        ultralytics=ultralytics.__version__,
        torch=str(torch.__version__),
        opencv=cv2.__version__,
        numpy=np.__version__,
        pillow=version("pillow"),
        albumentations=albumentations,
    )
    differences = [
        name for name, value in software.items() if value != obj["software"][name]
    ]
    if differences:
        raise ValueError("frozen runtime differs for: " + ", ".join(differences))
    device = torch.device(obj["device"]["batch"])
    if device.type == "cuda":
        if (
            device.index is None
            or not torch.cuda.is_available()
            or device.index >= torch.cuda.device_count()
            or os.environ.get("CUDA_VISIBLE_DEVICES")
            != obj["device"]["cuda_visible_devices"]
        ):
            raise ValueError("frozen CUDA device/visibility is unavailable")
    elif device == torch.device("mps"):
        if not torch.backends.mps.is_available():
            raise ValueError("frozen MPS device is unavailable")
    elif device != torch.device("cpu"):
        raise ValueError("expected a frozen CPU, MPS or indexed CUDA device")
    if obj["device"]["fmix_compute"] != (
        "cpu" if device.type == "mps" else str(device)
    ):
        raise ValueError("frozen FMix compute device differs")
    threads = obj["device"]["torch_cpu_threads"]
    if type(threads) is not int or threads < 1:
        raise ValueError("invalid frozen CPU thread count")
    torch.set_num_threads(threads)

    recipe = obj["recipe"]
    size, batch = recipe["imgsz"], recipe["batch"]
    if (
        type(size) is not int
        or size < rms.STRIDE
        or size % rms.STRIDE
        or type(batch) is not int
        or batch < 2
    ):
        raise ValueError("invalid frozen image size or batch size")
    if any(type(recipe[name]) not in (int, float) for name in rms.RECIPE_AUG):
        raise ValueError("invalid frozen augmentation recipe")
    context = rms.make_train_context(SimpleNamespace(imgsz=size, batch=batch), device)
    preprocessing = obj["preprocessing"]
    if (
        preprocessing["stride"] != rms.STRIDE
        or preprocessing["channels"] != 3
        or preprocessing["settings"]
        != {name: getattr(context.args, name) for name in rms.DATA_SETTINGS}
    ):
        raise ValueError("frozen train preprocessing settings differ")
    diagnostics = obj["replay"].get("diagnostics", {}) if obj["replay"]["ran"] else {}
    proposals = AugConfig(
        mode="soft-visible",
        seed=obj["seeds"]["replay_proposal"],
        **{name: recipe[name] for name in rms.RECIPE_AUG},
    )
    values = obj["budget"]
    if (
        not isinstance(values, dict)
        or values.get("schema") != 2
        or set(values.get("bands", {})) != set(rms.BANDS)
    ):
        raise ValueError("expected a schema-2 conditional RMS budget (low/high bands)")
    bands = {}
    for band in rms.BANDS:
        spec = values["bands"][band]
        if not isinstance(spec, dict) or set(spec) != {"edges", "buckets", "marginal"}:
            raise ValueError(f"invalid {band} band budget structure")
        bands[band] = BandBudget(
            edges=tuple(spec["edges"]),
            buckets=tuple(tuple(b) for b in spec["buckets"]),
            marginal=tuple(spec["marginal"]),
        )
    matched = replace(
        proposals,
        mode="soft-matched",
        rms_budget=RMSBudget(bands["low"], bands["high"], obj["source_id"]),
        budget_seed=obj["seeds"]["replay_budget_draw"],
        budget_tolerance=diagnostics.get("tolerance", proposals.budget_tolerance),
        budget_max_scale=diagnostics.get("max_scale", proposals.budget_max_scale),
        budget_steps=diagnostics.get("bisection_steps", proposals.budget_steps),
    )
    return context, proposals, matched


def attempt_rank(band, digest):
    return sha256(f"{RANK_DOMAIN}:{band}:{digest}".encode("ascii")).hexdigest()


@dataclass(frozen=True, order=True)
class Candidate:
    rank: str
    source_id: str
    band: str


class Shortlist:
    """Keep at most LIMIT actual pairs per band; choose before encoding images."""

    def __init__(self):
        self.bands = {band: [] for band in rms.BANDS}
        self.seen_paths = set()
        self.seen_digests = set()
        self.counts = dict.fromkeys(rms.BANDS, 0)

    def offer(self, band, row):
        if band not in self.bands:
            raise ValueError("unexpected replay band")
        source_id, digest = row["image"]["path"], row["image"]["sha256"]
        if source_id in self.seen_paths or digest in self.seen_digests:
            raise ValueError("duplicate source attempt in replay")
        self.seen_paths.add(source_id)
        self.seen_digests.add(digest)
        self.counts[band] += 1
        item = Candidate(attempt_rank(band, digest), source_id, band)
        items = self.bands[band]
        if len(items) == LIMIT and item >= items[-1]:
            return item, None
        items.append(item)
        items.sort()
        return item, items.pop() if len(items) > LIMIT else None


def pixel_box(xywh, width, height):
    """Inclusive left/top, exclusive right/bottom, clipped for rounding error."""
    cx, cy, bw, bh = xywh
    if not all(math.isfinite(v) for v in xywh) or not (
        0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1
    ):
        raise ValueError("invalid normalized source box")
    left, top, right, bottom = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    if min(left, top) < -1e-5 or max(right, bottom) > 1 + 1e-5:
        raise ValueError("source box extends outside image")
    x0, y0 = max(0, math.floor(left * width)), max(0, math.floor(top * height))
    x1, y1 = (
        min(width, math.ceil(right * width)),
        min(height, math.ceil(bottom * height)),
    )
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("source box has no in-bounds pixel support")
    return x0, y0, x1, y1


def box_record(rect, width, height, category):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    return dict(
        xyxy_px=list(rect),
        width_px=w,
        height_px=h,
        short_side_px=min(w, h),
        area_px=w * h,
        area_fraction=w * h / (width * height),
        class_id=category,
    )


def replay_boxes(batch, n, width, height):
    result = [[] for _ in range(n)]
    for i, category, xywh in zip(
        batch["batch_idx"].detach().cpu().reshape(-1).tolist(),
        batch["cls"].detach().cpu().reshape(-1).tolist(),
        batch["bboxes"].detach().cpu().tolist(),
        strict=True,
    ):
        if not (
            int(i) == i
            and 0 <= i < n
            and int(category) == category
            and 0 <= category < len(NAMES["neu"])
        ):
            raise ValueError("invalid source-train batch box index or class")
        result[int(i)].append(
            box_record(pixel_box(xywh, width, height), width, height, int(category))
        )
    return result


def has_ring(rect, others, w, h):
    # BoxContrast omits whole strips when any other box intersects. Its scores
    # are packed in box order with unscorable boxes omitted, not zero-filled.
    x0, y0, x1, y1 = rect
    dx, dy = max(1, math.ceil((x1 - x0) / 4)), max(1, math.ceil((y1 - y0) / 4))
    l, t, r, b = max(0, x0 - dx), max(0, y0 - dy), min(w, x1 + dx), min(h, y1 + dy)
    strips = ((l, t, r, y0), (l, y1, r, b), (l, y0, x0, y1), (x1, y0, r, y1))
    return any(
        left < right
        and top < bottom
        and not any(
            left < ox1 and ox0 < right and top < oy1 and oy0 < bottom
            for ox0, oy0, ox1, oy1 in others
        )
        for left, top, right, bottom in strips
    )


def source_contrast(boxes, scores, blind, width, height):
    rects = [box["xyxy_px"] for box in boxes]
    scorable = [
        has_ring(rect, rects[:i] + rects[i + 1 :], width, height)
        for i, rect in enumerate(rects)
    ]
    if sum(scorable) != len(scores) or (False in scorable) != blind:
        raise RuntimeError("cannot align gate source contrast to replay boxes")
    scores = iter(scores)
    return [
        dict(box, box_id=str(i), source_contrast_rms=next(scores) if ok else None)
        for i, (box, ok) in enumerate(zip(boxes, scorable, strict=True), 1)
    ]


def apply_pair(img, batch, visible, matched):
    import torch
    import fmix

    gate = []
    constrain = fmix.constrain_delta

    def trace_gate(x, delta, boxes, floor):
        scale = constrain(x, delta, boxes, floor)
        scores = defaultdict(list)
        for i, score in zip(
            boxes.rows.tolist(), boxes.score2(x).sqrt().tolist(), strict=True
        ):
            scores[i].append(score)
        gate.extend(
            zip(
                scale.tolist(),
                boxes.blind.tolist(),
                (scores[i] for i in range(len(x))),
                strict=True,
            )
        )
        return scale

    # Read the exact gate decision instead of inferring it from rounded images
    # or RMS; a retained proposal can have zero RMS. Both operators are unchanged.
    with patch.object(fmix, "constrain_delta", trace_gate):
        vis, _, _ = visible.apply(img, batch)
    mat, _, _ = matched.apply(img, batch)
    p, q = visible.schedule.plan, matched.schedule.plan
    if p.noise_seed != q.noise_seed or any(
        not torch.equal(getattr(p, name), getattr(q, name))
        for name in ("selected", "donor", "high", "radius", "uniform")
    ):
        raise RuntimeError("replay arms disagreed on the candidate proposal")
    ids = p.selected.tolist() if len(img) > 1 else []
    expected = [(i, "high" if p.high[i] else "low") for i in ids]
    va, ma = visible.last_attempts, matched.last_attempts
    if (
        len(gate) != len(ids)
        or any([(a.index, a.band) for a in arm] != expected for arm in (va, ma))
        or any(not 0 <= int(p.donor[i]) < len(img) or int(p.donor[i]) == i for i in ids)
    ):
        raise RuntimeError(
            "replay attempts or donors diverged from the shared proposal"
        )
    return vis, mat, list(zip(va, ma, gate, strict=True)), p


def raw_boxes(staging, row):
    from PIL import Image

    with Image.open(io.BytesIO(read_checked(staging, row["image"]))) as raw:
        w, h = raw.size
    labels = decode_label(read_checked(staging, row["label"]), len(NAMES["neu"]))
    return dict(
        width_px=w,
        height_px=h,
        boxes=[
            box_record(pixel_box(xywh, w, h), w, h, category)
            for category, *xywh in labels
        ],
    )


def save_case(root, case_id, source, view_a, view_b, boxes):
    from PIL import Image, ImageDraw
    import torch

    folder = root / case_id
    folder.mkdir()
    images = []
    for name, tensor in (("source", source), ("A", view_a), ("B", view_b)):
        if not bool((tensor.isfinite() & (tensor >= 0) & (tensor <= 1)).all()):
            raise ValueError("replay image has nonfinite or out-of-range pixels")
        rgb = (tensor.detach().cpu().float() * 255).round().to(torch.uint8)
        im = Image.fromarray(rgb.permute(1, 2, 0).contiguous().numpy())
        im.save(folder / f"{name}.png")
        images.append(im)
    w, h = images[0].size
    notes = images[0].copy()
    draw = ImageDraw.Draw(notes)
    for box in boxes:
        x0, y0, x1, y1 = box["xyxy_px"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffde74")
        draw.text(
            (min(x0, max(0, w - 13)), min(y0, max(0, h - 11))),
            box["box_id"],
            fill="#ffde74",
            stroke_fill="black",
            stroke_width=1,
        )
    gap, pad, header = 12, 12, 42
    sheet = Image.new("RGB", (3 * w + 2 * gap + 2 * pad, h + header + pad), "#171c1c")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 6), case_id, fill="white")
    for j, (label, im) in enumerate(
        zip(("SOURCE", "A", "B"), (notes, *images[1:]), strict=True)
    ):
        x = pad + j * (w + gap)
        draw.text((x, 25), label, fill="#ffde74")
        sheet.paste(im, (x, header))
    sheet.save(folder / "compare.png")
    return {
        name: sha256((folder / name).read_bytes()).hexdigest()
        for name in ("source.png", "A.png", "B.png", "compare.png")
    }


def export_replay(staging, obj, artifact_sha, work):
    from fmix import BatchAugment, BatchSchedule

    class RecordPlan(BatchSchedule):
        def draw(self, n):
            self.plan = super().draw(n)
            return self.plan

    context, proposal_cfg, matched_cfg = replay_context(obj)
    visible, matched = BatchAugment(proposal_cfg), BatchAugment(matched_cfg)
    for aug in (visible, matched):
        aug.schedule = RecordPlan(aug.cfg)
    replay = obj["replay"]
    members = replay["members"]
    rows = {row["image"]["path"]: row for row in members}
    root, pack = work / "replay", work / "review"
    rms.scratch_train(staging, root, members)
    pack.mkdir()
    shortlist, kept, seen, trace = Shortlist(), {}, set(), {}
    secret = secrets.token_bytes(32)
    for batch_no, (source, batch) in enumerate(
        rms.train_batches(context, root, obj["seeds"]["replay_loader"], members, trace)
    ):
        ids = trace["source_ids_by_batch"][-1]
        if (
            len(ids) != len(source)
            or len(ids) != len(set(ids))
            or any(path not in rows or path in seen for path in ids)
        ):
            raise ValueError("unexpected or duplicate source in replay batch")
        seen.update(ids)
        if replay["ran"] and (
            batch_no >= len(replay["source_ids_by_batch"])
            or ids != replay["source_ids_by_batch"][batch_no]
        ):
            raise ValueError("replay batch order differs from the frozen artifact")
        vis, mat, pairs, plan = apply_pair(source, batch, visible, matched)
        pending = {}
        for va, ma, gate in pairs:
            item, evicted = shortlist.offer(va.band, rows[ids[va.index]])
            if evicted is not None:
                pending.pop(evicted, None)
                if evicted in kept:
                    shutil.rmtree(pack / kept.pop(evicted)["case_id"])
            if item in shortlist.bands[va.band]:
                pending[item] = (va, ma, gate)
        h, w = source.shape[-2:]
        labels = replay_boxes(batch, len(source), w, h) if pending else []
        for item, (va, ma, (scale, blind, scores)) in pending.items():
            swap = (
                hmac.digest(secret, b"arm:" + item.source_id.encode(), "sha256")[0] & 1
            )
            case_id = (
                "case-"
                + hmac.new(
                    secret, b"id:" + item.source_id.encode(), "sha256"
                ).hexdigest()[:24]
            )
            i = va.index
            boxes = source_contrast(labels[i], scores, blind, w, h)
            row, donor = rows[item.source_id], rows[ids[int(plan.donor[i])]]
            kept[item] = {
                "case_id": case_id,
                "rank": item.rank,
                "band": item.band,
                "A": "soft-matched" if swap else "soft-visible",
                "B": "soft-visible" if swap else "soft-matched",
                "source": row,
                "donor": donor,
                "replay_batch_index": batch_no,
                "source_batch_slot": i,
                "donor_batch_slot": int(plan.donor[i]),
                "low_radius": float(plan.radius[i]) if item.band == "low" else None,
                "staged_source": raw_boxes(staging, row),
                "aligned_source": dict(width_px=w, height_px=h, boxes=boxes),
                "soft_visible": dict(
                    rms=va.rms,
                    scale=scale,
                    ring_unscorable=blind,
                    decision={0.0: "rejected", 0.5: "attenuated", 1.0: "retained"}[
                        scale
                    ],
                ),
                "soft_matched": dict(rms=ma.rms, target=ma.target, cap=ma.cap),
                "png_sha256": save_case(
                    pack,
                    case_id,
                    source[i],
                    mat[i] if swap else vis[i],
                    vis[i] if swap else mat[i],
                    boxes,
                ),
            }
        # Do not hold image batches through the next loader/FFT allocation.
        del source, batch, vis, mat

    if seen != rows.keys():
        raise ValueError("replay did not consume the frozen train membership")
    if replay["ran"]:
        if any(replay[field] != trace.get(field) for field in TRACE_FIELDS):
            raise ValueError("live loader trace differs from frozen replay trace")
        for mode in ("soft-visible", "soft-matched"):
            expected = replay["diagnostics"]["modes"][mode]
            if any(shortlist.counts[band] != expected[band]["n"] for band in rms.BANDS):
                raise ValueError("attempt counts differ from frozen replay trace")
    if not kept:
        raise ValueError("no pair attempts in the frozen replay subset")

    cases = sorted(kept.values(), key=lambda case: case["case_id"])
    write_worksheets(pack, cases)
    key = dict(
        schema_version=1,
        scope="local non-commercial NEU source-train only",
        rms_artifact_sha256=artifact_sha,
        staging_manifest_sha256=obj["source_id"],
        seeds=obj["seeds"],
        frozen_loader_trace_checked=replay["ran"],
        rank_rule=f"SHA256({RANK_DOMAIN}:<band>:<staged image SHA256>), ascending; ties by source path",
        cap_per_band=LIMIT,
        attempts_by_band=shortlist.counts,
        selected_by_band={band: len(items) for band, items in shortlist.bands.items()},
        feasibility_only=any(n < LIMIT for n in shortlist.counts.values()),
        coordinates="integer [x0,y0,x1,y1), relative to each named raster; no raw-to-replay box ID mapping",
        contrast="aligned pre-FMix source only: BoxContrast RMS around the sampled ring mean; null if unscorable",
        cases=cases,
    )
    return pack, key


def write_worksheets(pack, cases):
    (pack / "README.txt").write_text(README, encoding="ascii")
    with (
        (pack / "box_scores.csv").open("x", newline="", encoding="ascii") as box_file,
        (pack / "image_scores.csv").open(
            "x", newline="", encoding="ascii"
        ) as image_file,
    ):
        boxes, images = csv.writer(box_file), csv.writer(image_file)
        boxes.writerow(
            (
                "case_id",
                "view",
                "box_id",
                "same_defect_yes_no_uncertain",
                "boundary_blur_yes_no_uncertain",
            )
        )
        images.writerow(("case_id", "view", "new_defect_like_artifact_count"))
        for case in cases:
            for view in ("A", "B"):
                images.writerow((case["case_id"], view, ""))
                for box in case["aligned_source"]["boxes"]:
                    boxes.writerow((case["case_id"], view, box["box_id"], "", ""))


def fresh_path(path):
    if not path.name or path.name == "..":
        raise ValueError("output must name a new path")
    path = path.parent.resolve() / path.name
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    return path


def publish(pack, key, output, key_path):
    output.mkdir(mode=0o700)
    try:
        shutil.copytree(pack, output, dirs_exist_ok=True)
        rms.write_new_json(key_path, key)
    except BaseException:
        shutil.rmtree(output)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--staging", required=True, type=Path, help="verified NEU staging"
    )
    parser.add_argument(
        "--rms-artifact", required=True, type=Path, help="frozen calibration JSON"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new review directory"
    )
    parser.add_argument(
        "--blind-key",
        required=True,
        type=Path,
        help="new private JSON outside review and staging",
    )
    parser.add_argument(
        "--non-commercial",
        required=True,
        action="store_true",
        help="confirm non-commercial use only",
    )
    args = parser.parse_args(argv)
    try:
        if any(key in os.environ for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE")):
            raise ValueError("run directly, not under torchrun/DDP")
        staging = args.staging.resolve(strict=True)
        artifact = args.rms_artifact.resolve(strict=True)
        if not artifact.is_file():
            raise ValueError("RMS artifact must be a local regular file")
        output, key_path = fresh_path(args.output), fresh_path(args.blind_key)
        if output == key_path or output in key_path.parents:
            raise ValueError("blind key must be outside the review directory")
        for data in (staging, *(p.resolve() for p in DEFAULTS.values())):
            if any(data == p or data in p.parents for p in (output, key_path)):
                raise ValueError(
                    "review and key must be outside staging and original data trees"
                )
        for path in (output, key_path):
            if not path.parent.is_dir():
                raise ValueError(
                    f"output parent must be an existing directory: {path.parent}"
                )
        obj, digest = load_inputs(staging, artifact)
        with TemporaryDirectory(prefix="revision-visibility-") as temporary:
            work = Path(temporary).resolve()
            with patch.dict(
                os.environ,
                dict(
                    YOLO_OFFLINE="true",
                    YOLO_AUTOINSTALL="false",
                    WANDB_MODE="disabled",
                    NO_ALBUMENTATIONS_UPDATE="1",
                    YOLO_CONFIG_DIR=str(work / "yolo-config"),
                    MPLCONFIGDIR=str(work / "mpl-config"),
                ),
            ):
                pack, key = export_replay(staging, obj, digest, work)
            publish(pack, key, output, key_path)
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        FloatingPointError,
        KeyError,
        AttributeError,
        TypeError,
        OverflowError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Review: {output}\nPrivate key (do not share with reviewers): {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
