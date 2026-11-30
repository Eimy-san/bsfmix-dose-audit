"""Read-only perceptual audit of staged NEU train/images vs val/images.

Run: .venv/bin/python -B code/audit_revision_near_duplicates.py
Add --output /path/to/new.json to save instead of printing to stdout.
Neither test, the split manifest/YAML, nor labels are needed or read.
Exit 0 means the audit completed, not that the split is leakage-free;
exit 2 means invalid arguments, input, or output.

A hash hit is a first-stage candidate; a hit on both gates is a review
candidate, not a confirmed near-duplicate or authorization to remove a sample.
The thresholds are screening defaults, not validated operating points. A
negative screen does not establish split independence, and a connected group
does not imply all of its images match. Review aligned originals, source
provenance, and annotations before making any separately authorized decision.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
DEFAULT_STAGE = DATA_ROOT / "neu_revision_v1"
SPLITS = ("train", "val")
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP"}
HASH_SIDE, LOW_BAND, PIXEL_SIDE = 32, 8, 96
HASH_BITS = LOW_BAND**2 - 1
DCT_ZERO_EPSILON = 1e-9
PIXEL_DENOMINATOR = 255 * PIXEL_SIDE**2
DEFAULT_HAMMING, DEFAULT_PIXEL_MAE = 12, Decimal("0.05")


def dct_basis():
    samples = np.arange(HASH_SIDE) + 0.5
    basis = np.cos((np.pi / HASH_SIDE) * np.arange(LOW_BAND)[:, None] * samples)
    basis *= np.sqrt(2 / HASH_SIDE)
    basis[0] /= np.sqrt(2)
    return basis


DCT = dct_basis()


@dataclass(frozen=True)
class Fingerprint:
    path: str
    sha256: str
    phash: int
    pixels: np.ndarray


def fingerprint(path, relative):
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        if (
            image.format != FORMATS[path.suffix.lower()]
            or getattr(image, "n_frames", 1) != 1
        ):
            raise ValueError("unexpected image format or frame count")
        gray = ImageOps.exif_transpose(image).convert("L")
        small = np.asarray(
            gray.resize((HASH_SIDE, HASH_SIDE), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
        pixels = np.asarray(
            gray.resize((PIXEL_SIDE, PIXEL_SIDE), Image.Resampling.LANCZOS),
            dtype=np.int16,
        )
    band = (DCT @ (small - small.mean()) @ DCT.T).ravel()[1:]
    # Treat roundoff around zero as zero before median thresholding.
    band[np.abs(band) < DCT_ZERO_EPSILON] = 0
    phash = 0
    for bit in band > np.median(band):
        phash = (phash << 1) | int(bit)
    return Fingerprint(relative, sha256(data).hexdigest(), phash, pixels)


def read_split(root, split):
    split_dir = root / split
    directory = split_dir / "images"
    if any(p.is_symlink() or not p.is_dir() for p in (split_dir, directory)):
        raise ValueError(f"expected a real directory: {split}/images")
    samples = []
    for path in sorted(directory.iterdir()):
        if path.name == ".DS_Store":
            continue
        relative = path.relative_to(root).as_posix()
        if (
            path.is_symlink()
            or not path.is_file()
            or path.suffix.lower() not in FORMATS
        ):
            raise ValueError(
                f"unsupported entry in audited image directory: {relative}"
            )
        try:
            samples.append(fingerprint(path, relative))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"cannot decode {relative}: {exc}") from exc
    if not samples:
        raise ValueError(f"no images found: {split}/images")
    return samples


def thresholds(hamming, pixel_mae):
    margin = Decimal("0.02")
    return {
        "stricter": (max(0, hamming - 4), max(Decimal(0), pixel_mae - margin)),
        "primary": (hamming, pixel_mae),
        "relaxed": (min(HASH_BITS, hamming + 4), min(Decimal(1), pixel_mae + margin)),
    }


def filename_prefix(path):
    prefix, _, suffix = Path(path).stem.rpartition("_")
    return prefix if prefix and suffix.isdigit() else "<unknown>"


def concentration(review_pairs):
    """Describe shared endpoints, not duplicate groups or transitive matches."""
    neighbors = defaultdict(set)
    families = Counter()
    for pair in review_pairs:
        t, v = pair["train"], pair["val"]
        neighbors[t].add(v)
        neighbors[v].add(t)
        families[filename_prefix(t), filename_prefix(v)] += 1
    components, seen = [], set()
    for start in sorted(neighbors):
        if start in seen:
            continue
        queue, seen_members = [start], {start}
        for node in queue:
            for other in neighbors[node] - seen_members:
                queue.append(other)
                seen_members.add(other)
        seen.update(seen_members)
        if len(queue) > 2:
            components.append(
                {
                    "pairs": sum(len(neighbors[node]) for node in queue) // 2,
                    "train": sorted(p for p in queue if p.startswith("train/")),
                    "val": sorted(p for p in queue if p.startswith("val/")),
                }
            )
    return {
        "shared_endpoint_components": sorted(
            components, key=lambda row: (-row["pairs"], row["train"][0], row["val"][0])
        ),
        "pairs_by_filename_prefix_not_label": [
            {"train_prefix": t, "val_prefix": v, "pairs": count}
            for (t, v), count in sorted(
                families.items(), key=lambda item: (-item[1], item[0])
            )
        ],
    }


def audit(root, hamming=DEFAULT_HAMMING, pixel_mae=DEFAULT_PIXEL_MAE):
    train, val = (read_split(root, split) for split in SPLITS)
    gates = thresholds(hamming, pixel_mae)
    totals = {
        name: {
            "max_hamming": h,
            "max_normalized_pixel_mae": float(p),
            "hash_candidates": 0,
            "review_candidates": 0,
        }
        for name, (h, p) in gates.items()
    }
    # Compare integer sums, preserving inclusive threshold semantics.
    limits = {name: int(p * PIXEL_DENOMINATOR) for name, (_, p) in gates.items()}
    candidates = []
    for t in train:
        for v in val:
            distance = (t.phash ^ v.phash).bit_count()
            if distance > gates["relaxed"][0]:
                continue
            abs_sum = int(np.abs(t.pixels - v.pixels).sum())
            passed_hash, passed_both = [], []
            for name, (h, _) in gates.items():
                if distance <= h:
                    totals[name]["hash_candidates"] += 1
                    passed_hash.append(name)
                    if abs_sum <= limits[name]:
                        totals[name]["review_candidates"] += 1
                        passed_both.append(name)
            candidates.append(
                {
                    "train": t.path,
                    "val": v.path,
                    "hamming_distance": distance,
                    "normalized_pixel_mae": abs_sum / PIXEL_DENOMINATOR,
                    "same_image_sha256": t.sha256 == v.sha256,
                    "passed_hash": passed_hash,
                    "passed_both": passed_both,
                }
            )
    candidates.sort(
        key=lambda pair: (
            not pair["passed_both"],
            pair["normalized_pixel_mae"],
            pair["hamming_distance"],
            pair["train"],
            pair["val"],
        )
    )
    primary = [pair for pair in candidates if "primary" in pair["passed_both"]]
    relaxed = [pair for pair in candidates if "relaxed" in pair["passed_both"]]
    return {
        "schema_version": 1,
        "stage": str(root),
        "scope": {
            "stage_image_dirs": [f"{s}/images" for s in SPLITS],
            "comparison": "train_vs_val_only",
            "test_read": False,
            "labels_read": False,
            "metadata_read": False,
        },
        "images_scanned": {"train": len(train), "val": len(val)},
        "cross_split_pairs": len(train) * len(val),
        "method": {
            "preprocess": "EXIF transpose, grayscale L, Lanczos resize to fixed squares",
            "phash": "orthonormal 2D DCT; discard DC; bit set iff AC coefficient > AC median",
            "hash_resize_side": HASH_SIDE,
            "dct_low_band_side": LOW_BAND,
            "hash_bits": HASH_BITS,
            "dct_zero_epsilon": DCT_ZERO_EPSILON,
            "pixel_metric": "mean absolute difference / 255, no intensity normalization",
            "pixel_resize_side": PIXEL_SIDE,
            "thresholds_inclusive": True,
            "sensitivity": "primary +/- 4 hash bits and +/- 0.02 nMAE, clamped to valid ranges",
        },
        "thresholds": totals,
        "candidate_pairs": candidates,
        "candidate_pairs_scope": "all relaxed hash hits; passed_both marks review candidates",
        "exact_sha256_cross_split_pairs": sum(
            pair["same_image_sha256"] for pair in primary
        ),
        "manually_confirmed_near_duplicates": None,
        "concentration": {
            "primary": concentration(primary),
            "relaxed": concentration(relaxed),
        },
        "interpretation": {
            "threshold_limits": [
                "The cutoffs are heuristic; the sensitivity probes do not estimate recall or precision.",
                "No pixel comparison for pairs outside the relaxed hash gate; zero hits is not evidence of an independent split.",
                "Resize and grayscale can erase small or color details; repetitive steel textures can collide.",
                "Crop, shift, rotation or intensity changes may hide true matches; no registration is performed.",
            ],
            "review_strategy": [
                "Review shared-endpoint components and dominant filename families first, not as transitive duplicate groups.",
                "For each candidate, compare original pixels and defect landmarks side by side and by manual alignment; check source strip, frame or crop provenance when available.",
                "Compare class and bounding boxes after alignment and record equivalent, conflicting or unresolved annotations; require corroboration before confirming shared content.",
                "Keep unresolved cases as candidates. Do not auto-filter, re-split, or use test data to select thresholds or make training decisions.",
            ],
        },
    }


def bounded_number(value, integer=False):
    try:
        number = int(value) if integer else Decimal(value)
    except (ValueError, InvalidOperation) as exc:
        raise argparse.ArgumentTypeError("expected a finite number") from exc
    upper = HASH_BITS if integer else 1
    if (not integer and not number.is_finite()) or not 0 <= number <= upper:
        raise argparse.ArgumentTypeError(f"expected a finite value in [0, {upper}]")
    return number


def output_path(value, root):
    path = Path(value)
    if path.suffix.lower() != ".json":
        raise ValueError("--output must name a new .json file (or '-' for stdout)")
    path = path.parent.resolve(strict=True) / path.name
    protected = tuple(base for base in (root, DATA_ROOT.resolve()) if base.exists())
    if any(parent.samefile(base) for parent in path.parents for base in protected):
        raise ValueError("--output must be outside the staging and project data trees")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--staging", type=Path, default=DEFAULT_STAGE, help="staged NEU root"
    )
    parser.add_argument(
        "--max-hamming",
        type=lambda value: bounded_number(value, integer=True),
        default=DEFAULT_HAMMING,
        help="inclusive primary hash cutoff (default: 12)",
    )
    parser.add_argument(
        "--max-pixel-mae",
        type=bounded_number,
        default=DEFAULT_PIXEL_MAE,
        help="inclusive primary normalized pixel MAE cutoff (default: 0.05)",
    )
    parser.add_argument(
        "--output", default="-", help="new .json file; '-' writes only to stdout"
    )
    args = parser.parse_args(argv)
    try:
        root = args.staging.resolve(strict=True)
        output = output_path(args.output, root) if args.output != "-" else None
        text = (
            json.dumps(
                audit(root, args.max_hamming, args.max_pixel_mae),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        if output is None:
            sys.stdout.write(text)
        else:
            with output.open("x", encoding="utf-8") as stream:
                stream.write(text)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"near-duplicate audit: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
