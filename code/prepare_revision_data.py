"""Audit the local NEU-DET and GC10-DET YOLO trees; stage NEU for new runs.

Use the project Python (Pillow and PyYAML are needed for audit/stage only).
Exit codes: 0 success, 1 noncompliant data or blocked stage, 2 usage/I/O error.
Audit compares raw image bytes, not visually similar or re-encoded images.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import re
import sys
import warnings


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
DEFAULTS = {
    "neu": DATA_ROOT / "neu_det_yolo",
    "gc10": DATA_ROOT / "gc10_yolo/dataset_yolo",
}
NAMES = {
    "neu": (
        "crazing",
        "inclusion",
        "patches",
        "pitted_surface",
        "rolled-in_scale",
        "scratches",
    ),
    "gc10": (
        "punching_hole",
        "welding_line",
        "crescent_gap",
        "water_spot",
        "oil_spot",
        "silk_spot",
        "inclusion",
        "rolled_pit",
        "crease",
        "waist_folding",
    ),
}
SPLITS = ("train", "val", "test")
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP"}
SIDECARS = {".DS_Store"}
HEX_SHA = re.compile(r"[0-9a-f]{64}")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
# Six-decimal source labels round both the center and the size independently.
EDGE_EPS = Decimal("0.000002")
MANIFEST = "manifest.json"


def folder(dataset, split, role):
    return f"{split}/{role}" if dataset == "neu" else f"{role}/{split}"


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Content:
    path: str
    sha256: str
    bytes: int

    @classmethod
    def from_bytes(cls, path, data):
        return cls(path, sha(data), len(data))

    def record(self, path=None):
        return {
            "path": self.path if path is None else path,
            "sha256": self.sha256,
            "bytes": self.bytes,
        }


@dataclass
class Sample:
    split: str
    image: Content
    label: Content | None = None
    boxes: tuple | None = None
    encoding: str | None = None

    def evidence(self):
        return {
            "split": self.split,
            "image": self.image.record(),
            "label": self.label.record() if self.label else None,
        }


def decode_label(data, nc):
    text = data.decode("utf-8", errors="strict")
    boxes = []
    for line_no, line in enumerate(text.split("\n"), 1):
        fields = line.split()
        if not fields:
            continue  # An explicitly present empty label denotes a background image.
        try:
            if not line.isascii() or len(fields) != 5:
                raise ValueError("expected five ASCII fields (class cx cy w h)")
            if not re.fullmatch(r"[0-9]+", fields[0]) or int(fields[0]) >= nc:
                raise ValueError(f"class id must be an integer in [0, {nc - 1}]")
            if not all(NUMBER.fullmatch(x) for x in fields[1:]):
                raise ValueError("coordinates must be finite decimal numbers")
            cx, cy, w, h = (Decimal(x) for x in fields[1:])
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("centers must be in [0, 1] and dimensions in (0, 1]")
            for center, size in ((cx, w), (cy, h)):
                if center - size / 2 < -EDGE_EPS or center + size / 2 > 1 + EDGE_EPS:
                    raise ValueError(
                        f"box extends outside the image (edge tolerance {EDGE_EPS})"
                    )
            boxes.append((int(fields[0]), cx, cy, w, h))
        except (ValueError, InvalidOperation) as exc:
            raise ValueError(f"line {line_no}: {exc}") from exc
    # Compare numeric multisets: order, line endings and decimal spelling are irrelevant.
    return tuple(sorted(boxes))


def check_image(image_module, data, suffix):
    with warnings.catch_warnings():
        warnings.simplefilter("error", image_module.DecompressionBombWarning)
        with image_module.open(io.BytesIO(data)) as image:
            encoding = image.format
            if encoding != FORMATS[suffix]:
                raise ValueError(
                    f"suffix {suffix} expects {FORMATS[suffix]}, found {encoding}"
                )
            if min(image.size) < 10 or getattr(image, "n_frames", 1) != 1:
                raise ValueError(
                    "expected a single image with both dimensions >= 10 px"
                )
            image.verify()
        if encoding == "JPEG" and not data.endswith(b"\xff\xd9"):
            raise ValueError(
                "JPEG missing terminal EOI; training loader could rewrite it"
            )
        with image_module.open(io.BytesIO(data)) as image:
            image.load()  # Header/structure verification alone does not decode JPEG pixels.
    return encoding


def on_disk(root, relative):
    path = root
    for part in PurePosixPath(relative).parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"symlink is not supported: {path.relative_to(root)}")
    return path


def regular_bytes(root, relative):
    path = on_disk(root, relative)
    if not path.is_file():
        raise ValueError(f"not a regular file: {relative}")
    return path.read_bytes()


def children(root, relative):
    path = on_disk(root, relative)
    if not path.is_dir():
        raise ValueError(f"expected a directory: {relative}")
    return sorted(path.iterdir(), key=lambda p: p.name)


def plain_filename(name):
    return bool(
        name
        and name not in {".", ".."}
        and not name.startswith(".")
        and not any(c in name for c in '/\\:*?"<>|')
        and not any(ord(c) < 32 for c in name)
    )


@dataclass
class Audit:
    dataset: str
    root: Path
    issues: list = field(default_factory=list)
    ignored: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    groups: dict = field(default_factory=lambda: defaultdict(list))
    yaml: Content | None = None

    def issue(self, code, path, message):
        self.issues.append({"code": code, "path": path, "message": str(message)})

    def scan(self, split, role, suffixes):
        relative = folder(self.dataset, split, role)
        try:
            paths = children(self.root, relative)
        except (OSError, ValueError) as exc:
            self.issue("split_directory", relative, exc)
            return []
        files = []
        names = set()
        for path in paths:
            rel = f"{relative}/{path.name}"
            if path.is_symlink() or not path.is_file():
                self.issue(
                    "unexpected_entry",
                    rel,
                    "expected a flat directory of regular files",
                )
            elif path.name in SIDECARS:
                self.ignored.append(rel)
            elif not plain_filename(path.name) or path.suffix.lower() not in suffixes:
                self.issue(
                    "unexpected_entry", rel, "unsupported filename or file extension"
                )
            else:
                key = path.name.casefold()
                if key in names:
                    self.issue("filename_collision", rel, "case-folded path collides")
                names.add(key)
                files.append(path)
        return files

    def read_yaml(self, yaml_module):
        try:
            data = regular_bytes(self.root, "data.yaml")
            self.yaml = Content.from_bytes("data.yaml", data)
            cfg = yaml_module.safe_load(data.decode("utf-8", errors="strict"))
            if not isinstance(cfg, dict):
                raise ValueError("expected a dataset YAML mapping")
            if "path" in cfg and (
                not isinstance(cfg["path"], str) or not cfg["path"].strip()
            ):
                raise ValueError(
                    "expected a dataset path string (not used for local resolution)"
                )
            for split in SPLITS:
                if cfg.get(split) != folder(self.dataset, split, "images"):
                    raise ValueError(f"unexpected {split} image directory in data.yaml")
            expected = list(NAMES[self.dataset])
            names = cfg.get("names")
            if isinstance(names, dict):
                if any(type(key) is not int for key in names) or set(names) != set(
                    range(len(expected))
                ):
                    raise ValueError(
                        "class mapping keys must be consecutive integer IDs starting at 0"
                    )
                names = [names[i] for i in range(len(expected))]
            if (
                type(cfg.get("nc")) is not int
                or cfg["nc"] != len(expected)
                or names != expected
            ):
                raise ValueError(
                    f"unexpected class count or ID/name order for {self.dataset}"
                )
        except (OSError, ValueError, yaml_module.YAMLError) as exc:
            self.issue("dataset_yaml", "data.yaml", exc)

    def read_split(self, split, image_module):
        images = self.scan(split, "images", FORMATS)
        labels = self.scan(split, "labels", {".txt"})
        image_dir, label_dir = (
            folder(self.dataset, split, r) for r in ("images", "labels")
        )
        if not images:
            self.issue("empty_split", image_dir, "no supported images")
        stems = Counter(p.stem.casefold() for p in images)
        expected_labels = {p.stem + ".txt" for p in images}
        annotations = {}
        for path in labels:
            rel = f"{label_dir}/{path.name}"
            if path.name not in expected_labels:
                self.issue(
                    "orphan_label", rel, "no image matching this exact .txt filename"
                )
            try:
                data = regular_bytes(self.root, rel)
                label = Content.from_bytes(rel, data)
            except (OSError, ValueError) as exc:
                self.issue("label_read", rel, exc)
                continue
            try:
                boxes = decode_label(data, len(NAMES[self.dataset]))
            except ValueError as exc:
                self.issue("label_encoding_or_syntax", rel, exc)
                boxes = None
            annotations[path.name] = (label, boxes)
        label_names = {p.name for p in labels}
        for path in images:
            rel = f"{image_dir}/{path.name}"
            if stems[path.stem.casefold()] > 1:
                self.issue(
                    "image_stem_collision",
                    rel,
                    "multiple images would share one label stem",
                )
            label_name = path.stem + ".txt"
            if label_name not in label_names:
                self.issue(
                    "missing_label", f"{label_dir}/{label_name}", f"required by {rel}"
                )
            try:
                data = regular_bytes(self.root, rel)
            except (OSError, ValueError) as exc:
                self.issue("image_read", rel, exc)
                continue
            label, boxes = annotations.get(label_name, (None, None))
            sample = Sample(split, Content.from_bytes(rel, data), label, boxes)
            self.samples.append(sample)
            self.groups[sample.image.sha256].append(sample)
            try:
                sample.encoding = check_image(image_module, data, path.suffix.lower())
            except (
                OSError,
                ValueError,
                SyntaxError,
                image_module.DecompressionBombError,
                image_module.DecompressionBombWarning,
            ) as exc:
                self.issue("image_encoding", rel, exc)

    def report(self):
        duplicate_groups = []
        for digest, members in sorted(self.groups.items()):
            if len(members) > 1:
                boxes = [s.boxes for s in members if s.boxes is not None]
                conflict = len(set(boxes)) > 1
                duplicate_groups.append(
                    {
                        "sha256": digest,
                        "cross_split": len({s.split for s in members}) > 1,
                        "label_status": (
                            "conflict"
                            if conflict
                            else "unverifiable"
                            if len(boxes) != len(members)
                            else "equivalent"
                        ),
                        "members": [s.evidence() for s in members],
                    }
                )
        hashes = {
            split: {s.image.sha256 for s in self.samples if s.split == split}
            for split in SPLITS
        }
        pairs = {
            f"{a}/{b}": len(hashes[a] & hashes[b]) for a, b in combinations(SPLITS, 2)
        }
        covered = bool(hashes["val"]) and hashes["val"] <= hashes["train"]
        notes = []
        if covered:
            notes.append(
                "Every readable val image SHA256 is present in train; the source split is noncompliant."
            )
        conflicts = sum(g["label_status"] == "conflict" for g in duplicate_groups)
        return {
            "dataset": self.dataset,
            "compliant": not (self.issues or any(pairs.values()) or conflicts),
            "splits": {
                split: {
                    "images_hashed": sum(s.split == split for s in self.samples),
                    "images_decoded": sum(
                        s.split == split and s.encoding is not None
                        for s in self.samples
                    ),
                    "unique_image_sha256": len(hashes[split]),
                }
                for split in SPLITS
            },
            "overlap_unique_sha256": pairs,
            "train_val_same_sha256_set": covered and hashes["train"] == hashes["val"],
            "val_fully_covered_by_train": covered,
            "duplicate_sha256_groups": duplicate_groups,
            "label_conflict_groups": conflicts,
            "issues": self.issues,
            "ignored_sidecars": self.ignored,
            "notes": notes,
        }


def audit_dataset(dataset, root):
    try:
        from PIL import Image
        import yaml
    except ImportError as exc:
        raise ValueError(
            "audit/stage require locally installed Pillow and PyYAML (use .venv/bin/python)"
        ) from exc
    audit = Audit(dataset, root.resolve())
    audit.read_yaml(yaml)
    for split in SPLITS:
        audit.read_split(split, Image)
    return audit


def stage_selection(audit, quarantine_conflicts):
    """Keep test untouched, prefer validation, and never guess conflicting labels."""
    kept, excluded, blockers = [], [], []
    for digest, members in sorted(audit.groups.items()):
        test = [s for s in members if s.split == "test"]
        conflict = len({s.boxes for s in members}) > 1
        if conflict and (not quarantine_conflicts or len({s.boxes for s in test}) > 1):
            blockers.append(
                {
                    "sha256": digest,
                    "reason": (
                        "conflicting labels within frozen test"
                        if len({s.boxes for s in test}) > 1
                        else "conflicting labels; review audit and opt in to quarantining non-test members"
                    ),
                }
            )
            continue
        if conflict:
            selected, reason = test, "conflicting_labels_quarantined"
        elif test:
            selected, reason = test, "frozen_test_priority"
        else:
            selected = [min(members, key=lambda s: (s.split != "val", s.image.path))]
            reason = "equivalent_duplicate_val_then_lexical_priority"
        kept.extend(selected)
        for sample in members:
            if sample not in selected:
                excluded.append(
                    {
                        **sample.evidence(),
                        "reason": reason,
                        "retained_image_paths": [s.image.path for s in selected],
                    }
                )
    if not blockers:
        for split in SPLITS:
            if not any(s.split == split for s in kept):
                blockers.append(
                    {
                        "split": split,
                        "reason": "stage would have no images in this split",
                    }
                )
    return sorted(kept, key=lambda s: s.image.path), excluded, blockers


def stage_conflicts(audit, report):
    return [
        {
            **group,
            "members": [
                {
                    **sample.evidence(),
                    "boxes": [
                        [row[0], *(str(x) for x in row[1:])] for row in sample.boxes
                    ]
                    if sample.boxes is not None
                    else None,
                }
                for sample in audit.groups[group["sha256"]]
            ],
        }
        for group in report["duplicate_sha256_groups"]
        if group["label_status"] == "conflict"
    ]


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def yaml_bytes(root=None):
    lines = (
        [f"path: {json.dumps(str(root), ensure_ascii=False)}"]
        if root is not None
        else ["# Portable template. Use render-yaml to bind an absolute dataset path."]
    )
    lines.extend(f"{split}: {folder('neu', split, 'images')}" for split in SPLITS)
    lines.extend((f"nc: {len(NAMES['neu'])}", f"names: {json.dumps(NAMES['neu'])}"))
    return ("\n".join(lines) + "\n").encode("utf-8")


def new_file(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def read_checked(root, record):
    data = regular_bytes(root, record["path"])
    if len(data) != record["bytes"] or sha(data) != record["sha256"]:
        raise ValueError(f"content no longer matches SHA256/size: {record['path']}")
    return data


def stage_destination(output, source):
    # Resolve the parent, but leave the final component intact so mkdir refuses even a dangling link.
    if not output.name or output.name == "..":
        raise ValueError("stage output must name a new directory")
    output = output.parent.resolve(strict=True) / output.name
    if any(
        p == output or p in output.parents
        for p in (source, *(p.resolve() for p in DEFAULTS.values()))
    ):
        raise ValueError("stage output must be outside the original dataset trees")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"stage output already exists: {output}")
    return output


def write_stage(audit, report, output, kept, excluded, conflicts, quarantine_conflicts):
    output.mkdir(exist_ok=False)
    try:
        for split in SPLITS:
            (output / split).mkdir()
            for role in ("images", "labels"):
                (output / folder("neu", split, role)).mkdir()
        read_checked(audit.root, audit.yaml.record())
        # Recheck excluded files too: their hashes are part of the frozen provenance.
        for row in excluded:
            for role in ("image", "label"):
                read_checked(audit.root, row[role])
        rows = []
        for sample in kept:
            row = {
                "split": sample.split,
                "encoding": sample.encoding,
                "box_count": len(sample.boxes),
            }
            for role, content in (("image", sample.image), ("label", sample.label)):
                data = read_checked(audit.root, content.record())
                new_file(output / content.path, data)
                row[role] = content.record()
            rows.append(
                row
            )  # Kept files have identical source/staging relative paths and bytes.
        manifest = {
            "schema_version": 1,
            "dataset": "neu",
            "hash_algorithm": "sha256",
            "source_data_yaml": audit.yaml.record(),
            "source_splits": report["splits"],
            "source_overlap_unique_sha256": report["overlap_unique_sha256"],
            "names": list(NAMES["neu"]),
            "split_paths": {split: folder("neu", split, "images") for split in SPLITS},
            "policy": {
                "placement": "Keep every original test member and its bytes; never promote any test image. "
                "For equivalent non-test duplicates keep val over train, then lexical path.",
                "conflicts": "Block by default; explicit quarantine removes all non-test members of "
                "a conflicting group. Conflicting labels within test always block.",
                "quarantine_conflicts": quarantine_conflicts,
            },
            "kept": rows,
            "excluded_from_stage": excluded,
            "label_conflicts": conflicts,
            "ignored_source_sidecars": audit.ignored,
        }
        new_file(output / "data.yaml", yaml_bytes())
        new_file(output / "data.local.yaml", yaml_bytes(output))
        # The manifest is the completion marker. Do not reuse a partially written output directory.
        new_file(output / MANIFEST, json_bytes(manifest))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"stage incomplete at {output}; choose a new output directory: {exc}"
        ) from exc


def manifest_record(root, record, directory):
    if not isinstance(record, dict):
        raise ValueError(f"invalid record in {directory}")
    rel, digest, size = record.get("path"), record.get("sha256"), record.get("bytes")
    if not isinstance(rel, str) or rel.count("/") != directory.count("/") + 1:
        raise ValueError(f"invalid relative path in {directory}: {rel!r}")
    path = PurePosixPath(rel)
    if (
        path.parent.as_posix() != directory
        or rel != path.as_posix()
        or not plain_filename(path.name)
    ):
        raise ValueError(f"invalid relative path in {directory}: {rel!r}")
    if (
        not isinstance(digest, str)
        or not HEX_SHA.fullmatch(digest)
        or type(size) is not int
        or size < 0
    ):
        raise ValueError(f"invalid SHA256 or size for {rel}")
    read_checked(root, record)
    return path.name, digest


def verify_stage(root):
    manifest = json.loads(regular_bytes(root, MANIFEST))
    if not isinstance(manifest, dict) or (
        manifest.get("schema_version"),
        manifest.get("dataset"),
        manifest.get("hash_algorithm"),
        manifest.get("names"),
        manifest.get("split_paths"),
    ) != (
        1,
        "neu",
        "sha256",
        list(NAMES["neu"]),
        {s: folder("neu", s, "images") for s in SPLITS},
    ):
        raise ValueError(
            "expected a version 1 NEU staging manifest with the fixed class IDs and paths"
        )
    if regular_bytes(root, "data.yaml") != yaml_bytes():
        raise ValueError("portable data.yaml does not match the manifest schema")
    rows = manifest.get("kept")
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest has no staged image/label pairs")
    names, hashes = defaultdict(set), defaultdict(set)
    seen_paths = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("split") not in SPLITS:
            raise ValueError("invalid staged split record")
        split = row["split"]
        idr, ldr = (folder("neu", split, role) for role in ("images", "labels"))
        im, digest = manifest_record(root, row.get("image"), idr)
        label, _ = manifest_record(root, row.get("label"), ldr)
        if Path(im).suffix.lower() not in FORMATS or label != Path(im).stem + ".txt":
            raise ValueError(f"invalid YOLO image/label pair: {im}, {label}")
        for directory, name in ((idr, im), (ldr, label)):
            key = (directory, name.casefold())
            if key in seen_paths:
                raise ValueError(f"duplicate manifest path: {directory}/{name}")
            seen_paths.add(key)
            names[directory].add(name)
        hashes[split].add(digest)
    for split in SPLITS:
        if not hashes[split]:
            raise ValueError(f"empty staged split: {split}")
        for role in ("images", "labels"):
            relative = folder("neu", split, role)
            actual = {
                p.name for p in children(root, relative) if p.name not in SIDECARS
            }
            if actual != names[relative]:
                raise ValueError(f"membership differs from manifest: {relative}")
    for a, b in combinations(SPLITS, 2):
        if hashes[a] & hashes[b]:
            raise ValueError(f"cross-split SHA256 overlap in staging: {a}/{b}")
    return len(rows)


def cli(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    audit_cmd = sub.add_parser(
        "audit", help="print a read-only JSON integrity/duplicate report"
    )
    audit_cmd.add_argument("--dataset", choices=("neu", "gc10", "both"), default="both")
    for name, path in DEFAULTS.items():
        audit_cmd.add_argument(
            f"--{name}-root",
            type=Path,
            default=path,
            help=f"dataset root with data.yaml, defaults to {path.name}",
        )
    stage_cmd = sub.add_parser(
        "stage-neu", help="copy a leak-free NEU view; never change source files"
    )
    stage_cmd.add_argument("--neu-root", type=Path, default=DEFAULTS["neu"])
    stage_cmd.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new directory with an existing parent",
    )
    stage_cmd.add_argument(
        "--quarantine-conflicts",
        action="store_true",
        help="explicitly exclude non-test members with conflicting labels; leave an audit trail",
    )
    render_cmd = sub.add_parser(
        "render-yaml", help="verify a moved staging tree and emit an absolute-path YAML"
    )
    render_cmd.add_argument("--staging", type=Path, required=True)
    render_cmd.add_argument(
        "--name",
        default="data.rendered.yaml",
        help="new .yaml basename inside staging; existing files are never replaced",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            names = DEFAULTS if args.dataset == "both" else (args.dataset,)
            reports = [
                audit_dataset(name, getattr(args, f"{name}_root")).report()
                for name in names
            ]
            print(json.dumps({"datasets": reports}, indent=2))
            return int(not all(report["compliant"] for report in reports))
        if args.command == "stage-neu":
            output = stage_destination(args.output, args.neu_root.resolve())
            audit = audit_dataset("neu", args.neu_root)
            report = audit.report()
            conflicts = stage_conflicts(audit, report)
            if audit.issues:
                blockers = [
                    {
                        "reason": "source has image, label, or layout errors; staging refused"
                    }
                ]
            else:
                kept, excluded, blockers = stage_selection(
                    audit, args.quarantine_conflicts
                )
            if blockers:
                print(
                    json.dumps(
                        {
                            "stage_created": False,
                            "blockers": blockers,
                            "source_audit": report,
                            "label_conflicts": conflicts,
                        },
                        indent=2,
                    )
                )
                return 1
            write_stage(
                audit,
                report,
                output,
                kept,
                excluded,
                conflicts,
                args.quarantine_conflicts,
            )
            print(
                json.dumps(
                    {
                        "stage_created": True,
                        "staging": str(output),
                        "training_yaml": str(output / "data.local.yaml"),
                        "manifest": str(output / MANIFEST),
                        "staged_splits": {
                            s: sum(x.split == s for x in kept) for s in SPLITS
                        },
                        "excluded_from_stage": excluded,
                        "label_conflicts": conflicts,
                    },
                    indent=2,
                )
            )
            return 0
        if not plain_filename(args.name) or not args.name.endswith(".yaml"):
            raise ValueError(
                "--name must be a new .yaml basename in the staging directory"
            )
        root = args.staging.resolve(strict=True)
        output = root / args.name
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"YAML output already exists: {output}")
        count = verify_stage(root)
        new_file(output, yaml_bytes(root))
        print(json.dumps({"yaml": str(output), "verified_image_label_pairs": count}))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(cli())
