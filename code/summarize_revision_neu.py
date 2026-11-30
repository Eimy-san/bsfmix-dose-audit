"""Summarize paired, full-split NEU source evaluations without running inference.

Run directories and manifest IDs must be <arm>-s<training seed>. The evaluator's
stream.seed controls image ordering; it is not a training seed. Declare arm
and training_seed in the manifest, or provide --weight-map with independently
recorded run IDs and checkpoint SHA256 digests, e.g. {"baseline-s0": "<sha256>"}.
Checkpoint paths are provenance only: this script never opens model files.

All runs must have matching full-split artifacts and the same condition set:
clean plus the eight severity-2 shifts, or clean plus all severities 1-3.
The latter is only shown in the report when --full-grid is passed.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path, PurePosixPath


# eval_tta.py uses shift_suite.ALL_SHIFTS; keep the revision set fixed without
# importing the OpenCV/NumPy/PyTorch evaluation stack into this reader.
SHIFTS = (
    "brightness",
    "gamma",
    "contrast",
    "lowfreq_warp",
    "blur",
    "noise",
    "jpeg",
    "defocus",
)
CLEAN = ("clean", 0)
PRIMARY = (CLEAN, *((shift, 2) for shift in SHIFTS))
GRID = (CLEAN, *((shift, sev) for sev in (1, 2, 3) for shift in SHIFTS))
METRICS = ("AP50", "AP50:95")
CODE_FILES = (
    "eval_tta.py",
    "detector_io.py",
    "prepare_revision_data.py",
    "shift_suite.py",
)
HASH_SCHEME = "SHA256 of ordered split_inventory sample records (JSON sorted keys, compact, ASCII)"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def finite_float(value):
    result = float(value)
    require(math.isfinite(result), f"non-finite JSON number: {value}")
    return result


def read_json(path):
    try:
        require(
            path.is_file() and not path.is_symlink(), "expected a regular JSON file"
        )
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=finite_float,
            parse_float=finite_float,
        )
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def digest(value):
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(data).hexdigest()


def field(obj, key, kind):
    require(
        type(obj) is dict and key in obj and type(obj[key]) is kind,
        f"expected {key!r} ({kind.__name__})",
    )
    return obj[key]


def sha256(value, name):
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
        f"invalid {name}: expected lowercase SHA256",
    )
    return value


def identity(obj, name, minimum_size=1):
    path = field(obj, "path", str)
    size = field(obj, "size_bytes", int)
    require(bool(path) and size >= minimum_size, f"invalid {name} file identity")
    return {"path": path, "size_bytes": size, "sha256": sha256(obj.get("sha256"), name)}


def filename(value):
    return (
        isinstance(value, str)
        and value not in ("", ".", "..")
        and not any(c in value for c in ("/", "\\", "\x00"))
    )


def shape(value):
    return (
        type(value) is list
        and len(value) == 2
        and all(type(v) is int and v > 0 for v in value)
    )


def recorded_weights(manifest, arm, seed, expected_hash):
    weights = identity(field(manifest, "weights", dict), "weights")
    require(
        PurePosixPath(weights["path"]).suffix == ".pt", "expected a .pt weight identity"
    )
    if "arm" in manifest:
        require(
            field(manifest, "arm", str) == arm,
            "manifest arm does not match the requested arm",
        )
    # A top-level seed is a training declaration; stream.seed is deliberately ignored here.
    seed_keys = [name for name in ("training_seed", "seed") if name in manifest]
    for name in seed_keys:
        require(
            field(manifest, name, int) == seed,
            f"manifest {name} does not match the requested training seed",
        )
    if expected_hash is None:
        require(
            "arm" in manifest and seed_keys,
            "missing arm/training seed declaration; provide --weight-map",
        )
        origin = "manifest"
    else:
        require(
            weights["sha256"] == expected_hash,
            "weights SHA256 does not match --weight-map",
        )
        origin = "weight_map"
    return weights, origin


def read_stream(manifest, split):
    stream = field(manifest, "stream", dict)
    require(
        field(stream, "limit", int) == 0,
        "expected a full split (stream.limit must be 0)",
    )
    require(field(stream, "seed", int) >= 0, "invalid stream seed")
    require(
        field(stream, "hash_scheme", str) == HASH_SCHEME, "unknown stream hash scheme"
    )
    paths = field(stream, "images", list)
    require(
        paths
        and field(stream, "n_images", int) == len(paths)
        and all(isinstance(p, str) for p in paths),
        "invalid stream image count or paths",
    )
    inventory = field(manifest, "split_inventory", dict)
    records = field(inventory, "samples", list)
    inventory_hash = sha256(inventory.get("sha256"), "split inventory SHA256")
    require(digest(records) == inventory_hash, "split inventory SHA256 mismatch")
    by_path = {}
    stems = set()
    for record in records:
        img = identity(field(record, "image", dict), "inventory image")
        label = identity(
            field(record, "label", dict), "inventory label", minimum_size=0
        )
        name = PurePosixPath(img["path"]).name
        stem = PurePosixPath(name).stem
        require(
            filename(name)
            and img["path"] == f"{split}/images/{name}"
            and label["path"] == f"{split}/labels/{stem}.txt"
            and stem.casefold() not in stems,
            "invalid or duplicate inventory image/label pair",
        )
        require(
            shape(record.get("gray_shape_hw")), "invalid image shape in split inventory"
        )
        sha256(record.get("gray_sha256"), "inventory grayscale SHA256")
        by_path[img["path"]] = record
        stems.add(stem.casefold())
    require(
        len(paths) == len(by_path) and set(paths) == by_path.keys(),
        "ordered stream must cover the full split inventory exactly once",
    )
    ordered = [by_path[p] for p in paths]
    require(
        digest(ordered) == sha256(stream.get("sha256"), "stream SHA256"),
        "stream SHA256 mismatch",
    )
    frames = [
        [PurePosixPath(p).name, row["gray_shape_hw"], row["gray_sha256"]]
        for p, row in zip(paths, ordered)
    ]
    return stream, inventory_hash, frames


def is_number(value):
    # JSON floats were already checked for finiteness by read_json.
    return type(value) in (int, float)


def read_gt(run, evaluation, frames):
    require(
        field(evaluation, "gt_file", str) == "gt.json",
        "expected evaluation.gt_file=gt.json",
    )
    require(
        field(evaluation, "metric", str) == "pycocotools COCOeval bbox"
        and field(evaluation, "max_detections", list) == [1, 10, 100],
        "unexpected COCO scoring contract",
    )
    gt = read_json(run / "gt.json")
    names = field(evaluation, "categories", list)
    categories = [{"id": i, "name": name} for i, name in enumerate(names, 1)]
    require(
        names
        and all(isinstance(n, str) for n in names)
        and digest(field(gt, "categories", list)) == digest(categories),
        "GT categories mismatch",
    )
    expected = [
        {"id": i, "file_name": name, "width": w, "height": h}
        for i, (name, (h, w), _) in enumerate(sorted(frames), 1)
    ]
    require(
        digest(field(gt, "images", list)) == digest(expected),
        "GT images do not match the stream",
    )
    annotations = field(gt, "annotations", list)
    require(bool(annotations), "GT has no annotations; AP cannot be summarized")
    for i, row in enumerate(annotations, 1):
        bbox = field(row, "bbox", list)
        area = row.get("area")
        require(
            field(row, "id", int) == i
            and 1 <= field(row, "image_id", int) <= len(expected)
            and 1 <= field(row, "category_id", int) <= len(names)
            and field(row, "iscrowd", int) == 0
            and len(bbox) == 4
            and all(is_number(v) for v in bbox)
            and min(bbox[2:]) > 0
            and is_number(area)
            and area > 0,
            "invalid COCO GT annotation",
        )
    return digest(gt)


def condition_id(key):
    shift, severity = key
    return f"{shift}_s{severity}" if severity else shift


def read_conditions(run, manifest, stream, frames, full_grid):
    found = {}
    used_files = {"manifest.json", "gt.json", "complete.json"}
    for row in field(manifest, "conditions", list):
        require(field(row, "method", str) == "source", "non-source condition")
        key = (field(row, "shift", str), field(row, "severity", int))
        require(
            key in GRID and key not in found,
            f"unexpected or duplicate condition: {key}",
        )
        for role in ("inputs", "metrics", "detections"):
            name = field(row, role, str)
            require(
                filename(name) and name.endswith(".json") and name not in used_files,
                f"invalid or reused {role} filename in {condition_id(key)}: {name!r}",
            )
            used_files.add(name)
        found[key] = row
    missing = set(GRID if full_grid else PRIMARY) - found.keys()
    require(
        not missing,
        "missing conditions: " + ", ".join(map(condition_id, sorted(missing))),
    )
    require(
        set(found) in (set(PRIMARY), set(GRID)),
        "additional severities must form the full grid",
    )
    complete = read_json(run / "complete.json")
    require(
        field(complete, "status", str) == "complete"
        and field(complete, "n_conditions", int) == len(found),
        "invalid completion marker or condition count",
    )

    scores, hashes = {}, {}
    expected_frames = [r[:2] for r in frames]
    stems = {PurePosixPath(r[0]).stem for r in frames}
    for key, row in found.items():
        name = condition_id(key)
        inputs = read_json(run / row["inputs"])
        evidence = field(inputs, "frames", list)
        require(
            (field(inputs, "shift", str), field(inputs, "severity", int)) == key
            and inputs.get("stream_sha256") == stream["sha256"]
            and inputs.get("columns") == ["filename", "gray_shape_hw", "gray_sha256"],
            f"{name}: input condition/stream metadata mismatch",
        )
        require(
            all(type(r) is list and len(r) == 3 and shape(r[1]) for r in evidence)
            and [r[:2] for r in evidence] == expected_frames,
            f"{name}: input frames do not match the ordered stream",
        )
        for frame in evidence:
            sha256(frame[2], f"{name} frame SHA256")
        input_hash = sha256(inputs.get("sha256"), f"{name} input SHA256")
        require(digest(evidence) == input_hash, f"{name}: input SHA256 mismatch")
        require(
            key != CLEAN or evidence == frames,
            "clean input hashes do not match the split inventory",
        )

        metrics = read_json(run / row["metrics"])
        require(
            field(metrics, "n_images", int) == stream["n_images"]
            and metrics.get("stream_sha256") == stream["sha256"]
            and metrics.get("input_stream_sha256") == input_hash,
            f"{name}: metrics image count or stream/input SHA256 mismatch",
        )
        for metric in (*METRICS, "AP"):
            value = metrics.get(metric)
            require(
                is_number(value) and 0 <= value <= 1,
                f"{name}: missing, undefined or invalid {metric}",
            )
        require(metrics["AP"] == metrics["AP50:95"], f"{name}: AP alias mismatch")
        detections = read_json(run / row["detections"])
        require(
            type(detections) is dict
            and detections.keys() == stems
            and all(type(v) is list for v in detections.values()),
            f"{name}: incomplete detections for the stream",
        )
        scores[name] = {metric: metrics[metric] for metric in METRICS}
        hashes[name] = input_hash
    return scores, hashes


def load_run(root, arm, seed, split, weight_map, full_grid):
    run_id = f"{arm}-s{seed}"
    run = root / run_id
    try:
        require(
            run.is_dir() and not run.is_symlink(),
            "expected an independent run directory",
        )
        manifest = read_json(run / "manifest.json")
        require(
            field(manifest, "schema_version", int) == 1,
            "unsupported manifest schema version",
        )
        require(
            field(manifest, "run_id", str) == run_id, "run_id does not match directory"
        )
        require(field(manifest, "split", str) == split, f"expected split {split}")
        require(
            field(manifest, "protocol", str) == "neu_source_evaluation"
            and not (
                {"adaptation_parameters", "alignment_reference"} & manifest.keys()
            ),
            "expected source-only NEU evaluation",
        )
        weights, origin = recorded_weights(manifest, arm, seed, weight_map.get(run_id))
        stream, inventory_hash, frames = read_stream(manifest, split)
        evaluation = field(manifest, "evaluation", dict)
        gt_hash = read_gt(run, evaluation, frames)
        scores, input_hashes = read_conditions(run, manifest, stream, frames, full_grid)
        code = field(manifest, "code", dict)
        require(
            set(code) == set(CODE_FILES), "unexpected source evaluator code identities"
        )
        code_ids = {name: identity(code[name], name) for name in CODE_FILES}
        pairing = {
            "split_inventory_sha256": inventory_hash,
            "ordered_stream": stream,
            "gt_sha256": gt_hash,
            "condition_input_sha256": input_hashes,
            "corruption_seed": field(manifest, "corruption_seed", str),
            "detector": field(manifest, "detector", dict),
            "evaluation": evaluation,
            "evaluator_code": {
                name: {k: v for k, v in row.items() if k != "path"}
                for name, row in code_ids.items()
            },
        }
        return (
            scores,
            pairing,
            {
                "arm": arm,
                "training_seed": seed,
                "run_id": run_id,
                "weights": weights,
                "arm_seed_declared_by": origin,
                "manifest_sha256": digest(manifest),
                "software": field(manifest, "software", dict),
                "device": field(manifest, "device", str),
            },
        )
    except ValueError as exc:
        raise ValueError(f"{run_id}: {exc}") from exc


def describe(values):
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def worst(condition_scores):
    minimum = min(condition_scores.values())
    return {
        "value": minimum,
        "conditions": [k for k, v in condition_scores.items() if v == minimum],
    }


def summarize(root, arms, seeds, reference, split, weight_map, full_grid):
    runs = {f"{arm}-s{seed}" for arm in arms for seed in seeds}
    extra = weight_map.keys() - runs
    require(
        not extra, f"--weight-map has unexpected run IDs: {', '.join(sorted(extra))}"
    )
    shared = None
    weights_seen = {}
    report_keys = list(map(condition_id, GRID if full_grid else PRIMARY))
    corruptions = list(map(condition_id, PRIMARY[1:]))
    by_arm = {}
    for arm in arms:
        by_arm[arm] = []
        for seed in seeds:
            scores, pairing, record = load_run(
                root, arm, seed, split, weight_map, full_grid
            )
            run_id = record["run_id"]
            weight = record["weights"]
            prior = weights_seen.setdefault(
                weight["sha256"], (seed, run_id, weight["size_bytes"])
            )
            require(
                prior[0] == seed,
                f"{run_id}: checkpoint SHA256 reused across training seeds ({prior[1]})",
            )
            require(
                prior[2] == weight["size_bytes"],
                f"{run_id}: inconsistent byte size for checkpoint SHA256",
            )
            if shared is None:
                shared, first_id = pairing, run_id
            else:
                for key, value in pairing.items():
                    require(
                        digest(value) == digest(shared[key]),
                        f"{run_id}: {key} mismatch vs {first_id}",
                    )
            record["metrics"] = {}
            for metric in METRICS:
                cells = {key: scores[key][metric] for key in report_keys}
                severity2 = {key: cells[key] for key in corruptions}
                record["metrics"][metric] = {
                    "conditions": cells,
                    "severity2_mean": statistics.mean(severity2.values()),
                    "severity2_worst": worst(severity2),
                }
            by_arm[arm].append(record)

    output = {}
    for arm, records in by_arm.items():
        aggregate = {}
        for metric in METRICS:
            rows = [record["metrics"][metric] for record in records]
            refs = [record["metrics"][metric] for record in by_arm[reference]]
            cell_stats = {
                key: describe([r["conditions"][key] for r in rows])
                for key in report_keys
            }
            delta_rows = []
            for record, row, ref in zip(records, rows, refs):
                delta = {
                    "conditions": {
                        k: row["conditions"][k] - ref["conditions"][k]
                        for k in report_keys
                    },
                    "severity2_mean": row["severity2_mean"] - ref["severity2_mean"],
                    "severity2_worst_value": row["severity2_worst"]["value"]
                    - ref["severity2_worst"]["value"],
                }
                record.setdefault("paired_delta_vs_reference", {})[metric] = delta
                delta_rows.append(delta)
            aggregate[metric] = {
                "conditions": cell_stats,
                "severity2_mean": describe([r["severity2_mean"] for r in rows]),
                "severity2_worst_per_seed": describe(
                    [r["severity2_worst"]["value"] for r in rows]
                ),
                "severity2_worst_single_corruption_by_mean": worst(
                    {k: cell_stats[k]["mean"] for k in corruptions}
                ),
                "paired_delta_vs_reference": {
                    "conditions": {
                        k: describe([d["conditions"][k] for d in delta_rows])
                        for k in report_keys
                    },
                    "severity2_mean": describe(
                        [d["severity2_mean"] for d in delta_rows]
                    ),
                    "severity2_worst_value": describe(
                        [d["severity2_worst_value"] for d in delta_rows]
                    ),
                },
            }
        output[arm] = {"per_seed": records, "aggregate": aggregate}

    return {
        "schema_version": 1,
        "protocol": "neu_source_evaluation",
        "split": split,
        "root": str(root),
        "reference": reference,
        "training_seeds": seeds,
        "full_grid_included": full_grid,
        "reported_conditions": [
            {"id": condition_id(key), "shift": key[0], "severity": key[1]}
            for key in (GRID if full_grid else PRIMARY)
        ],
        "shared_provenance": shared,
        "arms": output,
        "notes": [
            "AP is on the 0-1 scale. Severity-2 mean weights the eight corruptions "
            "equally and excludes clean.",
            "Paired deltas are arm minus reference at the same training seed; "
            "worst-value delta subtracts the two minima, which may be different corruptions.",
            "Independent training seeds, not images or corruptions, are the units of "
            "replication. Sample SD uses n-1; null means fewer than two seeds.",
            "Small seed counts give noisy descriptive means and SDs on one fixed split. "
            "No significance, confidence intervals or generalization claims.",
            "Checks recorded weight identities and declarations, not checkpoint contents "
            "or training history. AP is read, not recomputed.",
            "Evaluator code and scoring configuration are matched; software versions and "
            "devices are recorded per run but are not required to match.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="parent of the <arm>-s<seed> directories",
    )
    parser.add_argument(
        "--arms", required=True, help="comma-separated unique arm names"
    )
    parser.add_argument(
        "--seeds",
        required=True,
        help="comma-separated unique nonnegative training seeds",
    )
    parser.add_argument("--reference", required=True, help="reference arm in --arms")
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument(
        "--weight-map",
        type=Path,
        help="JSON mapping run ID to expected checkpoint SHA256",
    )
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="also require and report all eight shifts at levels 1, 2, 3",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="new output JSON file (must not already exist)",
    )
    args = parser.parse_args(argv)
    try:
        arms = [s.strip() for s in args.arms.split(",")]
        require(
            len(set(arms)) == len(arms)
            and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a) for a in arms),
            "--arms must list unique ASCII run-name components",
        )
        require(args.reference in arms, "--reference must be in --arms")
        tokens = [s.strip() for s in args.seeds.split(",")]
        require(
            all(re.fullmatch(r"0|[1-9][0-9]*", s) for s in tokens)
            and len(set(tokens)) == len(tokens),
            "--seeds must list unique nonnegative integers (no leading zeros)",
        )
        seeds = [int(s) for s in tokens]
        weight_map = (
            {} if args.weight_map is None else read_json(args.weight_map.expanduser())
        )
        require(
            type(weight_map) is dict,
            "--weight-map must be a JSON object of run IDs to SHA256",
        )
        for run_id, value in weight_map.items():
            sha256(value, f"--weight-map entry {run_id!r}")
        root = args.root.expanduser().resolve(strict=True)
        require(root.is_dir(), "--root must be a directory")
        out = args.out.expanduser()
        require(out.suffix == ".json", "--out must name a .json file")
        report = summarize(
            root, arms, seeds, args.reference, args.split, weight_map, args.full_grid
        )
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with out.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
