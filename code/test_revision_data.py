"""Local CLI tests: .venv/bin/python -B -m unittest discover -s code -p test_revision_data.py."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import yaml

import prepare_revision_data as revision


SCRIPT = Path(revision.__file__).resolve()
BOX = "0 0.5 0.4 0.2 0.3\n"
OTHER_BOX = "1 0.6 0.4 0.2 0.3\n"


class RevisionDataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def make_dataset(self, name):
        root = self.root / name
        for split in revision.SPLITS:
            for role in ("images", "labels"):
                (root / revision.folder(name, split, role)).mkdir(parents=True)
        names = list(revision.NAMES[name])
        config = {
            "path": "/old-machine/data" if name == "neu" else "./dataset_yolo",
            **{
                split: revision.folder(name, split, "images")
                for split in revision.SPLITS
            },
            "nc": len(names),
            "names": names if name == "neu" else dict(enumerate(names)),
        }
        (root / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        return root

    def pair(self, root, split, stem, image, label=BOX):
        img = root / revision.folder(root.name, split, "images") / (stem + ".jpg")
        txt = root / revision.folder(root.name, split, "labels") / (stem + ".txt")
        if isinstance(image, int):
            Image.new("L", (12, 12), image).save(img, format="JPEG")
        else:
            img.write_bytes(image)
        txt.write_bytes(label if isinstance(label, bytes) else label.encode("utf-8"))
        return img, txt

    def run_cli(self, expected, *args, stdlib=False):
        flags = ["-B", "-S"] if stdlib else ["-B"]
        result = subprocess.run(
            [sys.executable, *flags, str(SCRIPT), *map(str, args)],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return json.loads(result.stdout) if result.stdout else result.stderr

    def snapshot(self, root):
        return {
            p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*")
            if p.is_file()
        }

    def test_audit_both_layouts_and_fully_covered_validation(self):
        neu, gc10 = self.make_dataset("neu"), self.make_dataset("gc10")
        image, _ = self.pair(neu, "train", "different_stem", 40)
        self.pair(neu, "val", "v", image.read_bytes(), " 0 5e-1 0.40 .20 0.300 \r\n")
        self.pair(neu, "test", "t", 50)
        for i, split in enumerate(revision.SPLITS):
            self.pair(gc10, split, f"gc{i}", 60 + i, "9 0.5 0.5 1 1\n")
        response = self.run_cli(1, "audit", "--neu-root", neu, "--gc10-root", gc10)
        nr, gr = response["datasets"]
        self.assertFalse(nr["compliant"])
        self.assertTrue(nr["val_fully_covered_by_train"])
        self.assertTrue(nr["train_val_same_sha256_set"])
        self.assertEqual(
            nr["overlap_unique_sha256"],
            {"train/val": 1, "train/test": 0, "val/test": 0},
        )
        (group,) = nr["duplicate_sha256_groups"]
        self.assertEqual(group["label_status"], "equivalent")
        self.assertNotEqual(
            group["members"][0]["label"]["sha256"],
            group["members"][1]["label"]["sha256"],
        )
        self.assertTrue(gr["compliant"])
        self.run_cli(0, "audit", "--dataset", "gc10", "--gc10-root", gc10)

    def test_read_only_audit_reports_bad_encodings_and_bad_labels(self):
        neu = self.make_dataset("neu")
        good, _ = self.pair(neu, "train", "valid", 34)
        self.pair(neu, "train", "truncated", good.read_bytes()[:-2], b"\xff")
        self.pair(neu, "train", "bad_jpeg", b"not an image", "0 0.5 NaN 0.2 0.3")
        _, bad_label = self.pair(neu, "train", "missing", 35)
        bad_label.unlink()
        self.pair(neu, "train", "outside", 36, "0 0.1 0.5 0.5 0.3")
        self.pair(neu, "val", "bad_class", 37, "6 0.5 0.4 0.2 0.3")
        self.pair(neu, "val", "bad_columns", 38, "0 0.5 0.4 0.2 0.3 0.7")
        self.pair(neu, "val", "zero_width", 39, "0 0.5 0.4 0 0.3")
        fake, _ = self.pair(neu, "test", "wrong_encoding", 40, "")
        Image.new("L", (12, 12)).save(fake, format="PNG")
        (neu / "test/labels/orphan.txt").write_bytes(b"\xff")
        before = self.snapshot(neu)
        (report,) = self.run_cli(1, "audit", "--dataset", "neu", "--neu-root", neu)[
            "datasets"
        ]
        issues = {(i["code"], i["path"]) for i in report["issues"]}
        for name in ("truncated", "bad_jpeg"):
            self.assertIn(("image_encoding", f"train/images/{name}.jpg"), issues)
        self.assertIn(("image_encoding", "test/images/wrong_encoding.jpg"), issues)
        self.assertIn(("missing_label", "train/labels/missing.txt"), issues)
        self.assertIn(("orphan_label", "test/labels/orphan.txt"), issues)
        for path in (
            "train/labels/truncated.txt",
            "train/labels/bad_jpeg.txt",
            "train/labels/outside.txt",
            "val/labels/bad_class.txt",
            "val/labels/bad_columns.txt",
            "val/labels/zero_width.txt",
            "test/labels/orphan.txt",
        ):
            self.assertIn(("label_encoding_or_syntax", path), issues)
        self.assertEqual(self.snapshot(neu), before)
        output = self.root / "invalid-stage"
        self.run_cli(
            1,
            "stage-neu",
            "--neu-root",
            neu,
            "--output",
            output,
            "--quarantine-conflicts",
        )
        self.assertFalse(output.exists())

    def test_stage_default_blocks_conflict_and_opt_in_preserves_test(self):
        neu = self.make_dataset("neu")
        train, _ = self.pair(neu, "train", "keep_train", 40)
        val, _ = self.pair(neu, "val", "keep_val", 50)
        test, _ = self.pair(neu, "test", "test", 60)
        self.pair(neu, "test", "test_same_content", test.read_bytes())
        self.pair(neu, "train", "val_duplicate", val.read_bytes())
        self.pair(neu, "train", "keep_train_b", train.read_bytes())
        self.pair(neu, "val", "test_duplicate", test.read_bytes())
        conflict, _ = self.pair(neu, "train", "conflicting_train", 70, BOX)
        self.pair(neu, "val", "conflicting_val", conflict.read_bytes(), OTHER_BOX)
        before = self.snapshot(neu)
        output = self.root / "new stage"
        args = ("stage-neu", "--neu-root", neu, "--output", output)
        blocked = self.run_cli(1, *args)
        self.assertFalse(output.exists())
        self.assertFalse(blocked["stage_created"])
        self.assertEqual(
            blocked["label_conflicts"][0]["sha256"],
            sha256(conflict.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            [m["boxes"][0][0] for m in blocked["label_conflicts"][0]["members"]], [0, 1]
        )
        self.assertNotEqual(
            *[m["label"]["sha256"] for m in blocked["label_conflicts"][0]["members"]]
        )
        created = self.run_cli(0, *args, "--quarantine-conflicts")
        self.assertEqual(created["staged_splits"], {"train": 1, "val": 1, "test": 2})
        manifest = json.loads((output / revision.MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["label_conflicts"], blocked["label_conflicts"])
        self.assertEqual(len(manifest["excluded_from_stage"]), 5)
        excluded = {r["image"]["path"]: r for r in manifest["excluded_from_stage"]}
        self.assertEqual(
            excluded["train/images/val_duplicate.jpg"]["retained_image_paths"],
            ["val/images/keep_val.jpg"],
        )
        self.assertEqual(
            excluded["train/images/keep_train_b.jpg"]["retained_image_paths"],
            ["train/images/keep_train.jpg"],
        )
        self.assertEqual(
            excluded["val/images/test_duplicate.jpg"]["reason"], "frozen_test_priority"
        )
        self.assertEqual(
            excluded["val/images/conflicting_val.jpg"]["reason"],
            "conflicting_labels_quarantined",
        )
        for row in manifest["kept"]:
            for role in ("image", "label"):
                record = row[role]
                p = record["path"]
                self.assertFalse(Path(p).is_absolute())
                self.assertEqual(
                    sha256((output / p).read_bytes()).hexdigest(), record["sha256"]
                )
                self.assertEqual(before[p], record["sha256"])
        self.assertEqual(self.snapshot(output / "test"), self.snapshot(neu / "test"))
        self.assertEqual(self.snapshot(neu), before)
        self.assertEqual(
            self.run_cli(
                0,
                "audit",
                "--dataset",
                "neu",
                "--neu-root",
                output,
            )["datasets"][0]["overlap_unique_sha256"],
            {"train/val": 0, "train/test": 0, "val/test": 0},
        )
        staged_snapshot = self.snapshot(output)
        self.run_cli(2, *args, "--quarantine-conflicts")
        self.assertEqual(self.snapshot(output), staged_snapshot)

    def test_conflicts_within_frozen_test_always_block(self):
        neu = self.make_dataset("neu")
        self.pair(neu, "train", "train", 40)
        self.pair(neu, "val", "val", 50)
        test, _ = self.pair(neu, "test", "test", 60)
        self.pair(neu, "test", "same", test.read_bytes(), OTHER_BOX)
        output = self.root / "stage"
        report = self.run_cli(
            1,
            "stage-neu",
            "--neu-root",
            neu,
            "--output",
            output,
            "--quarantine-conflicts",
        )
        self.assertIn("within frozen test", report["blockers"][0]["reason"])
        self.assertFalse(output.exists())

    def test_moved_stage_can_render_with_stdlib_and_rejects_tampering(self):
        neu = self.make_dataset("neu")
        for i, split in enumerate(revision.SPLITS):
            self.pair(neu, split, split, 90 + i, "" if split == "test" else BOX)
        output = self.root / "before relocation"
        self.run_cli(0, "stage-neu", "--neu-root", neu, "--output", output)
        portable_yaml = (output / "data.yaml").read_text(encoding="utf-8")
        self.assertNotIn("path", yaml.safe_load(portable_yaml))
        local_yaml = yaml.safe_load(
            (output / "data.local.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(local_yaml["path"], str(output))
        moved = output.rename(self.root / "after move : # stage")
        args = ("render-yaml", "--staging", moved, "--name")
        result = self.run_cli(0, *args, "remote.yaml", stdlib=True)
        self.assertEqual(result["verified_image_label_pairs"], 3)
        rendered = Path(result["yaml"])
        rendered_bytes = rendered.read_bytes()
        config = yaml.safe_load(rendered_bytes)
        self.assertEqual(config["path"], str(moved))
        for split in revision.SPLITS:
            self.assertTrue((Path(config["path"]) / config[split]).is_dir())
        self.run_cli(2, *args, "remote.yaml", stdlib=True)
        self.assertEqual(rendered.read_bytes(), rendered_bytes)
        extra = moved / "val/images/unlisted.jpg"
        extra.write_bytes(b"not in the manifest")
        self.assertIn(
            "membership differs", self.run_cli(2, *args, "extra.yaml", stdlib=True)
        )
        extra.unlink()
        (moved / "test/labels/test.txt").write_text(BOX, encoding="utf-8")
        self.assertIn(
            "no longer matches SHA256",
            self.run_cli(2, *args, "changed.yaml", stdlib=True),
        )
        self.assertFalse((moved / "extra.yaml").exists())
        self.assertFalse((moved / "changed.yaml").exists())

    def test_never_writes_into_source_or_reuses_dangling_output(self):
        neu = self.make_dataset("neu")
        before = self.snapshot(neu)
        self.assertIn(
            "outside",
            self.run_cli(
                2, "stage-neu", "--neu-root", neu, "--output", neu / "staging"
            ),
        )
        path = self.root / "occupied"
        target = self.root / "does not exist"
        path.symlink_to(target, target_is_directory=True)
        self.run_cli(2, "stage-neu", "--neu-root", neu, "--output", path)
        self.assertTrue(path.is_symlink())
        self.assertFalse(target.exists())
        self.assertEqual(self.snapshot(neu), before)


if __name__ == "__main__":
    unittest.main()
