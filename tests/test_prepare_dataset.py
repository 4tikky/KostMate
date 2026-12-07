import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.preparation_groups import assign_groups, assign_splits, moderately_balance
from scripts.prepare_dataset import approval_digest, deduplicate_exact, prepare, promote, validate_yolo
from scripts.common import read_yaml


class PreparationTest(unittest.TestCase):
    def test_balancing_preserves_minority_groups_and_is_reproducible(self):
        rows = []
        for i in range(20):
            classes = [("major",)] + ([("minor",)] if i < 4 else [])
            rows.append(dict(group=f"group{i}", mapped=classes, augmented=i == 19))
        chosen = moderately_balance(rows, cap=8, seed=26)
        self.assertEqual(len(chosen), 8)
        self.assertEqual(sum(("minor",) in row["mapped"] for row in chosen), 4)
        assignments = assign_splits(chosen, 26)
        self.assertEqual(assignments, assign_splits(chosen, 26))
        self.assertEqual({assignments[f"group{i}"] for i in range(4)}, {"train", "val", "test"})

    def test_groups_reuse_prior_report_and_join_video_augmentation_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.csv"
            prior.write_text("group_id,dataset,split,image,sha256\n1,other,test,x.png,x\n1,d,train,scene_frame_001.png,a\n")
            inputs = [("d", "scene_frame_001.png", "a", 0),
                      ("d", "scene_frame_002_aug1_jpg.rf.abc.png", "b", 2**64 - 1),
                      ("other", "x.png", "x", 0x5555555555555555)]
            records = [dict(dataset=source, image=image, path=Path(image), split="train",
                            sha256=digest, dhash=dh, mirror=dh) for source, image, digest, dh in inputs]
            groups, count = assign_groups(records, {"near_threshold": 0}, prior)
            self.assertEqual(count, 2)
            self.assertEqual(len(groups), 1)
            self.assertTrue(records[1]["augmented"])
            self.assertIn("capture_session", records[0]["group_reasons"])

    def test_near_matches_stay_grouped_and_exact_conflicts_are_flagged(self):
        inputs = [("a.png", "exact", 0), ("b.png", "exact", 0), ("near.png", "other", 1)]
        rows = [dict(dataset="demo", image=name, path=Path(name), split="train",
                     sha256=sha, dhash=dh, mirror=dh, mapped=[("apple", .5, .5, .2, .2)])
                for name, sha, dh in inputs]
        groups, _ = assign_groups(rows, {"near_threshold": 1})
        self.assertEqual(len(groups), 1)
        excluded = {}
        self.assertEqual([row["image"] for row in deduplicate_exact(rows, excluded)],
                         ["a.png", "near.png"])
        self.assertEqual(excluded["demo", "b.png"], "exact_duplicate")
        rows[1]["mapped"] = [("banana", .5, .5, .2, .2)]
        excluded = {}
        self.assertEqual([row["image"] for row in deduplicate_exact(rows, excluded)], ["near.png"])
        self.assertEqual(set(excluded.values()), {"conflicting_exact_duplicate_labels"})

    def test_prepare_rejects_pending_review_and_validates_approved_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            dataset = raw / "demo"
            (dataset / "train/images").mkdir(parents=True)
            (dataset / "train/labels").mkdir(parents=True)
            (dataset / "data.yaml").write_text("names: [apples, bottle, bananas]\n")
            for i in range(14):
                photo = Image.new("RGB", (32, 32))
                draw = ImageDraw.Draw(photo)
                for j in range(8):
                    y = j * 4
                    shade = 32 * ((i + j * 3) % 7)
                    draw.rectangle((j * 3, y, j * 3 + 3 + i, y + 2), fill=(shade, 255 - shade, shade))
                photo.save(dataset / f"train/images/example{i}.png")
                text = "0 .5 .5 .25 .25\n1 .25 .25 .125 .125\n"
                if i < 6:
                    text += "2 .7 .7 .2 .2\n"
                (dataset / f"train/labels/example{i}.txt").write_text(text)
            config = dict(candidates={"food": {"apple": 14, "banana": 6}},
                          seed=26, near_threshold=0, moderate_group_cap=8,
                          min_mvp_groups=3, min_mvp_eval_groups=3)
            pending = root / "pending"
            result = prepare(raw, pending, ["demo"], config)
            self.assertTrue(all(row["images"] == 0 for row in result))
            self.assertFalse((pending / "candidates").exists())
            config["mappings"] = {"demo": {
                "apples": {"decision": "include", "target": "apple", "evidence": "fixture inventory"},
                "bottle": {"decision": "exclude", "evidence": "reviewed non-target"},
                "bananas": {"decision": "include", "target": "banana", "evidence": "fixture inventory"},
            }}
            config["source_coverage"] = {"demo": {"classes": ["apple", "banana"], "evidence": "fixture"}}
            config["image_review"] = {"demo": {"train/images/example13.png": {"exclude": True}}}
            run = root / "run"
            prepare(raw, run, ["demo"], config)
            candidate = run / "candidates/full"
            records = validate_yolo(candidate)
            self.assertEqual(len(records), 13)
            self.assertEqual(read_yaml(candidate / "data.yaml")["names"], ["apple", "banana"])
            self.assertEqual({row["split"] for row in records}, {"train", "val", "test"})
            self.assertEqual(len({(row["group"], row["split"]) for row in records}),
                             len({row["group"] for row in records}))
            with (run / "excluded_images.csv").open(newline="") as stream:
                self.assertIn("manual_exclusion", {row["reason"] for row in csv.DictReader(stream)})
            with self.assertRaisesRegex(ValueError, "Approval"):
                promote(candidate, root / "final", "")
            token = approval_digest(candidate)
            promote(candidate, root / "final", token)
            self.assertEqual(len(validate_yolo(root / "final")), 13)
            label = next((candidate / "labels").rglob("*.txt"))
            label.write_text("0 5 .5 .1 .1\n")
            with self.assertRaisesRegex(ValueError, "verification"):
                validate_yolo(candidate)
