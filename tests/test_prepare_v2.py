import json
import random
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from scripts.common import write_csv
from scripts.model_training import write_json
from scripts.prepare_dataset import MANIFEST as V1_FIELDS, approval_digest, digest
from scripts.prepare_v2 import (CLASSES, CONFIG, LICENSES, MANIFEST, build, group_rows, load_new,
                                read_yaml, rights_register, table, test_seal, verify_bundle)
from scripts.v2_acquisition import coco_drafts


class Phase8BTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.staging = self.base / "staging"
        self.staging.mkdir()
        self.rights = self.staging / "licenses.csv"
        self.manifest = self.staging / "inputs.csv"
        self.lock = self.base / "test.json"
        self.v1 = self.base / "v1"
        self.config = read_yaml(CONFIG)
        self.config["expected_diagnostic_images"] = 1
        write_csv(self.rights, LICENSES, [
            dict(source=source, owner="Synthetic fixture generator", version="1", license="CC0-1.0",
                 license_url="https://creativecommons.org/publicdomain/zero/1.0/", attribution="Fixture",
                 scope="private_training", per_image="yes" if source == "public" else "no",
                 reviewed_by="fixture", reviewed_on="2026-12-10", evidence="generated test image")
            for source in ("custom", "baseline", "public")
        ])
        self.roles = []
        self.add("train-custom", 10, "train")
        self.add("val-custom", 12, "val")
        self.add("holdout", 13, "test")
        self.add("previous-diagnostic", 14, "diagnostic")
        self.add("negative", 15, "train", scene="negative")
        self.make_baseline()
        self.save()

    @staticmethod
    def picture(path, seed):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGB", (64, 48), random.Random(seed).randbytes(64 * 48 * 3)).save(path)

    def add(self, name, seed, role, *, scene="single", **changes):
        self.picture(self.staging / f"{name}.png", seed)
        label = f"{name}.txt" if role != "diagnostic" else ""
        if label:
            (self.staging / label).write_text("" if scene == "negative" else "0 .5 .5 .2 .25\n")
        row = dict(id=name, source="custom", role=role, image=f"{name}.png", label=label,
                   capture_session=f"session/{name}", original_id=f"capture/{name}", product_groups="",
                   lineage="original", scene=scene if label else "", annotation_review="test-review" if label else "",
                   rights_ref="")
        row.update(changes)
        self.roles.append(row)
        return row

    def save(self):
        write_csv(self.manifest, MANIFEST, self.roles)

    def make_baseline(self):
        records, counts = [], {}
        for i, split in enumerate(("train", "val", "test")):
            name = f"baseline-{split}.png"
            image = self.v1 / f"images/{split}/{name}"
            label = self.v1 / f"labels/{split}/baseline-{split}.txt"
            label.parent.mkdir(parents=True)
            self.picture(image, i + 101)
            boxes = len(CLASSES) if split == "train" else 1
            label.write_text("".join(f"{cls} .5 .5 .3 .3\n" for cls in range(boxes)))
            records.append(dict(file=name, dataset="baseline", source_split=split, source_image=name,
                                group=split, split=split, augmented=False, sha256=digest(image),
                                label_sha256=digest(label), boxes=boxes, inclusion_basis="fixture",
                                evaluation_lineage="unverified"))
            counts[split] = {"images": 1, "boxes": boxes}
        write_csv(self.v1 / "dataset_manifest.csv", V1_FIELDS, records)
        (self.v1 / "data.yaml").write_text(yaml.safe_dump({"names": list(CLASSES)}))
        (self.v1 / "review_config.yaml").write_text("review_mode: fixture\n")
        approved = approval_digest(self.v1)
        write_json(self.v1 / "approval.json", {"approved_digest": approved})
        self.spec = dict(sha256=approved, splits=counts, groups=3)

    def seal(self):
        rights = rights_register(self.rights)
        seal = test_seal(load_new(self.staging, self.manifest, rights, only_test=True), rights)
        write_json(self.lock, seal)
        return seal["sha256"]

    def build(self, sha, output="v2"):
        dest = self.base / output
        result = build(self.v1, self.staging, self.manifest, self.rights, self.lock, sha, dest,
                       baseline_spec=self.spec, config=self.config)
        return result, dest

    def test_build_preserves_source_and_exports_test_separately(self):
        diagnostic_group = self.roles[3]["capture_session"]
        self.add("diagnostic-variant", 25, "train", capture_session=diagnostic_group)
        self.save()
        sha = self.seal()
        receipt, dest = self.build(sha)
        train = table(dest / "development/dataset_manifest.csv", ("id", "split", "lineage"))
        self.assertEqual({row["id"] for row in train}, {"train-custom", "val-custom", "negative", "v1-baseline-train"})
        self.assertIn("overlaps_reserved_diagnostic_or_v1_eval", (dest / "reports/exclusions.csv").read_text())
        self.assertFalse((dest / "development/images/test").exists())
        self.assertFalse((dest / "reports/previews/holdout.jpg").exists())
        self.assertEqual(receipt, verify_bundle(dest, sha))
        self.assertFalse(receipt["review_ready"])
        self.assertEqual(approval_digest(self.v1), self.spec["sha256"])
        self.assertEqual((dest / "development/labels/train/negative.txt").read_text(), "")
        (dest / "locked_evaluation/labels/test/holdout.txt").write_text("1 .5 .5 .2 .2\n")
        with self.assertRaisesRegex(ValueError, "Exported file changed"):
            verify_bundle(dest, sha)

    def test_seal_detects_test_label_changes(self):
        sha = self.seal()
        (self.staging / "holdout.txt").write_text("0 .5 .5 .4 .5\n")
        with self.assertRaisesRegex(ValueError, "Locked test"):
            self.build(sha)
        self.assertFalse((self.base / "v2").exists())

    def test_test_lineage_and_exact_overlap_fail_closed(self):
        sha = self.seal()
        self.roles[0]["original_id"] = self.roles[2]["original_id"]
        self.save()
        with self.assertRaisesRegex(ValueError, "Locked test group"):
            self.build(sha)
        self.roles[0]["original_id"] = "disjoint"
        self.picture(self.staging / self.roles[0]["image"], 13)
        self.save()
        with self.assertRaisesRegex(ValueError, "Locked test group"):
            self.build(sha)

    def test_dhash_detects_mirrored_duplicates_with_distinct_hashes(self):
        mirrored = self.add("mirrored", 23, "train")
        with Image.open(self.staging / "holdout.png") as image:
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(self.staging / mirrored["image"])
        self.save()
        rows = load_new(self.staging, self.manifest, rights_register(self.rights))
        groups = group_rows(rows, 5)
        self.assertTrue(any({row["id"] for row in group} >= {"holdout", "mirrored"} for group in groups))

    def test_rejects_unreviewed_new_rights_and_augmented_validation(self):
        sha = self.seal()
        self.roles[0]["source"] = "public"
        self.save()
        with self.assertRaisesRegex(ValueError, "per-image rights"):
            self.build(sha)
        self.roles[0]["rights_ref"] = "review recorded for fixture"
        self.roles[1]["lineage"] = "known_augmented"
        self.save()
        with self.assertRaisesRegex(ValueError, "documented original"):
            self.build(sha)

    def test_adaptive_split_is_reproducible_and_keeps_augmentation_in_training(self):
        from scripts.prepare_v2 import assign

        for tag in "abcdef":
            self.add(f"new-{tag}", ord(tag), "development")
        self.add("new-derivative", 119, "development", lineage="known_augmented",
                 original_id="capture/new-a")
        self.save()
        rights = rights_register(self.rights)
        self.config["validation_fraction"] = .4
        outputs = []
        for reverse in (False, True):
            rows = load_new(self.staging, self.manifest, rights)
            groups = group_rows(rows[::-1] if reverse else rows, 5)
            assign(groups, self.config)
            outputs.append({row["id"]: row["split"] for row in rows})
        self.assertEqual(*outputs)
        self.assertEqual(outputs[0]["new-a"], "train")
        self.assertEqual(outputs[0]["new-derivative"], "train")
        self.assertIn("val", {value for key, value in outputs[0].items() if key.startswith("new-")})

    def test_coco_adapter_uses_frozen_class_ids_and_marks_crowd_for_review(self):
        path = self.base / "instances.json"
        write_json(path, dict(
            licenses=[{"id": 4, "name": "CC BY", "url": "https://example.test/license"}],
            categories=[{"id": 53, "name": "apple"}],
            images=[dict(id=101, file_name="000101.jpg", width=100, height=80, license=4,
                         coco_url="https://example.test/image", flickr_url="https://example.test/attribution")],
            annotations=[{"image_id": 101, "category_id": 53, "bbox": [25, 20, 50, 40]},
                         {"image_id": 101, "category_id": 53, "bbox": [0, 0, 20, 30], "iscrowd": 1}],
        ))
        output = self.base / "draft"
        self.assertEqual(coco_drafts(path, output, [4]), {"apple": 1})
        self.assertEqual((output / "draft_labels/000101.txt").read_text(), "0 0.5 0.5 0.5 0.5\n")
        self.assertIn("True,pending_full_image_and_rights_review", (output / "review_candidates.csv").read_text())


if __name__ == "__main__":
    unittest.main()
