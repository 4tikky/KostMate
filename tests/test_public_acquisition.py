"""Synthetic acquisition, review, and V2 integration checks."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.prepare_v2 import MANIFEST, load_new, rights_register, table, test_seal
from scripts.public_review import BATCH_FIELDS, RIGHTS_FIELDS, acquire_draft, admit_public, batches, set_decisions
from scripts.public_sources import coco_candidates, download, extract, open_images_candidates
from scripts.public_workflow import acquire_public, diagnose_roboflow, register_custom_rights, stage_custom


class Response:
    def __init__(self, status, data, **headers):
        self.status_code, self.data, self.headers = status, data, headers

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def close(self):
        pass

    def iter_content(self, **_):
        yield self.data


class PublicAcquisitionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def image(self, relative, seed):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGB", (64, 48), random.Random(seed).randbytes(64 * 48 * 3)).save(path)
        return path

    def test_range_resume_preserves_verified_bytes_and_never_saves_signed_url(self):
        path = self.root / "archive.zip"
        (self.root / "archive.zip.part").write_bytes(b"123")
        write_json(self.root / "archive.zip.transfer.json", {"identity": "dataset:v1", "etag": '"abc"'})
        reply = Response(206, b"456", ETag='"abc"', **{"Content-Range": "bytes 3-5/6"})
        with patch("scripts.public_sources.request", return_value=reply) as send:
            download("https://example.test/export?secret=fixture", path, "dataset:v1")
        self.assertEqual(path.read_bytes(), b"123456")
        self.assertEqual(send.call_args.args[1]["If-Range"], '"abc"')
        self.assertNotIn("secret", (self.root / "archive.zip.transfer.json").read_text())
        self.assertEqual(download("https://example.test/fresh-link", path, "dataset:v1"), path)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Cached file"):
            download("https://example.test/fresh-link", path, "dataset:v1")

    def test_range_ignored_restarts_and_zip_traversal_is_rejected(self):
        path = self.root / "file"
        (self.root / "file.part").write_bytes(b"old")
        write_json(self.root / "file.transfer.json", {"identity": "source", "etag": '"old"'})
        with patch("scripts.public_sources.request", return_value=Response(200, b"new", **{"Content-Length": "3"})):
            download("https://example.test/file", path, "source")
        self.assertEqual(path.read_bytes(), b"new")
        archive = self.root / "archive.zip"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("../raw.txt", "bad path")
        with self.assertRaisesRegex(ValueError, "unsafe path"):
            extract(archive, self.root / "yolo")
        self.assertFalse((self.root / "yolo").exists())

    def test_drafted_batches_require_rights_and_all_classes_then_freeze_true_labels(self):
        meta = dict(provider="fixture", owner="Synthetic", version=1, license="CC BY 4.0",
                    license_url="https://creativecommons.org/licenses/by/4.0/", attribution="Synthetic fixture",
                    evidence={"kind": "synthetic"}, per_image="no")
        small = ("Apple", .5, .5, .1, .1)
        mixed = [small, ("Milk", .2, .2, .3, .3)]
        data = [
            dict(id=str(i), original=str(i), session=str(i), path=self.image(f"img/{i}.png", i),
                 boxes=boxes, lineage=lineage, flags=flags)
            for i, boxes, lineage, flags in [(1, [small], "original", []), (2, mixed, "unverified", []),
                                              (3, [small], "known_augmented", []),
                                              (4, [small], "unverified", ["target_crowd"])]
        ]
        rows = acquire_draft(self.root, "fixture", meta, data, {"Apple": "apple", "Milk": "milk"})
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not row["row"]["annotation_review"] for row in rows))
        self.assertIn("known_augmented_excluded", (self.root / "public_drafts/fixture/excluded.csv").read_text())
        self.assertEqual(len(batches(self.root, ["fixture"])), 2)
        self.assertEqual(admit_public(self.root, ["fixture"])["converted_to_train_intake"], 0)
        set_decisions(self.root, batches_by_id={"fixture--apple": dict(decision="accept", notes="Seen representative samples")},
                      rights_by_id={"fixture": dict(decision="accept", scope="private_training", evidence="Fixture only")},
                      reviewer="Fixture reviewer", reviewed_on="2026-12-11")
        self.assertEqual(admit_public(self.root, ["fixture"])["converted_to_train_intake"], 1)
        set_decisions(self.root, batches_by_id={"fixture--milk": dict(decision="accept", notes="Reviewed mixed sample")},
                      reviewer="Fixture reviewer", reviewed_on="2026-12-11")
        self.assertEqual(admit_public(self.root, ["fixture"])["converted_to_train_intake"], 1)
        output = load_new(self.root, self.root / "inputs.csv", rights_register(self.root / "licenses.csv"))
        self.assertEqual(len(output), 2)
        self.assertTrue(all(row["role"] == "train" and row["annotation_review"].startswith("public_batch:") for row in output))
        output[0]["label_path"].write_text("0 0.5 0.5 0.12 0.12\n")
        with self.assertRaisesRegex(ValueError, "changed since review"):
            load_new(self.root, self.root / "inputs.csv", rights_register(self.root / "licenses.csv"))

    def test_expansion_preserves_old_admissions_and_reopens_only_batches_with_changed_grouping(self):
        metadata = dict(provider="fixture", owner="Synthetic", version=1, license="CC BY 4.0",
                        license_url="https://creativecommons.org/licenses/by/4.0/", attribution="Fixture",
                        evidence={}, per_image="no")

        def prepare(tag, product, image):
            item = dict(id="fixture.png", original="photo1", session="session1", path=image,
                        boxes=[(product, .5, .5, .2, .3)], lineage="unverified", flags=[])
            acquire_draft(self.root, tag, metadata, [item], {product: product})
            return item

        apple = self.image("old/apple.png", 21)
        old_draft = prepare("old-apple", "apple", apple)
        prepare("old-milk", "milk", self.image("old/milk.png", 22))
        old_tags = ["old-apple", "old-milk"]
        batches(self.root, old_tags)
        set_decisions(self.root,
                      batches_by_id={f"{tag}--{tag.split('-')[1]}": {"decision": "accept", "notes": "Seen"}
                                     for tag in old_tags},
                      rights_by_id={tag: {"decision": "accept", "scope": "private_training", "evidence": "Fixture"}
                                    for tag in old_tags},
                      reviewer="Fixture", reviewed_on="2026-12-11")
        admit_public(self.root, old_tags)
        old_intake = table(self.root / "inputs.csv", MANIFEST)
        old_licenses = (self.root / "licenses.csv").read_bytes()
        with self.assertRaisesRegex(ValueError, "has accepted intake"):
            acquire_draft(self.root, "old-apple", metadata, [old_draft], {"apple": "apple"})

        prepare("new-apple", "apple", apple)
        affected = batches(self.root, ["new-apple"])
        self.assertEqual({row["batch"] for row in affected}, {"old-apple--apple", "new-apple--apple"})
        out = self.root / "public_review"
        decisions = {row["batch"]: row for row in table(out / "batches.csv", BATCH_FIELDS)}
        self.assertEqual(decisions["old-apple--apple"]["decision"], "pending")
        self.assertEqual(decisions["old-milk--milk"]["decision"], "accept")
        self.assertIn("old-apple--apple", (out / "review_changes.csv").read_text())
        self.assertTrue(list((out / "review_history").glob("*.json")))
        rights = {row["source"]: row["decision"] for row in table(out / "draft_licenses.csv", RIGHTS_FIELDS)}
        self.assertEqual(rights, {"old-apple": "accept", "old-milk": "accept", "new-apple": "pending"})
        self.assertEqual(admit_public(self.root, ["new-apple"])["converted_to_train_intake"], 0)
        self.assertEqual(table(self.root / "inputs.csv", MANIFEST), old_intake)
        self.assertEqual((self.root / "licenses.csv").read_bytes(), old_licenses)
        self.assertIn("old-apple--apple", {row["batch"] for row in batches(self.root, ["new-apple"])})
        set_decisions(self.root, batches_by_id={"new-apple--apple": {"decision": "accept", "notes": "Seen"}},
                      rights_by_id={"new-apple": {"decision": "accept", "scope": "private_training",
                                                   "evidence": "Fixture"}},
                      reviewer="Fixture", reviewed_on="2026-12-11")
        self.assertEqual(admit_public(self.root, ["new-apple"])["held_for_overlap_review"], 1)
        self.assertEqual(table(self.root / "inputs.csv", MANIFEST), old_intake)
        set_decisions(self.root, batches_by_id={"old-apple--apple": {"decision": "accept", "notes": "Checked overlap"}},
                      reviewer="Fixture", reviewed_on="2026-12-11")
        self.assertEqual(admit_public(self.root, ["new-apple"])["converted_to_train_intake"], 1)
        self.assertTrue(all(row in table(self.root / "inputs.csv", MANIFEST) for row in old_intake))

    def test_egg_diagnosis_separates_case_only_remap_from_bad_labels_and_missing_labels(self):
        root = self.root / "unpacked"
        (root / "labels/train").mkdir(parents=True)
        (root / "data.yaml").write_text("names: [egg]\n")
        for name, seed in (("good", 191), ("bad", 192), ("missing", 193)):
            self.image(f"unpacked/images/train/{name}.png", seed)
        (root / "labels/train/good.txt").write_text("0 .5 .5 .2 .2\n")
        (root / "labels/train/bad.txt").write_text("0 .5 .5 9 .4\n")
        diagnosis = diagnose_roboflow(self.root, {"id": "egg-test", "provider": "roboflow", "mapping": {"Egg": "egg"}}, root)
        self.assertEqual(diagnosis["legacy_outcomes"], {"layout_not_visible_to_previous_adapter": 3})
        (root / "train").mkdir()
        (root / "images/train").rename(root / "train/images")
        (root / "labels/train").rename(root / "train/labels")
        classic = diagnose_roboflow(self.root, {"id": "egg-classic", "provider": "roboflow",
                                             "mapping": {"Egg": "egg"}}, root)
        self.assertEqual(classic["legacy_outcomes"], {"no_exact_mapped_boxes": 3})
        self.assertEqual(diagnosis["current_outcomes"],
                         {"eligible": 1, "invalid_coordinates": 1, "missing_label": 1})
        self.assertEqual(diagnosis["effective_mapping"], {"egg": "egg"})
        self.assertTrue((self.root / "public_review/egg-test-diagnostic.csv").is_file())

    def test_pinned_roboflow_zip_converts_frozen_ids_and_retains_license_metadata(self):
        image = self.image("apple.png", 250)
        archive = self.root / "export.zip"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("data.yaml", "names: [Apple]\nnc: 1\n")
            bundle.write(image, "train/images/apple.png")
            bundle.writestr("train/labels/apple.txt", "0 .5 .5 .3 .2\n")
        terms = "https://creativecommons.org/licenses/by/4.0/"
        metadata = dict(owner="Fixture", project="fixture/test", version=1, type="object-detection",
                        license="CC BY 4.0", license_url=terms, url="https://example.test/project",
                        release={"augmentation": {}})
        source = dict(id="roboflow_fixture", provider="roboflow", project="fixture/test", version=1,
                      expected_license="CC BY 4.0", license_url=terms, mapping={"Apple": "apple"},
                      local_archive=str(archive), archive_sha256=digest(archive))
        with patch("scripts.public_workflow.roboflow_metadata", return_value=metadata):
            self.assertEqual(acquire_public(self.root, source, "fixture-key"), 1)
        draft = self.root / "public_drafts/roboflow_fixture"
        item = json.loads((draft / "records.json").read_text())[0]
        self.assertEqual(item["boxes"][0], [0, .5, .5, .3, .2])
        self.assertEqual(item["row"]["lineage"], "unverified")
        self.assertEqual(json.loads((draft / "source.json").read_text())["license"], "CC BY 4.0")
        self.assertNotIn("fixture-key", (draft / "source.json").read_text())

    def test_coco_adapter_uses_reviewed_image_license_ids_and_fixture_box_scale(self):
        path = self.root / "instances_val2017.json"
        write_json(path, {"categories": [{"id": 53, "name": "apple"}],
                         "licenses": [{"id": 4, "name": "CC BY", "url": "https://example.test/terms"}],
                         "images": [{"id": 111, "width": 200, "height": 100, "license": 4,
                                     "flickr_url": "https://example.test/photographer"}],
                         "annotations": [{"image_id": 111, "category_id": 53, "bbox": [50, 25, 100, 50]}]})
        item, = list(coco_candidates(path, [4]))
        self.assertEqual(item["boxes"][0], ("apple", .5, .5, .5, .5))
        self.assertEqual(item["rights"]["attribution_url"], "https://example.test/photographer")
        with self.assertRaisesRegex(ValueError, "reviewed COCO"):
            list(coco_candidates(path, []))

    def test_open_images_uses_exact_MIDs_license_and_excludes_group_only(self):
        (self.root / "classes.csv").write_text("/apple,Apple\n")
        a, b = "000000000000000a", "000000000000000b"
        (self.root / "boxes.csv").write_text("ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf,IsDepiction\n"
            f"{a},/apple,.25,.75,.25,.75,0,0\n{b},/apple,.2,.8,.2,.8,1,0\n")
        (self.root / "images.csv").write_text("ImageID,License,Rotation,Author,OriginalLandingURL\n"
            f"{a},https://example.test/terms,0,Photographer,https://example.test/photo-a\n"
            f"{b},https://example.test/terms,0,Photographer,https://example.test/photo-b\n")
        rows = list(open_images_candidates(self.root, ["https://example.test/terms/"]))
        self.assertEqual([row["id"] for row in rows], [a])
        self.assertEqual(rows[0]["boxes"][0], ("Apple", .5, .5, .5, .5))

    def test_custom_folder_admission_keeps_diagnostics_and_requires_full_test_confirmation(self):
        self.image("phase8a_diagnostic/images/previous.png", 26)
        self.image("custom_test/images/room1__fruit.png", 29)
        label = self.root / "custom_test/labels/room1__fruit.txt"
        label.parent.mkdir()
        label.write_text("0 0.5 0.5 0.4 0.4\n")
        stage_custom(self.root, "diagnostic")
        stage_custom(self.root, "test")
        self.assertNotIn("room1__fruit", (self.root / "inputs.csv").read_text())
        register_custom_rights(self.root, dict(owner="Fixture owner", version="fixture-1", license="Fixture consent",
                                               license_url="internal:fixture-consent", attribution="Fixture",
                                               scope="private_training", reviewed_by="Fixture reviewer",
                                               reviewed_on="2026-12-11", evidence="Fixture only"))
        stage_custom(self.root, "test", "Full per-image test review documented", approve_all_test_annotations=True)
        rights = rights_register(self.root / "licenses.csv")
        rows = load_new(self.root, self.root / "inputs.csv", rights)
        self.assertEqual({row["role"] for row in rows}, {"diagnostic", "test"})
        seal = test_seal(rows, rights)
        self.assertEqual(len(seal["records"]), 1)
        self.assertEqual(seal["records"][0]["label_sha256"], digest(label))


if __name__ == "__main__":
    unittest.main()
