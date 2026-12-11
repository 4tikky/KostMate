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
from scripts.prepare_v2 import load_new, rights_register, test_seal
from scripts.public_review import acquire_draft, admit_public, batches, set_decisions
from scripts.public_sources import coco_candidates, download, extract, open_images_candidates
from scripts.public_workflow import acquire_public, register_custom_rights, stage_custom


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
        self.assertEqual(admit_public(self.root, ["fixture"])["converted_to_train_intake"], 2)
        output = load_new(self.root, self.root / "inputs.csv", rights_register(self.root / "licenses.csv"))
        self.assertTrue(all(row["role"] == "train" and row["annotation_review"].startswith("public_batch:") for row in output))
        output[0]["label_path"].write_text("0 0.5 0.5 0.12 0.12\n")
        with self.assertRaisesRegex(ValueError, "changed since review"):
            load_new(self.root, self.root / "inputs.csv", rights_register(self.root / "licenses.csv"))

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
