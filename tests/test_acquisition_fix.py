"""Fixture checks for Phase 8B.2 archive normalization and retry diagnostics."""

import hashlib
import json
import random
import stat
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from PIL import Image

from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.prepare_v2 import LICENSES, MANIFEST
from scripts.public_review import BATCH_FIELDS, RIGHTS_FIELDS, write_table
from scripts.public_sources import extract
from scripts.public_workflow import diagnose_roboflow_screening, retry_public_sources
from scripts.roboflow_normalization import extract_roboflow

YAML = "names: [Sunblock, other]\ntrain: ../train/images\n"


class AcquisitionFixTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def photo(self, path, seed):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGB", (64, 48), random.Random(seed).randbytes(64 * 48 * 3)).save(path)
        return path

    def archive(self, path, first=YAML, second=YAML, unsafe=None):
        image = self.photo(self.root / "source.jpg", 55)
        path.parent.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with ZipFile(path, "w") as zipped:
                zipped.writestr("data.yaml", first)
                zipped.writestr("data.yaml", second)
                zipped.write(image, "train/images/valid.jpg")
                zipped.writestr("train/labels/valid.txt", "0 .5 .5 .3 .4\n")
                if unsafe is not None:
                    zipped.writestr(unsafe, "outside")
        return path

    def test_identical_yamls_use_a_derived_valid_archive_without_weakening_generic_extraction(self):
        archive = self.archive(self.root / "source.zip")
        original = archive.read_bytes()
        with self.assertRaisesRegex(ValueError, "duplicate entry"):
            extract(archive, self.root / "generic")
        output, receipt = extract_roboflow(archive, self.root / "yolo", self.root / "checks")
        self.assertEqual(archive.read_bytes(), original)
        self.assertEqual(receipt["original_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(receipt["status"], "normalized")
        entries = receipt["duplicate_groups"][0]["entries"]
        self.assertEqual([entry["central_directory_index"] for entry in entries], [0, 1])
        self.assertEqual(len({entry["sha256"] for entry in entries}), 1)
        self.assertEqual((output / "data.yaml").read_text(), YAML)
        derived = self.root / "checks" / receipt["derived_archive"]
        self.assertEqual(digest(derived), receipt["derived_sha256"])
        with ZipFile(derived) as zipped:
            self.assertEqual(zipped.namelist().count("data.yaml"), 1)
        self.assertEqual(extract_roboflow(archive, output, self.root / "checks")[1], receipt)

    def test_conflicting_yamls_report_both_hashes_and_keep_original(self):
        archive = self.archive(self.root / "bad.zip", second=YAML.replace("Sunblock", "Serum"))
        original = digest(archive)
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            extract_roboflow(archive, self.root / "yolo", self.root / "checks")
        report = json.loads((self.root / "checks" / (original + ".json")).read_text())
        self.assertEqual(report["status"], "rejected")
        self.assertFalse(report["duplicate_groups"][0]["byte_identical"])
        self.assertEqual(len({item["sha256"] for item in report["duplicate_groups"][0]["entries"]}), 2)
        self.assertEqual(digest(archive), original)
        self.assertFalse((self.root / "yolo").exists())
        self.assertFalse(list((self.root / "checks").glob("*.zip")))

    def test_unsafe_member_or_unsafe_manifest_path_still_blocks_extraction(self):
        link = ZipInfo("train/images/linked.jpg")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for i, unsafe in enumerate(("../escape.jpg", link)):
            with self.subTest(unsafe=unsafe):
                archive = self.archive(self.root / f"unsafe-{i}.zip", unsafe=unsafe)
                with self.assertRaisesRegex(ValueError, "unsafe path or non-regular"):
                    extract_roboflow(archive, self.root / "yolo", self.root / "checks")
        yaml = YAML.replace("../train/images", "../../outside/images")
        archive = self.archive(self.root / "unsafe-yaml.zip", yaml, yaml)
        with self.assertRaisesRegex(ValueError, "normalized data.yaml directory"):
            extract_roboflow(archive, self.root / "yolo", self.root / "checks")
        self.assertFalse((self.root / "yolo").exists())

    def test_normalized_class_ids_and_duplicate_yaml_mapping_keys_are_validated(self):
        for i, yaml in enumerate(("names: {0: Sunblock, 2: Egg}\n",
                                  "names: {0: Sunblock, 0: Egg}\n")):
            with self.subTest(yaml=yaml):
                archive = self.archive(self.root / f"invalid-classes-{i}.zip", yaml, yaml)
                with self.assertRaisesRegex(ValueError, "class metadata|duplicate mapping"):
                    extract_roboflow(archive, self.root / "yolo", self.root / "checks")
                self.assertFalse((self.root / "yolo").exists())

    def test_crc_of_first_duplicate_is_checked_individually(self):
        archive = self.archive(self.root / "corrupt.zip")
        data = bytearray(archive.read_bytes())
        data[data.index(YAML.encode())] ^= 1
        archive.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "CRC"):
            extract_roboflow(archive, self.root / "yolo", self.root / "checks")
        self.assertFalse((self.root / "yolo").exists())

    def test_retry_uses_cached_zip_and_preserves_intake_rights_and_other_drafts(self):
        tag = "rf_serum_glowface_v3"
        cache = self.root / "public_cache" / tag
        archive = self.archive(cache / "export.zip")
        write_json(cache / "export.zip.transfer.json",
                   {"identity": "roboflow:test/test:3:yolov8", "sha256": digest(archive)})
        old = self.root / "public_drafts" / "successful"
        old.mkdir(parents=True)
        write_json(old / "source.json", {"evidence": "existing"})
        write_json(old / "records.json", [{"candidate": "unchanged"}])
        review = self.root / "public_review"
        for path, fields in ((self.root / "inputs.csv", MANIFEST), (self.root / "licenses.csv", LICENSES),
                             (review / "batches.csv", BATCH_FIELDS), (review / "draft_licenses.csv", RIGHTS_FIELDS)):
            row = {key: "" for key in fields}
            row.update(source="successful")
            if "id" in row:
                row.update(id="original", annotation_review="public_batch:existing")
            if "decision" in row:
                row.update(decision="accept")
            write_table(path, fields, [row])
        preserved = {p: p.read_bytes() for p in (*review.glob("*.csv"), archive, old / "records.json",
                                                  self.root / "inputs.csv", self.root / "licenses.csv")}
        source = dict(id=tag, provider="roboflow", project="test/test", version=3, expected_license="CC BY 4.0",
                      license_url="https://example.test/license", mapping={"Sunblock": "sunscreen"})
        details = dict(project=source["project"], version=3, type="object-detection", release={"augmentation": {}},
                       owner="Fixture", license="CC BY 4.0", url="https://example.test/project")
        with patch("scripts.public_workflow.roboflow_metadata", return_value=details), \
             patch("scripts.public_sources.api", side_effect=AssertionError("Should reuse the cached archive")):
            outcome, drafts = retry_public_sources(self.root, {tag: source}, ["successful", tag], "fixture", (tag,))
        self.assertEqual(outcome[tag], {"status": "drafted", "candidates": 1})
        self.assertEqual(drafts, ["successful", tag])
        self.assertEqual(retry_public_sources(self.root, {}, drafts, retry_ids=(tag,))[0][tag]["status"],
                         "existing_draft_preserved")
        self.assertTrue(all(path.read_bytes() == content for path, content in preserved.items()))

    def test_sunscreen_dry_run_reports_gates_and_does_not_touch_saved_drafts(self):
        tag = "rf_sunscreen_deteksi_v3"
        root = self.root / "public_cache" / tag / "yolo"
        (root / "train/labels").mkdir(parents=True)
        (root / "data.yaml").write_text(YAML)
        cases = {"ok": "0 .5 .5 .3 .4", "unmapped": "1 .5 .5 .3 .4",
                 "wrong_id": "4 .5 .5 .3 .4", "synthetic_flip": "0 .5 .5 .3 .4",
                 "missing": None, "broken": "0 .5 .5 .3 .4"}
        for i, (name, label) in enumerate(cases.items()):
            img = self.photo(root / f"train/images/{name}.jpg", 120 + i)
            if name == "broken":
                img.write_bytes(b"not an image")
            if label:
                (root / f"train/labels/{name}.txt").write_text(label + "\n")
        saved = self.root / "public_drafts" / tag
        saved.mkdir(parents=True)
        write_json(saved / "records.json", [{"original_source_id": "train/images/ok.jpg"}])
        before = (saved / "records.json").read_bytes()
        source = dict(id=tag, provider="roboflow", version=3, expected_license="CC BY 4.0",
                      license_url="https://example.test/license", mapping={"sunblock": "sunscreen"}, limit=35)
        report = diagnose_roboflow_screening(self.root, source)
        self.assertEqual(report["effective_mapping"], {"Sunblock": "sunscreen"})
        self.assertEqual(report["unmapped_declared_classes"], ["other"])
        self.assertEqual(report["exclusions"], {"missing_label": 1, "invalid_class_id": 1, "no_mapped_boxes": 1,
                                               "known_augmented_excluded": 1, "invalid_image_or_dimensions": 1})
        self.assertEqual(report["annotation_issue_counts"], {"missing_label": 1, "invalid_class_id": 1})
        self.assertEqual(report["sampling"]["retained_drafts"], 1)
        self.assertEqual(report["sampling"]["not_examined_after_cap"], 0)
        self.assertEqual(report["saved_draft_comparison"]["matched"], 1)
        self.assertEqual((saved / "records.json").read_bytes(), before)
        self.assertFalse((saved / "labels").exists())


if __name__ == "__main__":
    unittest.main()
