import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from scripts.custom_annotation import AnnotationProject
from scripts.external_acquisition import PhotoSources, package_selection
from scripts.external_drive_import import FIELDS, IMPORT_DIR, PROVENANCE, filename_hint, import_drive_images
from scripts.model_training import write_json
from scripts.prepare_v2 import image_info, table
from scripts.public_review import write_table


class DriveImportTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.drive = self.root / "drive"
        self.drive.mkdir()
        self.pool = self.root / "development"
        self.work = self.pool / IMPORT_DIR
        self.photo = self.picture("telur (1).jpg", 22)
        self.path = self.work / PROVENANCE

    def picture(self, name, seed):
        target = self.drive / name
        Image.frombytes("RGB", (250, 250), random.Random(seed).randbytes(250 * 250 * 3)).save(target)
        return target

    def run_import(self, *, sources=None, references=()):
        with patch("scripts.external_drive_import.reference_rows", return_value=list(references)):
            return import_drive_images(self.drive, self.pool, self.root, self.root, sources=sources)

    def set_review(self, **values):
        row, = table(self.path, FIELDS)
        row.update(values)
        write_table(self.path, FIELDS, [row])
        return row["candidate_id"]

    def publisher(self, image):
        return dict(source_id="commons:21", title="Fixture egg", creator="Fixture creator", license="CC-BY-4.0",
                    attribution="Fixture egg by Fixture creator", license_url="https://creativecommons.org/licenses/by/4.0/",
                    original_url="https://upload.wikimedia.org/wikipedia/commons/a/aa/egg.jpg",
                    source_url="https://commons.wikimedia.org/wiki/File:egg.jpg", mime="image/jpeg",
                    publisher_sha1=hashlib.sha1(image.read_bytes()).hexdigest(), publisher_size=image.stat().st_size,
                    metadata_on="2026-12-11")

    def test_filename_hints_follow_frozen_classes(self):
        for name, expected in {"telur (3).jpg": "egg", "lipstik (2).jpg": "lipstick", "susu (1).jpg": "milk",
                               "moisturizer (4).jpg": "moisturizer", "beras (2).jpg": "rice", "serum (3).jpg": "serum",
                               "shampoo (1).jpg": "shampoo", "SUNSCREEN (4).JPG": "sunscreen", "photo.jpg": ""}.items():
            self.assertEqual(filename_hint(name), expected)

    def test_import_preserves_bytes_and_pending_records_across_reruns(self):
        original = self.photo.read_bytes()
        sources = Mock(spec=PhotoSources)
        report = self.run_import(sources=sources)
        self.assertEqual(report["statuses"], {"pending_provenance_review": 1})
        self.assertEqual(report["class_hints"], {"egg": 1})
        self.assertTrue((self.work / report["contact_sheets"][0]).is_file())
        sources.from_publisher.assert_not_called()
        candidate_id = self.set_review(notes="Trace back the publisher")
        self.run_import()
        row, = table(self.path, FIELDS)
        self.assertEqual(row["candidate_id"], candidate_id)
        self.assertEqual(row["notes"], "Trace back the publisher")
        self.assertEqual(row["sha256"], hashlib.sha256(original).hexdigest())
        cached, = (self.work / "originals").glob("*.jpg")
        self.assertEqual(cached.read_bytes(), original)
        self.assertEqual(self.photo.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "eligible candidate"):
            package_selection(self.pool, self.root / "output", {"train": [candidate_id]}, reviewer="fixture",
                              reviewed_on="2026-12-11")

    def test_duplicates_screen_protected_references_and_existing_catalog(self):
        flip = self.drive / "lipstik (2).jpg"
        with Image.open(self.photo) as image:
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(flip, quality=97)
        unique = self.picture("beras (1).jpg", 64)
        sha, dhash, mirror, _ = image_info(self.photo)
        references = [dict(id=identifier, source=source, role=role, sha256=sha, dhash=dhash, mirror=mirror)
                      for identifier, source, role in (("v1-row", "V1", "train"), ("public-row", "public", "train"),
                                                       ("diag-row", "phase8a", "diagnostic"))]
        self.pool.mkdir()
        other, dhash, mirror, _ = image_info(unique)
        catalog = [dict(source_id="commons:31", sha256=other, dhash=dhash, mirror=mirror)]
        write_json(self.pool / "catalog.json", catalog)
        saved = (self.pool / "catalog.json").read_bytes()
        report = self.run_import(references=references)
        self.assertEqual(report["statuses"], {"overlaps_reference": 3})
        self.assertEqual(report["external_candidates_checked"], 1)
        audit = (self.work / "overlaps.csv").read_text()
        self.assertIn("exact+near", audit)
        for identifier in ("v1-row", "public-row", "diag-row", "commons:31"):
            self.assertIn(identifier, audit)
        self.assertEqual((self.pool / "catalog.json").read_bytes(), saved)

    def test_verified_drive_photo_can_join_c2_and_keeps_review_receipt(self):
        self.run_import()
        proof = self.publisher(self.photo)
        candidate_id = self.set_review(publisher_url=proof["source_url"], decision="accept", reviewer="Rights fixture",
                                       reviewed_on="2026-12-11")
        report = self.run_import()
        self.assertEqual(report["statuses"], {"pending_publisher_verification": 1})
        sources = Mock(spec=PhotoSources)
        sources.from_publisher.return_value = proof
        report = self.run_import(sources=sources)
        self.assertEqual(report["statuses"], {"eligible_for_c2": 1})
        sources.from_publisher.assert_called_once_with(proof["source_url"])
        sources.download.assert_not_called()
        self.assertEqual(self.run_import()["statuses"], {"eligible_for_c2": 1})
        with self.assertRaisesRegex(ValueError, "manual-only test pool"):
            package_selection(self.pool, self.root / "test-selection", {"test": [candidate_id]}, reviewer="fixture",
                              reviewed_on="2026-12-11")
        output = self.root / "selection"
        self.assertEqual(package_selection(self.pool, output, {"train": [candidate_id]}, reviewer="Selection fixture",
                                           reviewed_on="2026-12-11"), {"train": 1})
        project = AnnotationProject(self.root / "editor", "train")
        manifest = output / "external_train" / "selection.json"
        self.assertEqual(project.import_external(manifest), (1, 0, []))
        item = json.loads(manifest.read_text())["photos"][0]
        self.assertEqual(item["provenance"]["drive_review"]["reviewer"], "Rights fixture")
        self.assertIsNone(project.data["items"][0]["review"])
        self.set_review(decision="reject")
        with self.assertRaisesRegex(ValueError, "eligible candidate"):
            package_selection(self.pool, self.root / "changed", {"train": [candidate_id]}, reviewer="fixture",
                              reviewed_on="2026-12-11")

    def test_drive_hosting_and_wrong_publisher_bytes_remain_pending(self):
        self.run_import()
        self.set_review(publisher_url="https://drive.google.com/drive/folders/example", decision="accept",
                        reviewer="fixture", reviewed_on="2026-12-11")
        self.assertEqual(self.run_import(sources=PhotoSources(contact="https://example.test"))["statuses"],
                         {"pending_publisher_verification": 1})
        self.set_review(publisher_url="https://commons.wikimedia.org/wiki/File:egg.jpg")
        sources = Mock(spec=PhotoSources)
        proof = self.publisher(self.photo)
        sources.from_publisher.return_value = dict(proof, publisher_sha1="0" * 40)
        status = self.run_import(sources=sources)
        self.assertEqual(status["statuses"], {"pending_publisher_verification": 1})
        self.assertIn("Commons source checksum", (self.work / "import_report.csv").read_text())

    def test_flickr_checks_one_publisher_original_without_catalog_search(self):
        self.run_import()
        proof = self.publisher(self.photo)
        del proof["publisher_sha1"], proof["publisher_size"]
        proof.update(source_id="flickr:21", source_url="https://www.flickr.com/photos/fixture/21/",
                     original_url="https://live.staticflickr.com/1/original.jpg")
        self.set_review(publisher_url=proof["source_url"], decision="accept", reviewer="fixture", reviewed_on="2026-12-11")
        sources = Mock(spec=PhotoSources)
        sources.from_publisher.return_value = proof
        sources.download.side_effect = lambda record, path: path.write_bytes(self.photo.read_bytes())
        self.assertEqual(self.run_import(sources=sources)["statuses"], {"eligible_for_c2": 1})
        sources.download.assert_called_once()
        sources.openverse_page.assert_not_called()
        sources.wikimedia_page.assert_not_called()


if __name__ == "__main__":
    unittest.main()
