import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.custom_annotation import AnnotationProject, geometry, upright_rgb
from scripts.prepare_v2 import MANIFEST, checked_boxes, table


class CustomAnnotationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.photo = self.base / "egg.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (16, 10), "orange").save(self.photo, exif=exif)
        self.project = AnnotationProject(self.base / "session", "train")
        self.metadata = dict(capture_session="room-1", original_id="shot-001", product_groups="egg-pack-1",
                             rights_ref="internal:permission-001")

    def test_import_resume_edit_review_and_export(self):
        self.assertEqual(self.project.import_images([self.photo, self.photo]), (1, 1, []))
        self.assertEqual(upright_rgb(self.photo).size, (10, 16))
        self.project.update(0, metadata=self.metadata, boxes=[[3, .1, .2, .5, .6]], assisted=True, notes="Check egg")
        self.project = AnnotationProject(self.base / "session", "train")
        self.assertEqual(self.project.data["items"][0]["notes"], "Check egg")
        with self.assertRaisesRegex(ValueError, "review every photo"):
            self.project.export(self.base)
        with self.assertRaisesRegex(ValueError, "Confirm the individual review"):
            self.project.review(0, "fixture", reviewed_on="2026-12-11", confirmed=False)
        self.project.review(0, "fixture", reviewed_on="2026-12-11", confirmed=True)
        self.project.update(0, boxes=[[3, .2, .2, .6, .6]])
        self.assertIsNone(self.project.data["items"][0]["review"])
        self.project.review(0, "fixture", reviewed_on="2026-12-11", confirmed=True)
        output = self.project.export(self.base)
        row, = table(output / "intake.csv", MANIFEST)
        self.assertEqual((self.base / row["image"]).read_bytes(), self.photo.read_bytes())
        self.assertEqual(checked_boxes(self.base / row["label"]), [(3, .4, .4, .4, .4)])
        self.assertEqual(row["role"], "train")
        self.assertEqual(row["rights_ref"], "internal:permission-001")
        self.assertIn('"method": "v1_assisted"', next((output / "reviews").glob("*.json")).read_text())
        with self.assertRaises(FileExistsError):
            self.project.export(self.base)
        with self.assertRaisesRegex(ValueError, "original role"):
            AnnotationProject(self.base / "session", "val")

    def test_manual_test_project_and_reviewed_negative(self):
        project = AnnotationProject(self.base / "test-project", "test")
        project.import_images([self.photo])
        with self.assertRaisesRegex(ValueError, "manual only"):
            project.update(0, boxes=[], assisted=True)
        project.update(0, metadata=self.metadata)
        project.review(0, "fixture", reviewed_on="2026-12-11", confirmed=True)
        output = project.export(self.base)
        row, = table(output / "intake.csv", MANIFEST)
        self.assertEqual(row["scene"], "negative")
        self.assertEqual((self.base / row["label"]).read_bytes(), b"")
        self.assertIn('"method": "manual"', next((output / "reviews").glob("*.json")).read_text())

    def test_box_operations_stay_inside_photo(self):
        self.assertEqual(geometry((.5, .5), (-1, 2)), [0, .5, .5, 1])
        self.assertEqual(geometry((.25, .25), (2, -1), (.125, .125, .625, .625)), [.5, 0, 1, .5])
        self.assertEqual(geometry((.125, .125), (0, .25), (.125, .125, .625, .625), (0, 0)), [0, .25, .625, .625])


if __name__ == "__main__":
    unittest.main()
