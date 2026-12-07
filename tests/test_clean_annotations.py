import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from PIL import Image

from scripts.clean_annotations import clean, export_reports
from scripts.restore_datasets import resolve_raw


class CleaningTest(unittest.TestCase):
    def test_restore_validate_clean_without_modifying_backup_or_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "backup.zip"
            photo = root / "photo.png"
            Image.new("RGB", (16, 16)).save(photo)
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("datasets/raw/example/data.yaml",
                               "train: ../train/images\nnc: 1\nnames: [apple]\n")
                prefix = "datasets/raw/example/train/"
                for name in ("valid", "invalid", "empty", "missing"):
                    zipped.write(photo, f"{prefix}images/{name}.png")
                valid = "0 .5 .5 .2 .2\n"
                zipped.writestr(f"{prefix}labels/valid.txt", valid * 2)
                zipped.writestr(f"{prefix}labels/invalid.txt", valid + "0 .95 .5 .2 .2\n")
                zipped.writestr(f"{prefix}labels/empty.txt", "")
                zipped.writestr(f"{prefix}labels/orphan.txt", valid)
            backup = archive.read_bytes()
            raw = resolve_raw(root / "local", archive, root / "restored", ["example"])
            original = raw / "example/train/labels/valid.txt"
            self.assertEqual(original.read_text(), valid * 2)
            self.assertEqual(archive.read_bytes(), backup)
            self.assertEqual(resolve_raw(raw, None, root / "unused", ["example"]), raw)

            output = root / "output"
            [summary] = clean(raw, output, ["example"])
            self.assertEqual(summary["retained_images"], 1)
            self.assertEqual(summary["review_images"], 3)
            self.assertEqual(summary["removed_duplicate_rows"], 1)
            self.assertEqual(summary["orphan_labels"], 1)
            self.assertEqual(original.read_text(), valid * 2)
            self.assertEqual((output / "datasets/example/train/labels/valid.txt").read_text(),
                             "0 0.5 0.5 0.2 0.2\n")
            self.assertFalse((output / "datasets/example/train/images/invalid.png").exists())
            with (output / "issues.csv").open(newline="") as stream:
                issues = {row["issue"] for row in csv.DictReader(stream)}
            self.assertEqual(issues, {"duplicate_annotation", "outside_image", "empty_label",
                                      "missing_label", "orphan_label"})
            with self.assertRaises(FileExistsError):
                clean(raw, output, ["example"])

    def test_mixed_annotations_convert_and_export_verified_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "raw/example"
            for folder in ("images", "labels"):
                (dataset / "train" / folder).mkdir(parents=True)
            (dataset / "data.yaml").write_text("names: [apple, tomato]\n")
            polygon = "1 .125 .25 .625 .25 .125 .75"
            original_box = "0 .75 .75 .125 .125"
            rows = {
                "mixed": f"{original_box}\n{polygon}\n",
                "duplicate": polygon + "\n" + polygon + "\n",
                "invalid_class": polygon.replace("1 ", "2 ", 1),
                "nonfinite": "1 nan .1 .2 .3 .4 .5",
                "out_of_range": "1 -.1 .1 .2 .3 .4 .5",
                "collinear": "1 .1 .1 .2 .2 .3 .3",
                "repeated_vertex": "1 .1 .1 .1 .1 .2 .3 .3 .2",
                "crossing": "1 .1 .1 .9 .9 .1 .9 .8 .1",
                "unpaired": "1 .1 .1 .8 .1 .2 .8 .4",
                "not_numeric": "1 .1 word .2 .3 .4 .5",
                "collision": polygon + "\n1 .375 .5 .5 .5",
                "withheld": polygon + "\ninvalid",
            }
            for name, text in rows.items():
                Image.new("RGB", (120, 80)).save(dataset / "train/images" / f"{name}.png")
                (dataset / "train/labels" / f"{name}.txt").write_text(text)
            output = root / "clean"
            [summary] = clean(dataset.parent, output, ["example"])
            self.assertEqual(summary["detected_polygons"], 12)
            self.assertEqual(summary["converted_polygons"], 5)
            self.assertEqual(summary["recovered_images"], 2)
            self.assertEqual(summary["remaining_invalid_annotations"], 10)
            self.assertEqual(summary["original_bounding_boxes"], 2)
            self.assertEqual(summary["retained_converted_boxes"], 2)
            self.assertEqual(summary["retained_boxes"], 3)
            self.assertEqual(summary["removed_duplicate_rows"], 1)
            self.assertEqual((dataset / "train/labels/mixed.txt").read_text(), rows["mixed"])
            emitted = output / "datasets/example/train/labels"
            self.assertEqual((emitted / "mixed.txt").read_text(),
                             "0 0.75 0.75 0.125 0.125\n1 0.375 0.5 0.5 0.5\n")
            self.assertEqual(sorted(path.stem for path in emitted.glob("*.txt")), ["duplicate", "mixed"])
            with (output / "structural_audit.csv").open(newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["status"], "passed")
            with (output / "class_distribution.csv").open(newline="") as stream:
                self.assertEqual([row["retained_boxes"] for row in csv.DictReader(stream)], ["1", "2"])
            with ZipFile(export_reports(output)) as zipped:
                self.assertIsNone(zipped.testzip())
                self.assertIn("report.md", zipped.namelist())
                self.assertIn("class_distribution.csv", zipped.namelist())
                self.assertEqual(sum(name.startswith("previews/") for name in zipped.namelist()), 2)
                self.assertFalse(any(name.startswith("datasets/") for name in zipped.namelist()))

    def test_corrupt_and_unsafe_members_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "backup.zip"
            restored = root / "restored"
            with ZipFile(archive, "w", compression=ZIP_STORED) as zipped:
                zipped.writestr("data.yaml", "testcontent")
            archive.write_bytes(archive.read_bytes().replace(b"testcontent", b"bad-content"))
            with patch.object(ZipFile, "extractall") as extract:
                with self.assertRaises((ValueError, BadZipFile)):
                    resolve_raw(root / "raw", archive, restored, ["example"])
                extract.assert_not_called()
            self.assertFalse(restored.exists())
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("../escaped.txt", "content")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                resolve_raw(root / "raw", archive, restored, ["example"])
            self.assertFalse((root / "escaped.txt").exists())
