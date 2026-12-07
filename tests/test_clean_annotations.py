import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from PIL import Image

from scripts.clean_annotations import clean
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
