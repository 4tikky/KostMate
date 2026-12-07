import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from scripts.common import ROOT
from scripts.download_datasets import extract_zip
from zipfile import ZipFile


class AuditTest(unittest.TestCase):
    def test_pipeline_reports_structural_issues_and_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            source = sandbox / "raw/example"
            for split in ("train", "valid", "test"):
                for directory in ("images", "labels"):
                    (source / split / directory).mkdir(parents=True)
            (source / "data.yaml").write_text("nc: 2\nnames: [Apple, Tomato]\n")
            image = Image.new("RGB", (80, 40), "white")
            ImageDraw.Draw(image).rectangle((8, 4, 24, 35), fill="black")
            image.save(source / "train/images/a.png")
            image.save(source / "valid/images/b.png")
            ImageOps.mirror(image).save(source / "test/images/c.png")
            (source / "train/images/broken.png").write_bytes(b"unreadable")
            (source / "train/labels/a.txt").write_text(
                "0 .5 .5 .3 .3\n0 .5 .5 .3 .3\n1 .5 .5 .3 .3\n"
                "1 .99 .5 .3 .3\n3 .5 .5 .2 .2\n0 .5 .5 0 .1\n"
                "0 nan .5 .2 .2\nnot a box\n")
            (source / "valid/labels/b.txt").write_text("")
            (source / "test/labels/c.txt").write_text("0 .5 .5 .2 .2\n")
            config = sandbox / "sources.yaml"
            config.write_text(
                "sources:\n- id: example\n  url: https://example.invalid\n"
                "  class_mapping:\n    Apple: {target: apple, decision: include}\n")
            output = sandbox / "reports"
            subprocess.run(
                [sys.executable, "-m", "scripts.audit_datasets", "--raw", str(source.parent),
                 "--sources", str(config), "--reports", str(output)],
                cwd=ROOT, env={**os.environ, "XDG_CACHE_HOME": tmp, "MPLCONFIGDIR": tmp}, check=True)

            def rows(file):
                with (output / file).open(newline="") as stream:
                    return list(csv.DictReader(stream))

            summary = rows("dataset_summary.csv")[0]
            self.assertEqual(summary["images"], "4")
            self.assertEqual(summary["readable_images"], "3")
            self.assertEqual(summary["unique_files"], "3")
            self.assertEqual(summary["annotated_images"], "2")
            self.assertEqual(summary["bounding_boxes"], "3")
            self.assertEqual(summary["empty_labels"], "1")
            codes = {row["issue"] for row in rows("data_quality_issues.csv")}
            self.assertTrue({"invalid_class_id", "invalid_coordinates", "zero_area", "malformed_row",
                             "duplicate_annotation", "outside_image", "overlapping_class_boxes",
                             "missing_label", "unreadable_image"}.issubset(codes))
            matches = rows("duplicate_report.csv")
            self.assertEqual(len(matches), 3)
            self.assertTrue(all(row["cross_split"] == "True" and row["match_types"] == "exact+near"
                                for row in matches))
            self.assertEqual(len(list((output / "figures").glob("*.png"))), 6)
            self.assertEqual(len(list((output / "samples").glob("*.png"))), 2)

    def test_zip_escaping_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = folder / "export.zip"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("../escaped.txt", "data")
            with self.assertRaises(ValueError):
                extract_zip(archive, folder / "out")
            self.assertFalse((folder / "escaped.txt").exists())
