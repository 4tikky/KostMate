"""Focused checks for diagnostic selection, threshold boundaries and output provenance."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.diagnostic_dataset import NAMES, dataset_audit, pick_validation, prepare_inputs
from scripts.prepare_dataset import digest
from scripts.model_diagnostics import (BASELINE, OUTPUT_SHAPE, detection_comparison, from_raw,
                                       load_capture, verify_artifacts, worker_rows)


class DiagnosticsTest(unittest.TestCase):
    def test_validation_sampling_uses_distinct_groups_for_all_classes_and_reports_shortfall(self):
        rows = [
            dict(file=f"{cls}-{group}.png", split="val", group=f"{cls}-{group}", dataset=f"source-{group}",
                 augmented="False", evaluation_lineage="verified_original", sha256=f"{cls}-{group}")
            for cls in range(12) for group in range(2)
        ]
        rows.append(dict(rows[0], file="copy.png", sha256="different file in same group", augmented="True",
                         evaluation_lineage="known_augmented"))
        labels = {row["file"]: [(int(row["group"].split("-")[0]), .5, .5, .5, .5)] for row in rows}
        selected, coverage = pick_validation(rows, labels, per_class=4)
        self.assertEqual(len(selected), 24)
        self.assertNotIn("copy.png", selected)
        self.assertTrue(all(entry["available_groups"] == entry["sampled_groups"] == 2 for entry in coverage.values()))
        self.assertEqual(pick_validation(list(reversed(rows)), labels, 4), (selected, coverage))

    def test_preparation_keeps_fixtures_and_real_images_separate_and_accepts_optional_yolo_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture, external = root / "fixture", root / "external"
            fixture.mkdir()
            external.mkdir()
            Image.new("RGB", (10, 10), "red").save(external / "case.png")
            (external / "case.txt").write_text("0 .5 .5 .2 .2\n")
            Image.new("RGB", (15, 10), "blue").save(fixture / "channels.png")
            manifest = prepare_inputs(root / "inputs", external=external, fixtures=fixture)
            external_row, fixture_row = manifest["cases"]
            self.assertEqual([external_row["cohort"], fixture_row["cohort"]], ["external", "fixture"])
            self.assertEqual(external_row["labels"][0][0], 0)
            self.assertIsNone(fixture_row["labels"])
            self.assertTrue((root / "inputs/images" / fixture_row["image"]).is_file())

    def test_dataset_audit_writes_source_counts_leakage_candidates_and_manual_previews(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = []
            for split in ("train", "val"):
                filename = f"{split}.png"
                image = root / "images" / split / filename
                label = root / "labels" / split / f"{split}.txt"
                image.parent.mkdir(parents=True)
                label.parent.mkdir(parents=True)
                Image.new("RGB", (80, 60), "white").save(image)
                label.write_text("0 .5 .5 .4 .4\n1 .2 .2 .15 .15\n")
                records.append(dict(file=filename, split=split, group=split, dataset="fixture",
                                    sha256=digest(image), augmented="False", inclusion_basis="fixture",
                                    evaluation_lineage="verified_original"))
            output = root / "audit"
            with patch("scripts.diagnostic_dataset.verify_approved", return_value=(records, NAMES)):
                dataset_audit(root, output)
            summary = json.loads((output / "audit_summary.json").read_text())
            self.assertEqual(summary["class_groups_by_split"]["val"]["apple"], 1)
            self.assertEqual(summary["cross_split_visual_candidate_groups"], 1)
            self.assertIn("apple,banana", (output / "cooccurrence.csv").read_text())
            self.assertTrue((output / "review_previews/val.jpg").is_file())

    def test_box_matching_and_worker_cutoff_keep_handles_and_drop_clipped_boxes(self):
        raw = np.zeros(OUTPUT_SHAPE, np.float32)
        raw[0, 0] = [20, 30, 100, 120, .15, 0]
        raw[0, 1] = [-50, -50, -10, -10, .8, 1]
        transform = (1, 0, 0, 640, 640)
        detections, dropped = from_raw(raw, transform, .15)
        self.assertEqual(dropped, 1)
        self.assertEqual(detections[0][1], (20, 30, 100, 120))
        self.assertEqual(from_raw(raw, transform, .25)[0], [])
        alternate = [(2, detections[0][1], .15), *detections]
        result = detection_comparison(detections, alternate)
        self.assertEqual(result["matches"][0]["b_index"], 1)
        self.assertEqual(result["unmatched_b"], [0])
        self.assertEqual(len(worker_rows([{"detectedClass": "apple", "confidence": float(np.float32(.15)),
                                           "bounds": {"x": .1, "y": .1, "width": .2, "height": .2}}],
                                         transform, .15)), 1)

    def test_checkpoint_receipt_checked_before_checkpoint_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model, checkpoint, receipt = (root / name for name in ("best.onnx", "best.pt", "metadata.json"))
            receipt.write_text(json.dumps({"best_pt_sha256": "expected"}))
            with patch("scripts.model_diagnostics.digest", side_effect=[BASELINE, "wrong"]), \
                 patch("scripts.model_diagnostics.verify", return_value={}):
                with self.assertRaisesRegex(ValueError, "best.pt does not match"):
                    verify_artifacts(model, checkpoint, receipt)

    def test_browser_capture_rejects_nonidentical_input_before_tensor_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "case-1.json").write_text(json.dumps({"sha256": BASELINE, "imageSha256": "wrong"}))
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_capture(root, {"id": "case-1", "sha256": "expected"}, BASELINE)


if __name__ == "__main__":
    unittest.main()
