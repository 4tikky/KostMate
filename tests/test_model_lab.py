import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_v2 import deterministic_json, digest
from scripts.v2_benchmark import MODE
from scripts.verify_model_lab import BENCHMARK, MODELS, verify_package, verify_phase8c


class ModelLabReceiptTest(unittest.TestCase):
    def test_phase8c_lists_every_missing_original_in_the_intake_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            with self.assertRaises(FileNotFoundError) as error:
                verify_phase8c(path)
            for name in ("v2n_finetuned.onnx", "v2s_comparison.onnx", "export_receipt.json", "parity_results.json",
                         "raw_parity_results.json", "selection.json", "benchmark_comparison.json"):
                self.assertIn(str(path / name), str(error.exception))
            self.assertFalse((path / "model-lab-receipt.json").exists())

    def test_checks_export_hashes_and_independently_pinned_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            checkpoints, models = {}, {}
            for index, name in enumerate(MODELS, 1):
                graph = path / f"{name}.onnx"
                graph.write_bytes(f"fixture graph {index}".encode())
                checkpoint_hash = str(index) * 64
                checkpoints[name] = dict(checkpoint_sha256=checkpoint_hash, split="val", mode=MODE,
                                         benchmark_sha256=BENCHMARK)
                models[name] = dict(onnx_sha256=digest(graph), best_pt_sha256=checkpoint_hash)

            selection = dict(mode=MODE, benchmark_sha256=BENCHMARK, selection_metric="val_map50_95",
                             selected_v2=MODELS[1], checkpoints=checkpoints)
            pinned = hashlib.sha256(deterministic_json(selection)).hexdigest()
            frozen = path / "frozen.json"
            frozen.write_text(json.dumps(dict(selection, sha256=pinned)))
            exports = path / "export_receipt.json"
            exports.write_text(json.dumps(dict(models=models)))
            with patch("scripts.verify_model_lab.verify", side_effect=lambda graph: dict(sha256=digest(graph))):
                receipt = verify_package(path, frozen, pinned)
                self.assertEqual(set(receipt["models"]), set(MODELS))
                self.assertEqual(receipt["models"][MODELS[1]]["checkpoint_sha256"], "2" * 64)
                with self.assertRaisesRegex(ValueError, "selection SHA-256"):
                    verify_package(path, frozen, "0" * 64)
                with self.assertRaisesRegex(ValueError, "original v2n_finetuned pin"):
                    verify_package(path, frozen, pinned, checkpoint_pins={MODELS[0]: "0" * 64, MODELS[1]: "2" * 64})
                models[MODELS[1]]["best_pt_sha256"] = "a" * 64
                exports.write_text(json.dumps(dict(models=models)))
                with self.assertRaisesRegex(ValueError, "lineage"):
                    verify_package(path, frozen, pinned)
                models[MODELS[1]]["best_pt_sha256"] = "2" * 64
                exports.write_text(json.dumps(dict(models=models)))
                (path / f"{MODELS[1]}.onnx").write_bytes(b"tampered graph")
                with self.assertRaisesRegex(ValueError, "lineage"):
                    verify_package(path, frozen, pinned)
