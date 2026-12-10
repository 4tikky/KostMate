import importlib.util
import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.common import read_yaml, write_csv
from scripts.model_evaluation import extract_metrics, match_boxes
from scripts.model_export import compare_detections, decode_end_to_end, inspect_onnx
from scripts.model_training import (
    checkpoint_plan, dataset_counts, initialize_reports, restore_approved, resume_options,
    runtime_yaml, sync_experiment, train_experiment, validate_training, verify_approved,
)
from scripts.prepare_dataset import MANIFEST, approval_digest, digest


def approved_fixture(folder):
    rows = []
    for i, split in enumerate(("train", "val", "test")):
        photo = folder / "images" / split / f"photo{i}.png"
        label = folder / "labels" / split / f"photo{i}.txt"
        photo.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        Image.new("RGB", (16, 12), (i * 100, 0, 0)).save(photo)
        label.write_text(f"{i % 2} .5 .5 .25 .25\n")
        rows.append(dict(file=photo.name, dataset="fixture", source_split=split, source_image=photo.name,
                         group=f"g{i}", split=split, augmented=False, sha256=digest(photo),
                         label_sha256=digest(label), boxes=1, inclusion_basis="accepted_public_source_annotations",
                         evaluation_lineage="unverified"))
    (folder / "data.yaml").write_text("names: [toothbrush, apple]\n")
    (folder / "review_config.yaml").write_text("{}\n")
    write_csv(folder / "dataset_manifest.csv", MANIFEST, rows)
    checksum = approval_digest(folder)
    (folder / "approval.json").write_text(json.dumps({"approved_digest": checksum}))
    return dict(sha256=checksum, groups=3, splits=dataset_counts(rows))


def config():
    return read_yaml(Path(__file__).resolve().parents[1] / "configs/phase3.yaml")["training"]


class ModelTrainingTest(unittest.TestCase):
    def test_restore_verify_and_copy_immutable_dataset_class_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "original"
            spec = approved_fixture(fixture)
            archive = root / "approved.zip"
            with ZipFile(archive, "w") as zipped:
                for path in fixture.rglob("*"):
                    if path.is_file():
                        zipped.write(path, path.relative_to(root))
            restored = restore_approved(root / "restored", archive, spec, ("apple", "toothbrush"))
            rows, names = verify_approved(restored, spec, ("apple", "toothbrush"))
            self.assertEqual(names, {0: "toothbrush", 1: "apple"})
            working = runtime_yaml(restored, root / "runtime", rows, names)
            self.assertEqual(read_yaml(working)["path"], str(root / "runtime"))
            self.assertEqual(read_yaml(working)["names"], names)
            (working.parent / "labels/train/photo0.txt").write_text("0 .2 .2 .1 .1\n")
            self.assertEqual(approval_digest(restored), spec["sha256"])
            declared_wrong = {**spec, "groups": 9}
            with self.assertRaisesRegex(ValueError, "counts differ"):
                verify_approved(restored, declared_wrong, names.values())
            (restored / "labels/train/photo0.txt").write_text("0 .2 .2 .1 .1\n")
            with self.assertRaisesRegex(ValueError, "verification failed"):
                verify_approved(restored, spec, names.values())

    def test_archive_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bad.zip"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("../escape.txt", "file")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                restore_approved(root / "new", archive, {}, ())
            self.assertFalse((root / "escape.txt").exists())

    def test_configuration_and_resume_checkpoint_discovery(self):
        baseline = config()
        self.assertEqual(validate_training(baseline, baseline, 1)["batch"], 16)
        with self.assertRaisesRegex(RuntimeError, "GPU"):
            validate_training(baseline, baseline, 0)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate_training(dict(baseline, fake=True), baseline, 1)
        with self.assertRaisesRegex(ValueError, "epochs"):
            validate_training(dict(baseline, epochs=0), baseline, 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local, backup, checkpoint = checkpoint_plan(root / "local", root / "drive", "run-1")
            self.assertIsNone(checkpoint)
            with self.assertRaises(FileExistsError):
                checkpoint_plan(root / "local", root / "drive", "run-1")
            weights = local / "weights"
            weights.mkdir()
            (weights / "last.pt").write_bytes(b"fixture")
            sync_experiment(local, backup)
            resumed, _, checkpoint = checkpoint_plan(root / "fresh", root / "drive", "run-1", resume=True)
            stub = SimpleNamespace(ckpt=dict(epoch=5, optimizer={"state": {}}))
            options = resume_options(stub, checkpoint, root / "data.yaml", resumed, baseline)
            self.assertEqual(options["resume"], str(checkpoint))
            self.assertEqual(options["save_dir"], str(resumed))
            with self.assertRaisesRegex(ValueError, "optimizer"):
                resume_options(SimpleNamespace(ckpt={"epoch": -1}), checkpoint, root, resumed, baseline)

    def test_training_callback_persists_synthetic_artifacts_and_duration(self):
        class FakeYOLO:
            def __init__(self, weights, task):
                self.callbacks = {}
            def add_callback(self, event, callback):
                self.callbacks[event] = callback
            def train(self, **kwargs):
                target = Path(kwargs["project"]) / kwargs["name"]
                (target / "weights").mkdir()
                for weight in ("best.pt", "last.pt"):
                    (target / "weights" / weight).write_bytes(b"fixture")
                (target / "results.csv").write_text("epoch,metric\n1,0.1\n")
                self.callbacks["on_model_save"](SimpleNamespace(save_dir=target))
                self.callbacks["on_train_end"](SimpleNamespace(save_dir=target))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local, backup, _ = checkpoint_plan(root / "local", root / "drive", "run")
            initialize_reports(local, config(), {"ultralytics": "fixture"}, {"sha256": "fixture"})
            train_experiment(FakeYOLO, logging.getLogger("kostmate_fixture"), local, backup, None,
                             root / "data.yaml", config())
            self.assertTrue((backup / "weights/last.pt").exists())
            self.assertTrue((backup / "reports/training_history.csv").exists())
            self.assertEqual(json.loads((backup / "reports/training_attempts.jsonl").read_text())["status"],
                             "completed")

    def test_metrics_align_class_ids_and_match_confusions(self):
        box = SimpleNamespace(mean_results=lambda: (.6, .3, .4, .2), ap_class_index=[1],
                              class_result=lambda i: (.7, .4, .6, .3))
        metrics = SimpleNamespace(box=box, speed={"inference": 3.0})
        aggregate, details = extract_metrics(metrics, "test", {0: "serum", 1: "toothbrush"}, {1: 12})
        self.assertAlmostEqual(aggregate["f1"], .4)
        self.assertEqual(aggregate["inference_ms"], 3.0)
        self.assertIsNone(details[0]["ap50"])
        self.assertEqual(details[1]["ap50"], .6)
        truth = [(0, (0, 0, 10, 10)), (1, (20, 20, 30, 30))]
        boxes = [(1, (0, 0, 10, 10), .7), (1, (25, 25, 35, 35), .6)]
        self.assertEqual({row[2] for row in match_boxes(truth, boxes)}, {"wrong_class", "poor_localization"})

    @unittest.skipUnless(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
                         "install Phase 3 ONNX dependencies")
    def test_onnx_metadata_and_cpu_execution_with_synthetic_graph(self):
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper

        with tempfile.TemporaryDirectory() as tmp:
            node = helper.make_node("TopK", ["scores", "k"], ["sorted_scores", "indices"])
            graph = helper.make_graph([node], "fixture", [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3])],
                                      [helper.make_tensor_value_info("sorted_scores", TensorProto.FLOAT, [1, 2]),
                                       helper.make_tensor_value_info("indices", TensorProto.INT64, [1, 2])],
                                      [helper.make_tensor("k", TensorProto.INT64, [1], [2])])
            model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
            helper.set_model_props(model, {"names": "{0: 'apple'}", "end2end": "True"})
            path = Path(tmp) / "fixture.onnx"
            onnx.save(model, path)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            info = inspect_onnx(session, {"TopK"})
            self.assertEqual(info["inputs"][0]["name"], "scores")
            self.assertEqual(info["postprocessing"], "end_to_end_no_external_nms")
            self.assertEqual(info["exported_names"], {0: "apple"})
            self.assertEqual(session.run(None, {"scores": np.array([[.1, .9, .5]], np.float32)})[1].tolist(), [[1, 2]])
        native = np.array([[[20., 25., 40., 45., .9, 0.]]], np.float32)
        rows = decode_end_to_end(native, (2., 0, 5, 40, 40), .25, {0: "apple"})
        self.assertEqual(rows[0][1], (10., 10., 20., 20.))
        self.assertEqual(compare_detections(rows, rows)["max_box_coordinate_difference_px"], 0)
