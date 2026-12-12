import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from scripts.prepare_v2 import digest
from scripts.v2_benchmark import MODE
from scripts.v2_benchmark_resume import (history, inspect_resume, load_trusted_checkpoint, publish_checkpoint,
                                        restore_resume, resume_benchmark_training)


class BenchmarkResumeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.name = "v2n_finetuned"
        self.source = self.base / "drive" / self.name
        self.recovery = self.base / "recovery"
        self.local = self.base / "runtime" / self.name
        self.pinned = "f" * 64
        self.version = "8.4.231"
        self.options = dict(model="/drive/best.pt", task="detect", epochs=100, batch=16, workers=2,
                            device=0, lr0=.001, optimizer="AdamW", patience=15)
        (self.source / "reports").mkdir(parents=True)
        (self.source / "weights").mkdir()
        (self.source / "reports/training_config.yaml").write_text(yaml.safe_dump(self.options))
        (self.source / "reports/dataset_provenance.json").write_text(json.dumps(dict(sha256=self.pinned, scope=MODE)))
        (self.source / "reports/environment.json").write_text(json.dumps(dict(ultralytics=self.version)))
        (self.source / "results.csv").write_text("epoch,metric\n" + "".join(f"{n},0.6\n" for n in range(1, 13)))
        self.save(self.source / "weights/last.pt", 12)
        self.save(self.source / "weights/best.pt", 8)
        self.save(self.source / "weights/epoch10.pt", 11)
        loader = patch("scripts.v2_benchmark_resume.load_trusted_checkpoint", side_effect=lambda p: json.loads(p.read_text()))
        loader.start()
        self.addCleanup(loader.stop)

    def record(self, completed, **changes):
        args = dict(self.options, device="0", name=self.name, save_dir=f"/content/{self.name}")
        return dict(dict(epoch=completed - 1, train_args=args, version=self.version, ema=True,
                         optimizer={"state": {"0": {"step": 99}}, "param_groups": [{"params": [0], "lr": .0008}]},
                         stopper={"best_epoch": 8, "best_fitness": .6}, train_results={"epoch": list(range(1, completed + 1))}), **changes)

    def save(self, path, completed, **changes):
        path.write_text(json.dumps(self.record(completed, **changes)))

    def inspect(self, **kw):
        return inspect_resume(self.source, self.pinned, self.name, progress=lambda _: None, **kw)

    def test_inspect_and_restore_twelve_epochs_without_changing_backup(self):
        result, config, _ = self.inspect()
        self.assertEqual((result["saved_epoch_index"], result["next_epoch"], config["epochs"]), (11, 13, 100))
        self.assertEqual(result["early_stopping_state"]["best_epoch"], 8)
        self.assertEqual(result["sha256"], digest(self.source / "weights/last.pt"))
        local_last = restore_resume(self.source, self.local, result, progress=lambda _: None)
        self.assertEqual(local_last.read_bytes(), (self.source / "weights/last.pt").read_bytes())
        self.assertEqual((self.local / "results.csv").read_bytes(), (self.source / "results.csv").read_bytes())

    def test_fallback_and_pin_mismatch_preserve_original_history(self):
        last = self.source / "weights/last.pt"
        last.write_bytes(b"corrupt")
        index, _, _ = self.inspect()
        self.assertEqual(index["artifact"], "epoch10.pt")
        self.assertEqual(index["next_epoch"], 12)
        self.assertIn("last.pt", index["rejected_checkpoints"])
        with self.assertRaisesRegex(ValueError, "differs from its pinned"):
            self.inspect(expected_checkpoint_sha256="0" * 64)
        restore_resume(self.source, self.local, index, progress=lambda _: None)
        self.assertEqual(len(history(self.local / "results.csv")[1]), 11)
        saved, = (self.local / "reports").glob("pre_resume_*_results.csv")
        self.assertEqual(saved.read_bytes(), (self.source / "results.csv").read_bytes())
        self.assertEqual(last.read_bytes(), b"corrupt")

    def test_refuses_changed_benchmark_configuration_or_missing_optimizer(self):
        with self.assertRaisesRegex(ValueError, "benchmark SHA-256"):
            inspect_resume(self.source, "0" * 64, self.name, progress=lambda _: None)
        last = self.source / "weights/last.pt"
        self.save(last, 12, train_args=dict(self.record(12)["train_args"], epochs=101))
        with self.assertRaisesRegex(ValueError, "configuration or experiment identity"):
            self.inspect(expected_checkpoint_sha256=digest(last))
        self.save(last, 12, optimizer=None)
        with self.assertRaisesRegex(ValueError, "missing optimizer state"):
            self.inspect(expected_checkpoint_sha256=digest(last))

    def test_failed_transfer_does_not_replace_verified_checkpoint(self):
        source = self.base / "candidate.pt"
        source.write_bytes(b"new checkpoint")
        old = self.base / "backup" / "last.pt"
        old.parent.mkdir()
        old.write_bytes(b"good checkpoint")
        with self.assertRaisesRegex(OSError, "previous copy is preserved"):
            publish_checkpoint(source, old, "0" * 64)
        self.assertEqual(old.read_bytes(), b"good checkpoint")

    def test_failed_native_resume_keeps_original_backup_and_last_verified_epoch(self):
        fixture = self
        class FakeYOLO:
            def __init__(self, path, task):
                self.ckpt = json.loads(Path(path).read_text())
                self.callbacks = {}

            def add_callback(self, event, callback):
                self.callbacks[event] = callback

            def train(self, **args):
                if args["resume"] != str(fixture.local / "weights/last.pt"):
                    raise AssertionError("The existing resume helper did not supply last.pt")
                trainer = SimpleNamespace(save_dir=fixture.local, resume=True, start_epoch=12, epochs=100,
                                          scheduler=SimpleNamespace(last_epoch=11), data={},
                                          stopper=SimpleNamespace(best_epoch=8, best_fitness=.6),
                                          optimizer=SimpleNamespace(state={0: 1}, param_groups=[{"lr": .0008}]))
                self.callbacks["on_pretrain_routine_end"](trainer)
                with (fixture.local / "results.csv").open("a") as stream:
                    stream.write("13,0.6\n")
                fixture.save(fixture.local / "weights/last.pt", 13)
                self.callbacks["on_model_save"](trainer)
                (fixture.local / "weights/last.pt").write_bytes(b"partial invalid checkpoint")
                raise RuntimeError("GPU disconnected")

        cuda = SimpleNamespace(is_available=lambda: True)
        source_hash = digest(self.source / "weights/last.pt")
        published = []

        def external_failure_after_local_save(local, destination, status):
            if status == "checkpoint":
                receipt = json.loads((destination / "resume_checkpoint.json").read_text())
                self.assertEqual(receipt["completed_epochs"], 13)
                self.assertEqual(receipt["last_sha256"], digest(destination / "weights/last.pt"))
                published.append(receipt["completed_epochs"])

        with patch("scripts.v2_benchmark_resume.environment_info", return_value={"ultralytics": self.version}), \
                patch("scripts.v2_benchmark_resume.development_runtime", return_value=(self.base / "data.yaml", {})):
            with self.assertRaisesRegex(RuntimeError, "GPU disconnected"):
                resume_benchmark_training(FakeYOLO, SimpleNamespace(cuda=cuda), SimpleNamespace(__version__=self.version),
                                          bundle=self.base / "bundle", source=self.source, local=self.local,
                                          recovery=self.recovery, runtime=self.base / "data", expected=self.pinned,
                                          progress=lambda _: None, external_backup=external_failure_after_local_save)
        self.assertEqual(published, [13])
        self.assertEqual(digest(self.source / "weights/last.pt"), source_hash)
        self.assertEqual(json.loads((self.recovery / "weights/last.pt").read_text())["epoch"], 12)
        receipt = json.loads((self.recovery / "resume_checkpoint.json").read_text())
        self.assertEqual(receipt["completed_epochs"], 13)
        self.assertEqual(receipt["last_sha256"], digest(self.recovery / "weights/last.pt"))
        self.assertFalse((self.recovery / "resume_completed.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch checkpoint reader")
    def test_cpu_reader_loads_torch_archive(self):
        import torch

        fixture = self.base / "torch-fixture.pt"
        torch.save({"tensor": torch.zeros(3), "epoch": 11}, fixture)
        result = load_trusted_checkpoint(fixture)
        self.assertEqual(result["epoch"], 11)
        self.assertEqual(result["tensor"].device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
