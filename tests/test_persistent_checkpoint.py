import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import yaml

from scripts.checkpoint_storage import (MARKER, RECEIPT, TARGET, KaggleCheckpointStore, S3CheckpointStore, save_json)
from scripts.persistent_checkpoint import FILE_LIMITS, MANIFEST, PersistentCheckpointBackup, restore_bundle
from scripts.prepare_dataset import digest
from scripts.v2_benchmark import MODE
from scripts.v2_benchmark_resume import inspect_resume


class FakeKaggle(KaggleCheckpointStore):
    def __init__(self):
        super().__init__("fixture/private-checkpoints", "fixture-secret", polls=3, pause=0, progress=lambda _: None)
        self.versions = [{TARGET: json.dumps(MARKER).encode()}]
        self.uploads = 0
        self.lose_ack = False
        self.corrupt_new_version = False
        self.missed_lists = 0

    def api(self, action, *args):
        if action == "state":
            return {"version": len(self.versions)}
        if action == "list":
            if int(args[0]) > 1 and self.missed_lists > 0:
                self.missed_lists -= 1
                raise RuntimeError("not ready")
            return {"files": list(self.versions[int(args[0]) - 1])}
        if action == "download":
            version, name, target = args
            (target / name).write_bytes(self.versions[int(version) - 1][name])
            return {"ok": True}
        if action == "upload":
            self.uploads += 1
            folder, _ = args
            files = {path.name: path.read_bytes() for path in folder.iterdir() if path.name != "dataset-metadata.json"}
            if self.corrupt_new_version:
                artifact = next(name for name in files if name not in {TARGET, RECEIPT})
                files[artifact] = b"invalid remote bytes"
            self.versions.append(files)
            if self.lose_ack:
                raise RuntimeError("ack unavailable")
            return {"ok": True}
        raise AssertionError(action)


class PersistentCheckpointTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.expected = "b" * 64
        loader = patch("scripts.persistent_checkpoint.load_trusted_checkpoint", side_effect=lambda p: json.loads(p.read_text()))
        loader.start()
        self.addCleanup(loader.stop)

    def run_folder(self, model, parent="run"):
        local = self.root / parent / model
        (local / "reports").mkdir(parents=True)
        (local / "weights").mkdir()
        config = dict(task="detect", model=f"/private/{model}-base.pt", epochs=100, device=0,
                      batch=16, workers=2, lr0=.001, optimizer="AdamW")
        (local / "reports/training_config.yaml").write_text(yaml.safe_dump(config))
        save_json(local / "reports/dataset_provenance.json", {"sha256": self.expected, "scope": MODE})
        save_json(local / "reports/environment.json", {"ultralytics": "8.4.231", "fixture_secret": "must stay local"})
        (local / "protected_test.jpg").write_bytes(b"must not leave the runtime")
        (local / "kaggle.json").write_text("credentials stay local")
        return local, config

    def epoch(self, local, config, epoch, best=None):
        def checkpoint(count):
            return dict(epoch=count - 1, version="8.4.231", ema=True, stopper={"best_epoch": count},
                        train_args=dict(config, device="0", name=local.name, save_dir=str(local)),
                        optimizer={"state": {"0": {"step": count}}, "param_groups": [{"params": [0], "lr": .0009}]})
        (local / "results.csv").write_text("epoch,metric\n" + "".join(f"{n},.7\n" for n in range(1, epoch + 1)))
        save_json(local / "weights/last.pt", checkpoint(epoch))
        save_json(local / "weights/best.pt", checkpoint(best or epoch))

    def test_kaggle_probe_readback_and_ambiguous_upload_does_not_duplicate_version(self):
        store = FakeKaggle()
        store.lose_ack = True
        store.missed_lists = 1
        probe = store.preflight()
        self.assertTrue(store.verified)
        self.assertEqual(store.uploads, 1)
        self.assertEqual(probe["location"], "fixture/private-checkpoints/2")
        other = FakeKaggle()
        other.versions[0]["images.zip"] = b"not dedicated"
        with self.assertRaisesRegex(ValueError, "dedicated private"):
            other.preflight()
        self.assertEqual(other.uploads, 0)
        self.assertFalse(other.verified)

    def test_periodic_and_completion_bundles_preserve_original_optimizer_for_both_models(self):
        store = FakeKaggle()
        with self.assertRaisesRegex(ValueError, "preflight"):
            PersistentCheckpointBackup(store, self.expected, "v2n_finetuned")
        store.preflight()
        for model in ("v2n_finetuned", "v2s_comparison"):
            local, config = self.run_folder(model)
            backup = PersistentCheckpointBackup(store, self.expected, model, progress=lambda _: None)
            initial_uploads = store.uploads
            for epoch in (4, 5, 6):
                self.epoch(local, config, epoch, best=4)
                backup(local, None, "checkpoint")
            self.assertEqual(store.uploads - initial_uploads, 1)
            artifact, _ = store.download(self.root / f"download-{model}", model=model)
            restored = self.root / model
            receipt = restore_bundle(artifact, restored, self.expected, model=model)
            self.assertEqual(receipt["completed_epochs"], 5)
            self.assertTrue(receipt["optimizer_backed"])
            self.assertFalse(receipt["training_completed"])
            self.assertNotIn("fixture_secret", (restored / "reports/environment.json").read_text())
            with patch("scripts.v2_benchmark_resume.load_trusted_checkpoint", side_effect=lambda p: json.loads(p.read_text())):
                resumed, _, _ = inspect_resume(restored, self.expected, model, progress=lambda _: None)
            self.assertEqual(resumed["next_epoch"], 6)
            (local / "weights/last.pt").write_bytes(b"trainer stripped optimizer at normal completion")
            backup(local, None, "completed")
            done, _ = store.download(self.root / f"done-{model}", model=model)
            with ZipFile(done) as archive:
                self.assertEqual(set(archive.namelist()), {*FILE_LIMITS, MANIFEST})
                self.assertEqual(json.loads(archive.read("weights/last.pt"))["epoch"], 5)
            final = restore_bundle(done, self.root / f"final-{model}", self.expected, model=model)
            self.assertTrue(final["training_completed"])
            self.assertEqual(final["completed_epochs"], 6)

    def test_failed_new_upload_leaves_the_previous_version_restorable(self):
        store = FakeKaggle()
        store.preflight()
        local, config = self.run_folder("v2s_comparison")
        backup = PersistentCheckpointBackup(store, self.expected, local.name, progress=lambda _: None)
        self.epoch(local, config, 5)
        backup(local, None, "checkpoint")
        prior = backup.remote
        store.corrupt_new_version = True
        self.epoch(local, config, 10)
        with self.assertRaisesRegex(RuntimeError, "not verified"):
            backup(local, None, "checkpoint")
        self.assertEqual(backup.remote, prior)
        log = (local / "reports/external_backup.jsonl").read_text().splitlines()
        self.assertEqual(len(log), 1)
        _, receipt = store.download(self.root / "backup-recovered", model=local.name)
        self.assertEqual(receipt["location"], prior["location"])
        self.assertEqual(receipt["sha256"], prior["sha256"])

    def test_archive_rejects_extra_files_and_benchmark_mismatch(self):
        store = FakeKaggle()
        store.preflight()
        local, config = self.run_folder("v2n_finetuned")
        self.epoch(local, config, 5)
        PersistentCheckpointBackup(store, self.expected, local.name, progress=lambda _: None)(local, None, "checkpoint")
        artifact, _ = store.download(self.root / "archive")
        with self.assertRaisesRegex(ValueError, "different benchmark"):
            restore_bundle(artifact, self.root / "rejected", "a" * 64)
        with ZipFile(artifact, "a") as archive:
            archive.writestr("../protected.jpg", "extra")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            restore_bundle(artifact, self.root / "extra", self.expected)
        self.assertFalse((self.root / "protected.jpg").exists())

    def test_s3_alternative_writes_immutable_objects_and_confirms_readback(self):
        class S3:
            objects = {}

            def get_public_access_block(self, **kwargs):
                return {"PublicAccessBlockConfiguration": {key: True for key in (
                    "BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")}}

            def put_object(self, *, Bucket, Key, Body, IfNoneMatch, Metadata):
                assert IfNoneMatch == "*" and Key not in self.objects
                self.objects[Key] = (Body.read(), Metadata)

            def get_object(self, *, Bucket, Key):
                content, metadata = self.objects[Key]
                return {"ContentLength": len(content), "Body": io.BytesIO(content), "Metadata": metadata}

        store = S3CheckpointStore(S3(), "fixture", progress=lambda _: None)
        self.assertTrue(store.preflight()["location"].startswith("s3://fixture/"))
        self.assertTrue(store.verified)
        local, config = self.run_folder("v2s_comparison")
        self.epoch(local, config, 5)
        backup = PersistentCheckpointBackup(store, self.expected, local.name, progress=lambda _: None)
        backup(local, None, "checkpoint")
        key = backup.remote["location"].removeprefix("s3://fixture/")
        path, remote = store.download(self.root / "s3-download", key=key)
        self.assertEqual(digest(path), remote["sha256"])
        self.assertEqual(restore_bundle(path, self.root / "s3-restored", self.expected)["completed_epochs"], 5)


if __name__ == "__main__":
    unittest.main()
