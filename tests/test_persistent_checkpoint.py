import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import yaml

from scripts.checkpoint_storage import (MARKER, RECEIPT, TARGET, KaggleCheckpointStore, KaggleFailure,
                                        S3CheckpointStore, save_json)
from scripts.kaggle_checkpoint_api import read_exact
from scripts.persistent_checkpoint import (FILE_LIMITS, MANIFEST, PersistentCheckpointBackup,
                                           package_existing_checkpoint, recover_extracted_kaggle,
                                           restore_bundle, retry_publication)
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
        if action in {"state", "diagnose"}:
            return {"version": len(self.versions), "dataset_status": "ready"}
        if action == "list":
            if int(args[0]) > len(self.versions):
                raise KaggleFailure("list: HTTP 404")
            if int(args[0]) > 1 and self.missed_lists > 0:
                self.missed_lists -= 1
                raise RuntimeError("not ready")
            return {"files": list(self.versions[int(args[0]) - 1])}
        if action == "download":
            version, name, target = args
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.versions[int(version) - 1][name])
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
        saved, = (local.parent / "checkpoint-archives").glob("*e010*.zip")
        self.assertTrue(saved.with_suffix(".local.json").is_file())
        store.corrupt_new_version = False
        retried = retry_publication(store, saved, self.expected, model=local.name, progress=lambda _: None)
        self.assertEqual(retried["sha256"], digest(saved))
        self.assertTrue(retried["file"].endswith(".zip.bin"))
        previous_uploads = store.uploads
        self.assertEqual(retry_publication(store, saved, self.expected, model=local.name, progress=lambda _: None), retried)
        self.assertEqual(store.uploads, previous_uploads)

    def test_kaggle_waits_for_delayed_files_with_bounded_backoff_and_diagnostics(self):
        class DelayedKaggle(FakeKaggle):
            def __init__(self):
                super().__init__()
                self.hidden = 3
                self.polls, self.pause, self.max_pause = 5, 2, 3

            def api(self, action, *args):
                if action == "state":
                    return {"version": 1}
                if action == "list" and int(args[0]) == 2 and self.hidden:
                    self.hidden -= 1
                    raise KaggleFailure("list: HTTP 404")
                return super().api(action, *args)

        store = DelayedKaggle()
        logs = []
        store.progress = logs.append
        with patch("scripts.checkpoint_storage.time.sleep") as wait:
            receipt = store.preflight()
        self.assertEqual([call.args[0] for call in wait.call_args_list], [2, 3, 3])
        self.assertEqual(sum("HTTP 404" in line for line in logs), 3)
        self.assertEqual(receipt["location"], "fixture/private-checkpoints/2")
        report = store.describe(versions=1, version=2)
        self.assertEqual(report["dataset_status"], "ready")
        self.assertEqual(report["versions"][0]["checkpoint_receipt"]["sha256"], receipt["sha256"])

    def test_sdk_readback_accepts_only_the_expected_direct_or_wrapped_filename(self):
        class API:
            def dataset_download_file(self, reference, name, *, path, **options):
                self.options = reference, options
                with ZipFile(Path(path) / (name + ".zip"), "w") as archive:
                    archive.writestr(name, b"fixture bytes")

        api = API()
        self.assertEqual(read_exact(api, "fixture/private-checkpoints/4", "artifact.zip.bin", self.root)["transport"], "wrapped")
        self.assertEqual((self.root / "artifact.zip.bin").read_bytes(), b"fixture bytes")
        self.assertEqual(api.options[0], "fixture/private-checkpoints/4")
        self.assertFalse(api.options[1]["unzip"])

        class SignedNameAPI:
            def dataset_download_file(self, reference, name, *, path, **options):
                (Path(path) / "download-response").write_bytes(b"receipt body")

        result = read_exact(SignedNameAPI(), "fixture/private-checkpoints/4", "receipt.json", self.root)
        self.assertEqual(result["transport"], "renamed")
        self.assertEqual((self.root / "receipt.json").read_bytes(), b"receipt body")

        class NestedAPI:
            def dataset_download_file(self, reference, name, *, path, **options):
                target = Path(path) / name
                with ZipFile(target.with_suffix(".pt.zip"), "w") as archive:
                    archive.writestr("last.pt", b"optimizer bytes")

        nested = "legacy/weights/last.pt"
        result = read_exact(NestedAPI(), "fixture/private-checkpoints/4", nested, self.root)
        self.assertEqual(result["transport"], "wrapped")
        self.assertEqual((self.root / nested).read_bytes(), b"optimizer bytes")

    def test_create_epoch_15_archive_and_pause_for_an_explicit_manual_copy(self):
        local, config = self.run_folder("v2n_finetuned")
        self.epoch(local, config, 15, best=12)
        path, checksum = package_existing_checkpoint(local, self.root / "cpu-packaged", self.expected)
        self.assertEqual(checksum, digest(path))
        restored = self.root / "restored" / local.name
        restore_bundle(path, restored, self.expected)
        with patch("scripts.v2_benchmark_resume.load_trusted_checkpoint", side_effect=lambda p: json.loads(p.read_text())):
            resumed, _, _ = inspect_resume(restored, self.expected, local.name, progress=lambda _: None)
        self.assertEqual(resumed["next_epoch"], 16)
        prompts = []
        backup = PersistentCheckpointBackup(None, self.expected, local.name, progress=lambda _: None,
                                            manual_confirm=lambda file, sha: prompts.append((file, sha)) or sha)
        backup(local, None, "checkpoint")
        self.assertEqual(len(prompts), 1)
        file, sha = prompts[0]
        self.assertEqual(digest(file), sha)
        self.assertIsNone(backup.remote)
        self.assertFalse((local / "reports/external_backup.jsonl").exists())

    def test_kaggle_extraction_recovery_and_opaque_probe_use_distinct_verification(self):
        class ExtractingKaggle(FakeKaggle):
            extracts_opaque_files = False

            def api(self, action, *args):
                response = super().api(action, *args)
                if action == "upload":
                    current = self.versions[-1]
                    for name in list(current):
                        if name.endswith(".zip") or self.extracts_opaque_files and name.endswith(".zip.bin"):
                            with ZipFile(io.BytesIO(current.pop(name))) as archive:
                                for member in archive.namelist():
                                    current[f"{Path(name).stem}/{member}"] = archive.read(member)
                return response

        model, epoch = "v2n_finetuned", 15
        local, config = self.run_folder(model)
        self.epoch(local, config, epoch, best=12)
        archive, sha256 = package_existing_checkpoint(local, self.root / "old-backup", self.expected)
        outer = {"file": archive.name, "size": archive.stat().st_size, "sha256": sha256}
        target = ExtractingKaggle()
        upload = self.root / "legacy-upload"
        upload.mkdir()
        save_json(upload / TARGET, MARKER)
        for index in (2, 3):
            target.versions.append({TARGET: json.dumps(MARKER).encode(), f"probe-{index}.json": b"old JSON probe"})
        save_json(upload / RECEIPT, dict(outer, schema=1))
        (upload / archive.name).write_bytes(archive.read_bytes())
        target.api("upload", upload, "legacy ZIP")
        self.assertNotIn(archive.name, target.versions[3])
        self.assertIn(f"{archive.stem}/weights/last.pt", target.versions[3])
        with self.assertRaisesRegex(ValueError, "expected checkpoint receipt|Expected target"):
            target.read_version(4, self.root / "not-an-intact-archive")

        recovered = self.root / "recovered-v4" / model
        receipt = recover_extracted_kaggle(target, 4, recovered, self.expected, model=model, epoch=epoch,
                                            archive_receipt=outer, progress=lambda _: None)
        self.assertEqual(receipt["verification"], "extracted_files_sha256")
        self.assertFalse(receipt["original_archive_bytes_verified"])
        self.assertEqual(receipt["next_epoch"], 16)
        self.assertEqual(receipt["original_archive_receipt"]["sha256"], sha256)
        with patch("scripts.v2_benchmark_resume.load_trusted_checkpoint", side_effect=lambda p: json.loads(p.read_text())):
            resumed, _, _ = inspect_resume(recovered, self.expected, model, progress=lambda _: None,
                                            expected_checkpoint_sha256=receipt["last_sha256"])
        self.assertEqual(resumed["next_epoch"], 16)

        probe = target.preflight()
        self.assertTrue(target.verified)
        self.assertTrue(probe["file"].endswith(".zip.bin"))
        self.assertEqual(set(target.versions[4]), {TARGET, RECEIPT, probe["file"]})
        fresh, fresh_sha = package_existing_checkpoint(recovered, self.root / "opaque-repack", self.expected)
        remote = retry_publication(target, fresh, self.expected, model=model, progress=lambda _: None)
        self.assertEqual(remote["sha256"], fresh_sha)
        self.assertEqual(remote["file"], fresh.name + ".bin")

        content_sniffing_target = ExtractingKaggle()
        content_sniffing_target.extracts_opaque_files = True
        with self.assertRaisesRegex(RuntimeError, "backup was not verified"):
            content_sniffing_target.preflight()
        self.assertFalse(content_sniffing_target.verified)

        target.versions[3][f"{archive.stem}/weights/last.pt"] = b"different optimizer bytes"
        invalid = self.root / "invalid" / model
        with self.assertRaisesRegex(ValueError, "Extracted file failed.*weights/last.pt"):
            recover_extracted_kaggle(target, 4, invalid, self.expected, model=model, epoch=epoch,
                                     archive_receipt=outer, progress=lambda _: None)
        self.assertFalse(invalid.exists())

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
