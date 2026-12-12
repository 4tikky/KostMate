"""Allowlisted, verifiable experiment snapshots released only after remote read-back."""

import json
import re
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.checkpoint_storage import ARTIFACT, MARKER, RECEIPT, TARGET, legacy_directory, read_receipt, save_json
from scripts.common import read_yaml
from scripts.prepare_dataset import digest
from scripts.v2_benchmark import MODE
from scripts.v2_benchmark_resume import check_state, history, load_trusted_checkpoint

MODELS = {"v2n_finetuned", "v2s_comparison"}
FILE_LIMITS = {"weights/last.pt": 128 * 1024 * 1024, "weights/best.pt": 128 * 1024 * 1024,
               "results.csv": 1024 * 1024, "reports/training_config.yaml": 64 * 1024,
               "reports/dataset_provenance.json": 64 * 1024, "reports/environment.json": 64 * 1024,
               "resume_checkpoint.json": 64 * 1024}
MANIFEST = "bundle-receipt.json"
CONFIG_FIELDS = set("model task epochs batch workers device seed imgsz patience amp optimizer lr0 nms mosaic mixup copy_paste hsv_h hsv_s hsv_v degrees translate scale fliplr save save_period val plots deterministic".split())
PROVENANCE_FIELDS = {"sha256", "scope", "initialization_sha256", "git_commit"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint_metadata(local, expected):
    config = read_yaml(local / "reports/training_config.yaml")
    provenance = load_json(local / "reports/dataset_provenance.json")
    environment = load_json(local / "reports/environment.json")
    if (set(config) - CONFIG_FIELDS or set(provenance) - PROVENANCE_FIELDS
            or any(type(value) not in {bool, int, float, str} for value in config.values())
            or any(not re.fullmatch(pattern, provenance.get(key, "")) for key, pattern in
                   (("initialization_sha256", r"[a-f0-9]{64}"), ("git_commit", r"[a-f0-9]{40}")) if key in provenance)):
        raise ValueError("Unexpected training metadata. Keep secrets and custom fields out of checkpoint backups.")
    # Notebook 07 uses a local file (never a credential-bearing URL) for initialization.
    if (not isinstance(config.get("model"), str) or "://" in config["model"] or any(c in config["model"] for c in "?\r\n")
            or config.get("epochs") != 100 or config.get("task") != "detect"
            or not re.fullmatch(r"[a-f0-9]{64}", expected or "")
            or provenance.get("scope") != MODE or provenance.get("sha256") != expected):
        raise ValueError("Checkpoint configuration or frozen benchmark provenance is invalid.")
    clean_environment = {key: environment[key] for key in ("python", "pytorch", "cuda_build", "cudnn", "ultralytics", "gpu")
                         if key in environment}
    if "gpu" in clean_environment:
        clean_environment["gpu"] = [{key: gpu[key] for key in ("index", "name", "vram_gib", "compute_capability") if key in gpu}
                                    for gpu in clean_environment["gpu"]]
    return config, clean_environment


def take_snapshot(local, stage, expected):
    config, environment = fingerprint_metadata(local, expected)
    _, rows = history(local / "results.csv")
    for name in FILE_LIMITS.keys() - {"resume_checkpoint.json"}:
        source = local / name
        if source.is_symlink() or not source.is_file() or not 0 < source.stat().st_size <= FILE_LIMITS[name]:
            raise ValueError(f"Missing, invalid or oversized checkpoint artifact: {name}")
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == "reports/environment.json":
            save_json(target, environment)
        else:
            shutil.copyfile(source, target)
    last = load_trusted_checkpoint(stage / "weights/last.pt")
    epoch = check_state(last, config, environment["ultralytics"], local.name, len(rows))
    if epoch != len(rows):
        raise ValueError("Optimizer checkpoint and training history disagree.")
    best = load_trusted_checkpoint(stage / "weights/best.pt")
    best_epoch = check_state(best, config, environment["ultralytics"], local.name, epoch)
    record = dict(schema=1, experiment=local.name, benchmark_sha256=expected, completed_epochs=epoch,
                  best_epoch=best_epoch, target_epochs=config["epochs"], optimizer_backed=True,
                  early_stopping_state=bool(last.get("stopper")), last_sha256=digest(stage / "weights/last.pt"))
    save_json(stage / "resume_checkpoint.json", record)
    return record


def pack_snapshot(stage, output, record, *, completed):
    receipt = dict(record, training_completed=completed, files={name: digest(stage / name) for name in FILE_LIMITS})
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name in sorted(FILE_LIMITS):
            archive.write(stage / name, name)
        archive.writestr(MANIFEST, json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def validate_receipt(receipt, expected, model):
    if (receipt.get("schema") != 1 or receipt.get("experiment") not in MODELS
            or model is not None and receipt["experiment"] != model
            or receipt.get("benchmark_sha256") != expected or receipt.get("optimizer_backed") is not True
            or type(receipt.get("training_completed")) is not bool
            or type(receipt.get("completed_epochs")) is not int or type(receipt.get("best_epoch")) is not int
            or receipt.get("target_epochs") != 100 or not 1 <= receipt["best_epoch"] <= receipt["completed_epochs"] <= 100
            or not isinstance(receipt.get("files"), dict) or set(receipt["files"]) != set(FILE_LIMITS)
            or any(not isinstance(hash_value, str) or not re.fullmatch(r"[a-f0-9]{64}", hash_value)
                   for hash_value in receipt["files"].values())):
        raise ValueError("Recovery bundle belongs to a different benchmark or experiment, or has an invalid receipt.")


def validate_recovery_metadata(stage, receipt, expected):
    metadata = load_json(stage / "resume_checkpoint.json")
    if any(metadata.get(key) != value for key, value in receipt.items() if key not in {"training_completed", "files"}):
        raise ValueError("Recovery resume metadata differs from its SHA-256 receipt.")
    config, environment = fingerprint_metadata(stage, expected)
    _, rows = history(stage / "results.csv")
    if len(rows) != receipt["completed_epochs"] or digest(stage / "weights/last.pt") != receipt["last_sha256"]:
        raise ValueError("Recovery progress differs from the benchmark checkpoint receipt.")
    return config, environment


def restore_bundle(archive_path, output, expected, *, model=None):
    if output.exists():
        raise FileExistsError("Choose a fresh location for the verified recovery bundle.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".external-restored-", dir=output.parent) as temporary:
        stage = Path(temporary) / "recovery"
        stage.mkdir()
        with ZipFile(archive_path) as archive:
            entries = archive.infolist()
            sizes = FILE_LIMITS | {MANIFEST: 64 * 1024}
            if (len(entries) != len(sizes) or {info.filename for info in entries} != sizes.keys()
                    or any(not 0 < info.file_size <= sizes[info.filename] for info in entries)):
                raise ValueError("Checkpoint archive contains duplicate, unapproved or oversized entries.")
            receipt = json.loads(archive.read(MANIFEST))
            validate_receipt(receipt, expected, model)
            for name in FILE_LIMITS:
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
                if digest(target) != receipt["files"][name]:
                    raise ValueError(f"Recovery bundle SHA-256 mismatch: {name}")
        validate_recovery_metadata(stage, receipt, expected)
        save_json(stage / MANIFEST, receipt)
        if receipt["training_completed"]:
            save_json(stage / "resume_completed.json", load_json(stage / "resume_checkpoint.json"))
        stage.rename(output)
    return receipt


def recover_extracted_kaggle(store, version, output, expected, *, model, epoch, archive_receipt, progress=print):
    """Restore the exact version's extracted files without claiming verification of the missing ZIP."""
    if type(version) is not int or version < 1 or model not in MODELS or output.name != model:
        raise ValueError("Set an exact Kaggle version and the matching experiment output folder.")
    if output.exists():
        raise FileExistsError("Choose a fresh extracted recovery directory.")
    names = set(store.api("list", version)["files"])
    if {TARGET, RECEIPT} - names:
        raise ValueError("The exact Kaggle version is missing its checkpoint target or outer receipt.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extracted-kaggle-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        store.fetch(version, TARGET, scratch)
        if load_json(scratch / TARGET) != MARKER:
            raise ValueError("The remote version is not in the dedicated private checkpoint Dataset.")
        store.fetch(version, RECEIPT, scratch)
        recorded = read_receipt(scratch / RECEIPT)
        if {key: recorded[key] for key in ("file", "size", "sha256")} != archive_receipt:
            raise ValueError("The version's outer receipt differs from the independently recorded ZIP receipt.")
        if not recorded["file"].startswith(f"recovery-{model}-e{epoch:03d}-"):
            raise ValueError("The archive receipt names a different model or epoch.")
        prefix = legacy_directory(names, recorded["file"])
        store.fetch(version, (prefix / MANIFEST).as_posix(), scratch)
        stage = scratch / prefix
        bundle_manifest = stage / MANIFEST
        if not 0 < bundle_manifest.stat().st_size <= 64 * 1024:
            raise ValueError("The extracted bundle receipt exceeds its size limit.")
        receipt = load_json(bundle_manifest)
        validate_receipt(receipt, expected, model)
        if receipt["completed_epochs"] != epoch or receipt["training_completed"] or epoch >= receipt["target_epochs"]:
            raise ValueError("The extracted checkpoint is not the requested interrupted epoch.")
        for name, size_limit in FILE_LIMITS.items():
            store.fetch(version, (prefix / name).as_posix(), scratch)
            file = stage / name
            if not 0 < file.stat().st_size <= size_limit or digest(file) != receipt["files"][name]:
                raise ValueError(f"Extracted file failed its SHA-256 or size check: {name}")
            progress(f"Verified extracted file: {name}")
        config, environment = validate_recovery_metadata(stage, receipt, expected)
        for filename, completed in (("last.pt", epoch), ("best.pt", receipt["best_epoch"])):
            checkpoint = load_trusted_checkpoint(stage / "weights" / filename)
            if check_state(checkpoint, config, environment["ultralytics"], model, epoch) != completed:
                raise ValueError(f"Checkpoint epoch differs from the extracted receipt: {filename}")
            scale = (getattr(checkpoint["ema"], "yaml", {}) or {}).get("scale")
            if scale and scale != {"v2n_finetuned": "n", "v2s_comparison": "s"}[model]:
                raise ValueError(f"Checkpoint model scale differs from the experiment: {filename}")
        report = dict(location=f"{store.dataset}/{version}", experiment=model, benchmark_sha256=expected,
                      completed_epochs=epoch, next_epoch=epoch + 1, last_sha256=receipt["last_sha256"],
                      verification="extracted_files_sha256", original_archive_bytes_verified=False,
                      original_archive_receipt=recorded, files=receipt["files"])
        save_json(stage / "extracted_recovery.json", report)
        stage.rename(output)
    return report


def local_archive(stage, directory, record, *, completed):
    directory.mkdir(parents=True, exist_ok=True)
    model, epoch = record["experiment"], record["completed_epochs"]
    artifact = directory / f"recovery-{model}-e{epoch:03d}-{uuid4().hex}.zip"
    # Publish the local path only after verifying the archive and its internal file hashes.
    with tempfile.TemporaryDirectory(prefix=".local-checkpoint-", dir=directory) as temporary:
        pending = Path(temporary) / artifact.name
        pack_snapshot(stage, pending, record, completed=completed)
        restore_bundle(pending, Path(temporary) / "verification", record["benchmark_sha256"], model=model)
        checksum = digest(pending)
        pending.rename(artifact)
    save_json(artifact.with_suffix(".local.json"), dict(file=artifact.name, sha256=checksum,
                                                       status="local_verified_only", completed_epochs=epoch))
    return artifact, checksum


def package_existing_checkpoint(local, output, expected, *, completed=False):
    """Package an existing optimizer-backed run without invoking the trainer."""
    if local.name not in MODELS:
        raise ValueError("Point to the existing v2n_finetuned or v2s_comparison run folder.")
    with tempfile.TemporaryDirectory(prefix=".existing-checkpoint-") as temporary:
        stage = Path(temporary)
        record = take_snapshot(local, stage, expected)
        return local_archive(stage, output, record, completed=completed)


def retry_publication(store, artifact, expected, *, model=None, progress=print):
    if not ARTIFACT.fullmatch(artifact.name) or not artifact.name.endswith((".zip", ".zip.bin")):
        raise ValueError("Choose the saved recovery archive with its original filename.")
    with tempfile.TemporaryDirectory(prefix=".retry-checkpoint-") as temporary:
        restore_bundle(artifact, Path(temporary) / "verified", expected, model=model)
    checksum = digest(artifact)
    sidecar = artifact.with_suffix(".local.json")
    if sidecar.exists() and load_json(sidecar).get("sha256") != checksum:
        raise ValueError("The saved archive differs from its local SHA-256 receipt.")
    progress(f"Locally verified archive for retry: {artifact} (SHA-256 {checksum}).")
    result = getattr(store, "retry", store.publish)(artifact)
    if result["sha256"] != checksum:
        raise ValueError("Remote publication receipt differs from the local archive.")
    progress(f"External publication verified: {result['location']} (SHA-256 {checksum}).")
    return result


class PersistentCheckpointBackup:
    """Hold the latest optimizer-backed snapshot locally and publish only at the configured milestones."""

    def __init__(self, store, expected, model, *, progress=print, manual_confirm=None):
        if model not in MODELS or (store is None and manual_confirm is None) or (store is not None and not store.verified):
            raise ValueError("Pass the external backup preflight before starting training.")
        if store is not None and manual_confirm is not None:
            raise ValueError("Choose either external publishing or manual checkpoint pauses.")
        self.store, self.expected, self.model = store, expected, model
        self.progress = progress
        self.manual_confirm = manual_confirm
        self.snapshot = None
        self.record = None
        self.remote = None

    def __call__(self, local, _scratch_backup, status):
        if local.name != self.model:
            raise ValueError("The checkpoint belongs to a different experiment.")
        if status == "checkpoint":
            parent = local.parent / (local.name + "-persistent-staging")
            parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".epoch-", dir=parent) as temporary:
                staged = Path(temporary) / "snapshot"
                staged.mkdir()
                record = take_snapshot(local, staged, self.expected)
                epoch = record["completed_epochs"]
                if self.record is not None and self.record["completed_epochs"] >= epoch:
                    raise ValueError("Checkpoint epoch did not advance.")
                next_snapshot = parent / f"epoch-{epoch:03d}"
                staged.rename(next_snapshot)
                # This is disposable scratch. Remote versions are never removed or overwritten.
                if self.snapshot is not None:
                    shutil.rmtree(self.snapshot)
                self.snapshot = next_snapshot
                self.record = record
            if epoch % 5 == 0:
                self.publish(local, completed=False)
        elif status == "completed":
            if self.record is None:
                raise ValueError("Training completed without an optimizer-backed snapshot to upload.")
            self.publish(local, completed=True)
        elif status == "interrupted_or_failed":
            location = self.remote["location"] if self.remote else "no new verified backup in this attempt"
            self.progress(f"Training interrupted. Recovery status: {location}.")

    def publish(self, local, *, completed):
        epoch = self.record["completed_epochs"]
        artifact, checksum = local_archive(self.snapshot, local.parent / "checkpoint-archives", self.record, completed=completed)
        self.progress(f"Local archive verified: {artifact} (SHA-256 {checksum}). External persistence is pending.")
        if self.manual_confirm is not None:
            self.progress("Manual backup pause. Download this archive to off-runtime storage and verify its SHA-256.")
            if self.manual_confirm(artifact, checksum) != checksum:
                raise RuntimeError(f"Manual backup was not confirmed. Local archive retained: {artifact}")
            self.progress("User confirmed the manual copy. External persistence was not verified by the notebook.")
            return
        try:
            self.progress(f"Uploading {self.model} epoch {epoch} ({artifact.stat().st_size / 2**20:.1f} MiB).")
            remote = self.store.publish(artifact)
            if remote["sha256"] != checksum:
                raise ValueError("Remote publication receipt differs from the local archive.")
            self.remote = remote
        except Exception:
            self.progress(f"External backup unverified. Local archive retained for download or CPU retry: {artifact}")
            raise
        status = "completed" if completed else "periodic"
        with (local / "reports/external_backup.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(self.remote, experiment=self.model, completed_epochs=epoch, status=status)) + "\n")
        self.progress(f"Remote {status} checkpoint verified: {self.remote['location']} (SHA-256 {self.remote['sha256']}).")
