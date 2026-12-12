"""Allowlisted, verifiable experiment snapshots released only after remote read-back."""

import json
import re
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.checkpoint_storage import save_json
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
            if (receipt.get("schema") != 1 or receipt.get("experiment") not in MODELS
                    or model is not None and receipt["experiment"] != model
                    or receipt.get("benchmark_sha256") != expected or receipt.get("optimizer_backed") is not True
                    or type(receipt.get("training_completed")) is not bool
                    or set(receipt["files"]) != set(FILE_LIMITS)):
                raise ValueError("Recovery bundle belongs to a different benchmark or experiment.")
            for name in FILE_LIMITS:
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
                if digest(target) != receipt["files"][name]:
                    raise ValueError(f"Recovery bundle SHA-256 mismatch: {name}")
        metadata = load_json(stage / "resume_checkpoint.json")
        if any(metadata.get(key) != value for key, value in receipt.items() if key not in {"training_completed", "files"}):
            raise ValueError("Recovery resume metadata differs from its SHA-256 receipt.")
        fingerprint_metadata(stage, expected)
        _, rows = history(stage / "results.csv")
        if len(rows) != receipt["completed_epochs"] or digest(stage / "weights/last.pt") != receipt["last_sha256"]:
            raise ValueError("Recovery progress differs from the benchmark checkpoint receipt.")
        save_json(stage / MANIFEST, receipt)
        if receipt["training_completed"]:
            save_json(stage / "resume_completed.json", metadata)
        stage.rename(output)
    return receipt


class PersistentCheckpointBackup:
    """Hold the latest optimizer-backed snapshot locally and publish only at the configured milestones."""

    def __init__(self, store, expected, model, *, progress=print):
        if not store.verified or model not in MODELS:
            raise ValueError("Pass the external backup preflight before starting training.")
        self.store, self.expected, self.model = store, expected, model
        self.progress = progress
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
        with tempfile.TemporaryDirectory(prefix=".packed-checkpoint-", dir=self.snapshot.parent) as temporary:
            artifact = Path(temporary) / f"recovery-{self.model}-e{epoch:03d}-{uuid4().hex}.zip"
            pack_snapshot(self.snapshot, artifact, self.record, completed=completed)
            self.progress(f"Uploading {self.model} epoch {epoch} ({artifact.stat().st_size / 2**20:.1f} MiB).")
            self.remote = self.store.publish(artifact)
        status = "completed" if completed else "periodic"
        with (local / "reports/external_backup.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(self.remote, experiment=self.model, completed_epochs=epoch, status=status)) + "\n")
        self.progress(f"Remote {status} checkpoint verified: {self.remote['location']} (SHA-256 {self.remote['sha256']}).")
