"""Inspect and resume the existing benchmark run without mutating its source backup."""

import csv
import logging
import math
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, is_zipfile

from scripts.common import read_yaml
from scripts.model_training import (environment_info, initialize_reports, sync_experiment, train_experiment,
                                    write_json)
from scripts.prepare_v2 import digest
from scripts.v2_benchmark import MODE
from scripts.v2_benchmark_runs import development_runtime, read_json


def load_trusted_checkpoint(path):
    """Read the author's private Ultralytics checkpoint on CPU. PyTorch checkpoints are executable."""
    import torch

    if is_zipfile(path):
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Checkpoint archive failed its CRC check.")
    return torch.load(path, map_location="cpu", weights_only=False)


def history(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows or "epoch" not in [field.strip() for field in rows[0]]:
        raise ValueError("The saved results.csv has no epoch column.")
    column = [field.strip() for field in rows[0]].index("epoch")
    # A disconnect can leave a partial final line. Preserve its bytes separately and replay from the last matched epoch.
    complete = []
    for row in rows[1:]:
        if len(row) != len(rows[0]) or not row[column].strip().isdigit() or int(row[column]) != len(complete) + 1:
            break
        complete.append(row)
    return rows[0], complete


def check_state(checkpoint, config, version, run_name, complete_epochs):
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint metadata are not an Ultralytics training record.")
    epoch = checkpoint.get("epoch")
    if type(epoch) is not int or not 0 <= epoch < config["epochs"] or epoch + 1 > complete_epochs:
        raise ValueError("Saved epoch has no matching completed row in results.csv.")
    if checkpoint.get("version") != version:
        raise ValueError("Checkpoint Ultralytics version differs from the original training environment.")
    args = checkpoint.get("train_args") or {}
    mismatches = [key for key, value in config.items() if key not in {"model", "device"} and args.get(key) != value]
    if (mismatches or str(args.get("device")) != str(config["device"]) or args.get("name") != run_name
            or Path(args.get("save_dir") or ".").name != run_name):
        raise ValueError(f"Checkpoint training configuration or experiment identity changed: {', '.join(mismatches)}")
    model = str(args.get("model", ""))
    if model != config["model"] and not model.endswith(f"/{run_name}/weights/last.pt"):
        raise ValueError("Checkpoint initialization or resume path differs from this experiment.")
    optimizer = checkpoint.get("optimizer")
    if (not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict) or not optimizer["state"]
            or not isinstance(optimizer.get("param_groups"), list) or not optimizer["param_groups"]
            or any(not group.get("params") or not isinstance(group.get("lr"), (int, float))
                   or not math.isfinite(group["lr"]) for group in optimizer["param_groups"])
            or checkpoint.get("ema") is None):
        raise ValueError("Checkpoint is missing optimizer state or EMA weights.")
    embedded_epochs = (checkpoint.get("train_results") or {}).get("epoch")
    if embedded_epochs is not None and list(embedded_epochs) != list(range(1, epoch + 2)):
        raise ValueError("Checkpoint history does not end at the recorded epoch.")
    return epoch + 1


def inspect_resume(backup, expected_benchmark, run_name, *, expected_checkpoint_sha256="", progress=print):
    """Read saved reports and choose the latest valid optimizer checkpoint without writing anything."""
    reports = backup / "reports"
    if (backup / "resume_completed.json").exists():
        raise ValueError("This recovery finished, including possible early stopping. Use its saved best.pt for validation.")
    config = read_yaml(reports / "training_config.yaml")
    provenance = read_json(reports / "dataset_provenance.json")
    if (not re.fullmatch(r"[0-9a-f]{64}", expected_benchmark or "") or provenance.get("sha256") != expected_benchmark
            or provenance.get("scope") != MODE):
        raise ValueError("Training backup does not match the pinned benchmark SHA-256 and scope.")
    if config.get("epochs") != 100 or config.get("task") != "detect":
        raise ValueError("The original detection run must retain its 100-epoch target.")
    if (backup / "training_config.yaml").exists() and read_yaml(backup / "training_config.yaml") != config:
        raise ValueError("The two copies of the original training configuration disagree.")
    version = read_json(reports / "environment.json")["ultralytics"]
    history_sha = digest(backup / "results.csv")
    _, rows = history(backup / "results.csv")
    if len(rows) >= config["epochs"]:
        raise ValueError("The training history already reached the original 100-epoch target.")
    weights = backup / "weights"
    listed = [weights / "last.pt", weights / "best.pt", *sorted(weights.glob("epoch*.pt"))]
    if expected_checkpoint_sha256:
        listed = [weights / "last.pt"]
    selected, rejected = None, {}
    progress(f"Read {len(rows)} completed results rows. Checking saved checkpoints on CPU…")
    for path in listed:
        try:
            checksum = digest(path)
            if expected_checkpoint_sha256 and checksum != expected_checkpoint_sha256:
                raise ValueError("last.pt differs from its pinned SHA-256.")
            checkpoint = load_trusted_checkpoint(path)
            completed = check_state(checkpoint, config, version, run_name, len(rows))
            if digest(path) != checksum:
                raise ValueError("Checkpoint changed during inspection.")
            record = dict(artifact=path.name, sha256=checksum, completed_epochs=completed,
                          saved_epoch_index=completed - 1, early_stopping_state=checkpoint.get("stopper") or {},
                          optimizer_state_entries=len(checkpoint["optimizer"]["state"]),
                          learning_rates=[float(group["lr"]) for group in checkpoint["optimizer"]["param_groups"]],
                          scaler_state=bool(checkpoint.get("scaler")))
            if selected is None or completed > selected["completed_epochs"]:
                selected = record
            if path.name == "last.pt" and completed == len(rows):
                break
        except Exception as error:
            rejected[path.name] = str(error)
    if selected is None:
        raise ValueError(f"No valid resumable checkpoint: {rejected}")
    result = dict(selected, next_epoch=selected["completed_epochs"] + 1, target_epochs=config["epochs"],
                  results_rows=len(rows), ultralytics=version, benchmark_sha256=expected_benchmark,
                  results_sha256=history_sha, config_sha256=digest(reports / "training_config.yaml"),
                  provenance_sha256=digest(reports / "dataset_provenance.json"),
                  rejected_checkpoints=rejected)
    return result, config, provenance


def restore_resume(backup, local, inspection, *, progress=print):
    if local.exists() or local.resolve().is_relative_to(backup.resolve()) or backup.resolve().is_relative_to(local.resolve()):
        raise ValueError("Restore into a fresh local experiment directory separate from the saved backup.")
    progress(f"Restoring history, reports and checkpoints to {local}…")
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".restore-resume-", dir=local.parent) as temporary:
        snapshot = Path(temporary) / local.name
        shutil.copytree(backup, snapshot)
        picked = snapshot / "weights" / inspection["artifact"]
        if digest(picked) != inspection["sha256"]:
            raise ValueError("Restored checkpoint SHA-256 differs from the inspected backup.")
        results = snapshot / "results.csv"
        for relative, field in (("results.csv", "results_sha256"), ("reports/training_config.yaml", "config_sha256"),
                                ("reports/dataset_provenance.json", "provenance_sha256")):
            if digest(snapshot / relative) != inspection[field]:
                raise ValueError(f"{relative} changed after inspection.")
        header, rows = history(results)
        completed = inspection["completed_epochs"]
        if len(rows) != inspection["results_rows"]:
            raise ValueError("Training history changed after checkpoint inspection.")
        if inspection["artifact"] != "last.pt":
            shutil.copyfile(picked, snapshot / "weights/last.pt")
        with results.open(encoding="utf-8-sig", newline="") as stream:
            original_rows = list(csv.reader(stream))
        if len(original_rows) != completed + 1:
            archive = snapshot / "reports" / f"pre_resume_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_results.csv"
            shutil.copy2(results, archive)
            with results.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows([header, *rows[:completed]])
        snapshot.rename(local)
    progress(f"Restored {inspection['artifact']} through epoch {completed}; next epoch is {completed + 1} of 100.")
    return local / "weights/last.pt"


def publish_checkpoint(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".verified-", dir=target.parent) as temporary:
        pending = Path(temporary) / target.name
        shutil.copy2(source, pending)
        if digest(pending) != expected:
            raise OSError(f"Backup verification failed for {target.name}. The previous copy is preserved.")
        pending.replace(target)


def resume_benchmark_training(yolo, torch, ultralytics, *, bundle, source, local, recovery, runtime, expected,
                              expected_checkpoint_sha256="", progress=print, external_backup=None):
    """Run native Ultralytics resume with validated progress backups in a new recovery directory."""
    if recovery.exists() or source.resolve().is_relative_to(recovery.resolve()) or recovery.resolve().is_relative_to(source.resolve()):
        raise ValueError("Write to a fresh recovery directory outside the original backup.")
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required for training. The CPU inspection cell can still verify last.pt.")
    inspection, config, provenance = inspect_resume(source, expected, local.name,
                                                     expected_checkpoint_sha256=expected_checkpoint_sha256, progress=progress)
    if ultralytics.__version__ != inspection["ultralytics"]:
        raise ValueError("Install the original Ultralytics version before resuming.")
    checkpoint = restore_resume(source, local, inspection, progress=progress)
    data_yaml, _ = development_runtime(bundle, runtime, expected, progress=progress)
    initialize_reports(local, config, environment_info(torch, ultralytics), provenance, resume=True)
    write_json(local / "reports/resume_source.json", dict(inspection, original_backup=str(source), experiment=local.name))
    start = inspection["completed_epochs"]
    last_saved = start

    def model_factory(path, task):
        model = yolo(path, task=task)

        def check_native_resume(trainer):
            if (trainer.save_dir.resolve() != local.resolve() or not trainer.resume
                    or trainer.start_epoch != start or trainer.epochs != config["epochs"]
                    or trainer.scheduler.last_epoch != start - 1
                    or len(trainer.optimizer.state) != inspection["optimizer_state_entries"]
                    or [group["lr"] for group in trainer.optimizer.param_groups] != inspection["learning_rates"]
                    or trainer.data.get("test") or any(getattr(trainer.stopper, name, None) != value
                                                      for name, value in inspection["early_stopping_state"].items())):
                raise RuntimeError("Ultralytics did not restore the configured resume epoch, optimizer, schedule or data scope.")
            progress(f"Optimizer restored. Resuming epoch {start + 1} of {config['epochs']}; test data is outside this runtime.")

        model.add_callback("on_pretrain_routine_end", check_native_resume)
        return model

    def save_verified(local_run, destination, status):
        nonlocal last_saved
        pointers = {"resume_checkpoint.json", "resume_completed.json"}
        if status == "checkpoint":
            latest = local_run / "weights/last.pt"
            _, rows = history(local_run / "results.csv")
            completed = check_state(load_trusted_checkpoint(latest), config, inspection["ultralytics"], local.name, len(rows))
            if completed <= last_saved or completed != len(rows):
                raise ValueError("The recovery checkpoint did not advance with the completed epoch history.")
            checksum = digest(latest)
            best = local_run / "weights/best.pt"
            best_sha = None
            if best.is_file():
                best_sha = digest(best)
                previous_best = destination / "weights/best.pt"
                if not previous_best.exists() or digest(previous_best) != best_sha:
                    check_state(load_trusted_checkpoint(best), config, inspection["ultralytics"], local.name, completed)
                else:
                    best_sha = None
            sync_experiment(local_run, destination, exclude=pointers | {"weights/last.pt", "weights/best.pt"})
            if best_sha is not None:
                publish_checkpoint(best, destination / "weights/best.pt", best_sha)
            publish_checkpoint(latest, destination / "weights/last.pt", checksum)
            last_saved = completed
            write_json(destination / "resume_checkpoint.json", dict(completed_epochs=completed, last_sha256=checksum,
                                                                     benchmark_sha256=expected, experiment=local.name))
            progress(f"Saved verified recovery checkpoint after epoch {completed}: {destination}")
        elif status == "completed" and last_saved > start:
            # Ultralytics strips optimizer state at train end. Preserve the last optimizer-backed epoch on Drive.
            skip_weights = {path.relative_to(local_run).as_posix() for path in (local_run / "weights").glob("*.pt")}
            sync_experiment(local_run, destination, exclude=skip_weights | pointers)
            write_json(destination / "resume_completed.json", dict(completed_epochs=last_saved, experiment=local.name,
                                                                      benchmark_sha256=expected))
        if external_backup is not None:
            external_backup(local_run, destination, status)

    train_experiment(model_factory, logging.getLogger("kostmate-benchmark"), local, recovery, checkpoint, data_yaml,
                     config, backup_handler=save_verified)
    return recovery / "weights/best.pt"
