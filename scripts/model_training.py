"""Approved-dataset verification and resumable YOLO26n experiment management."""

import json
import logging
import platform
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from scripts.common import read_yaml
from scripts.completeness_review import MVP_CLASSES
from scripts.prepare_dataset import approval_digest
from scripts.restore_datasets import validate_archive


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dataset_counts(records):
    images = Counter(row["split"] for row in records)
    boxes = Counter()
    for row in records:
        boxes[row["split"]] += int(row["boxes"])
    return {split: {"images": images[split], "boxes": boxes[split]} for split in ("train", "val", "test")}


def verify_approved(folder, spec, expected_classes=MVP_CLASSES):
    from scripts.phase2b_review import read_table
    from scripts.clean_annotations import checked_classes

    receipt = json.loads((folder / "approval.json").read_text(encoding="utf-8"))
    if receipt.get("approved_digest") != spec["sha256"] or approval_digest(folder) != spec["sha256"]:
        raise ValueError("Approved dataset receipt or SHA-256 does not match Phase 3 configuration")
    manifest = folder / "data.yaml"
    names = checked_classes(read_yaml(manifest), manifest)
    if set(names.values()) != set(expected_classes):
        raise ValueError("Approved dataset class set does not match the requested detection classes")
    records = read_table(folder / "dataset_manifest.csv")
    counts = dataset_counts(records)
    groups = {row["group"] for row in records}
    if counts != spec["splits"] or len(groups) != spec["groups"]:
        raise ValueError(f"Approved dataset counts differ from specification: {counts}; {len(groups)} groups")
    return records, names


def restore_approved(local, backup, spec, expected_classes=MVP_CLASSES):
    """Use an existing approved tree or restore the exact ZIP to a fresh location."""
    if local.exists():
        verify_approved(local, spec, expected_classes)
        return local
    if backup is None or not backup.is_file():
        raise FileNotFoundError("The approved Phase 2B dataset and its Drive backup are unavailable")
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".approved-", dir=local.parent) as temp:
        extracted = Path(temp) / "archive"
        extracted.mkdir()
        with ZipFile(backup) as zipped:
            validate_archive(zipped, extracted)
            zipped.extractall(extracted)
        receipts = list(extracted.rglob("approval.json"))
        if len(receipts) != 1:
            raise ValueError("Expected exactly one approved dataset receipt in the ZIP")
        restored = receipts[0].parent
        verify_approved(restored, spec, expected_classes)
        restored.rename(local)
    return local


def runtime_yaml(approved, runtime, records, names):
    """Copy checked pairs into a disposable tree so YOLO writes only runtime caches."""
    approved, runtime = approved.resolve(), runtime.resolve()
    if runtime.exists() or runtime.is_relative_to(approved) or approved.is_relative_to(runtime):
        raise ValueError("Use a fresh runtime directory disjoint from the approved dataset")
    runtime.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".runtime-", dir=runtime.parent) as temp:
        staged = Path(temp) / "tree"
        for row in records:
            name, split = row["file"], row["split"]
            for rel in (Path("images") / split / name, Path("labels") / split / Path(name).with_suffix(".txt")):
                (staged / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(approved / rel, staged / rel)
        config = dict(path=str(runtime), train="images/train", val="images/val", test="images/test",
                      names={int(k): value for k, value in names.items()}, nc=len(names))
        (staged / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        staged.rename(runtime)
    return runtime / "data.yaml"


def environment_info(torch, ultralytics):
    available = torch.cuda.is_available()
    return dict(python=platform.python_version(), pytorch=str(torch.__version__),
                cuda_build=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                ultralytics=ultralytics.__version__,
                gpu=[dict(index=i, name=torch.cuda.get_device_name(i),
                          vram_gib=round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
                          compute_capability=list(torch.cuda.get_device_capability(i)))
                     for i in range(torch.cuda.device_count())] if available else [])


def validate_training(config, known_keys, gpu_count):
    config = dict(config)
    if config.get("model") != "yolo26n.pt" or config.get("task") != "detect":
        raise ValueError("This baseline uses pretrained yolo26n.pt for detection")
    if unknown := set(config) - set(known_keys):
        raise ValueError(f"Unsupported Ultralytics settings: {sorted(unknown)}")
    for key in ("epochs", "imgsz", "batch", "patience", "seed", "workers", "save_period", "device"):
        if type(config.get(key)) is not int or config[key] < (0 if key in ("seed", "workers", "device", "patience") else 1):
            raise ValueError(f"{key} must be an integer in its supported range")
    if config["imgsz"] % 32:
        raise ValueError("Use an image size divisible by 32")
    if config["device"] >= gpu_count:
        raise RuntimeError("Select a GPU in Colab Runtime > Change runtime type, then rerun setup")
    if any(config.get(key) is not True for key in ("save", "val", "plots")):
        raise ValueError("Baseline training requires checkpoints, validation and plots")
    if type(config.get("amp")) is not bool:
        raise ValueError("amp must be true or false; Ultralytics checks GPU support")
    return config


def checkpoint_plan(local_root, drive_root, run_id, resume=False, reopen=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("Use a simple experiment ID")
    local, backup = local_root / run_id, drive_root / run_id
    checkpoint = None
    if reopen:
        if not (backup / "reports/training_config.yaml").is_file():
            raise FileNotFoundError(f"Saved experiment not found: {backup}")
        local.mkdir(parents=True, exist_ok=True)
        shutil.copytree(backup, local, dirs_exist_ok=True)
    elif resume:
        if not (backup / "weights/last.pt").is_file():
            raise FileNotFoundError(f"No last.pt in {backup / 'weights'}")
        local.mkdir(parents=True, exist_ok=True)
        shutil.copytree(backup, local, dirs_exist_ok=True)
        checkpoint = local / "weights/last.pt"
    elif local.exists() or backup.exists():
        raise FileExistsError("Choose a new experiment ID or explicitly resume the existing one")
    else:
        local.mkdir(parents=True)
        backup.mkdir(parents=True)
    return local, backup, checkpoint


def resume_options(model, checkpoint, data_yaml, local, config):
    ckpt = model.ckpt or {}
    if ckpt.get("epoch", -1) < 0 or ckpt.get("optimizer") is None:
        raise ValueError("This last.pt has no optimizer state. Resume an interrupted run, or use a new experiment.")
    if ckpt.get("epoch", -1) + 1 >= config["epochs"]:
        raise ValueError("This checkpoint already reached its epoch target")
    return dict(resume=str(checkpoint), data=str(data_yaml), save_dir=str(local),
                device=config["device"], batch=config["batch"], workers=config["workers"])


def sync_experiment(local, backup, *, exclude=()):
    """Atomic replacement retains the last good Drive checkpoint if a copy is interrupted."""
    for source in sorted(local.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(local)
        if relative.as_posix() in exclude:
            continue
        target = backup / relative
        if target.is_file():
            old, new = target.stat(), source.stat()
            if old.st_size == new.st_size and abs(old.st_mtime_ns - new.st_mtime_ns) < 1000:
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=target.parent) as temp:
            pending = Path(temp) / "copy"
            shutil.copy2(source, pending)
            pending.replace(target)


def initialize_reports(local, config, environment, provenance, resume=False):
    reports = local / "reports"
    for folder in (reports, reports / "figures", reports / "predictions", local / "predictions"):
        folder.mkdir(parents=True, exist_ok=True)
    cfg = reports / "training_config.yaml"
    if resume:
        previous = read_yaml(cfg)
        old_provenance = json.loads((reports / "dataset_provenance.json").read_text())
        old_environment = json.loads((reports / "environment.json").read_text())
        if old_environment["ultralytics"] != environment["ultralytics"]:
            raise ValueError("Resume requires the original Ultralytics version")
        mutable = {"device", "batch", "workers"}
        if (any(previous.get(key) != value for key, value in config.items() if key not in mutable)
                or old_provenance["sha256"] != provenance["sha256"]):
            raise ValueError("Resume requires the same dataset and baseline configuration (except batch/device/workers)")
        adjustments = reports / "resume_attempts.jsonl"
        with adjustments.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"utc": time.time(), "configuration": config, "environment": environment}) + "\n")
    else:
        cfg.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        shutil.copyfile(cfg, local / cfg.name)
        write_json(reports / "environment.json", environment)
        write_json(reports / "dataset_provenance.json", provenance)
    return reports


def train_experiment(yolo, logger, local, backup, checkpoint, data_yaml, config, *, backup_handler=None):
    if not checkpoint and any((local / name).exists() for name in ("results.csv", "weights/last.pt", "weights/best.pt")):
        raise FileExistsError("Training artifacts already exist. Resume the run or choose a new experiment ID.")
    model = yolo(str(checkpoint or config["model"]), task="detect")
    if checkpoint:
        args = resume_options(model, checkpoint, data_yaml, local, config)
    else:
        args = {key: value for key, value in config.items() if key != "model"}
        args.update(data=str(data_yaml), project=str(local.parent), name=local.name, exist_ok=True)
    handler = logging.FileHandler(local / "training.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)

    def backup_checkpoint(trainer):
        if Path(trainer.save_dir).resolve() != local.resolve():
            raise RuntimeError("Ultralytics selected an unexpected output directory")
        handler.flush()
        if backup_handler is None:
            sync_experiment(local, backup)
        else:
            backup_handler(local, backup, "checkpoint")

    events = ("on_model_save", "on_train_end") if backup_handler is None else ("on_model_save",)
    for event in events:
        model.add_callback(event, backup_checkpoint)
    started = time.monotonic()
    status = "interrupted_or_failed"
    try:
        model.train(**args)
        status = "completed"
    finally:
        reports = local / "reports"
        timing = reports / "training_attempts.jsonl"
        with timing.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"seconds": time.monotonic() - started, "status": status}) + "\n")
        for source, target in (("results.csv", "training_history.csv"), ("training.log", "training.log")):
            if (local / source).is_file():
                shutil.copy2(local / source, reports / target)
        for figure in local.glob("*.png"):
            shutil.copy2(figure, reports / "figures" / figure.name)
        handler.flush()
        logger.removeHandler(handler)
        handler.close()
        if backup_handler is None:
            sync_experiment(local, backup)
        else:
            backup_handler(local, backup, status)
    return local / "weights/best.pt"


def archive_reports(local, destination):
    reports = local / "reports"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(reports.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(local))
    return destination
