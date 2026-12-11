"""Prepare disposable benchmark data and freeze validation-only model selection."""

import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import yaml

from scripts.model_training import write_json
from scripts.prepare_v2 import NAMES, OUTPUT_FIELDS, checked_boxes, deterministic_json, digest, inside, table
from scripts.v2_benchmark import MODE, verify_benchmark

CHECKPOINTS = ("v1_baseline", "v2n_finetuned", "v2s_comparison")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_checkpoint(path, expected):
    if not expected or not path.is_file() or digest(path) != expected:
        raise ValueError(f"Use the trusted initialization file with its pinned SHA-256: {path.name}")
    return path


def validation_evidence(path, checkpoint, benchmark_sha256, metrics):
    if metrics.get("split") != "val":
        raise ValueError("Model selection evidence must come from benchmark validation.")
    record = dict(mode=MODE, split="val", benchmark_sha256=benchmark_sha256,
                  checkpoint_sha256=digest(checkpoint), map50_95=float(metrics["map50_95"]))
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return record


def freeze_selection(path, benchmark_sha256, checkpoints, evidence):
    if set(checkpoints) != set(CHECKPOINTS) or set(evidence) != set(CHECKPOINTS):
        raise ValueError("Validate V1, fine-tuned YOLO26n and YOLO26s before freezing selection.")
    records = {}
    for name in CHECKPOINTS:
        record = read_json(evidence[name])
        score = record.get("map50_95")
        if (record.get("mode") != MODE or record.get("split") != "val" or record.get("benchmark_sha256") != benchmark_sha256
                or record.get("checkpoint_sha256") != digest(checkpoints[name]) or type(score) not in {int, float}
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError(f"Invalid validation evidence for {name}.")
        records[name] = record
    winner = max(CHECKPOINTS[1:], key=lambda name: records[name]["map50_95"])
    body = dict(mode=MODE, benchmark_sha256=benchmark_sha256, selection_metric="val_map50_95",
                selected_v2=winner, checkpoints=records)
    body["sha256"] = hashlib.sha256(deterministic_json(body)).hexdigest()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(body, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return body


def verify_selection(path, expected, benchmark_sha256, checkpoints):
    receipt = read_json(path)
    actual = receipt.pop("sha256")
    if (actual != expected or actual != hashlib.sha256(deterministic_json(receipt)).hexdigest()
            or receipt["mode"] != MODE or receipt["benchmark_sha256"] != benchmark_sha256
            or receipt["selection_metric"] != "val_map50_95" or set(checkpoints) != set(CHECKPOINTS)
            or set(receipt["checkpoints"]) != set(CHECKPOINTS)):
        raise ValueError("The validation-only selection differs from its separately recorded SHA-256.")
    for name, checkpoint in checkpoints.items():
        if receipt["checkpoints"][name]["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError(f"Checkpoint {name} changed after selection was frozen.")
    return receipt


def development_runtime(bundle, runtime, expected, *, progress=None):
    receipt = verify_benchmark(bundle, expected, progress=progress)
    if not receipt["ready"]:
        raise ValueError("Benchmark validation or test coverage is incomplete. Review its audit before training.")
    return copy_runtime(bundle, runtime, include_test=False, progress=progress)


def evaluation_runtime(bundle, runtime, expected, *, selection, selection_sha256, checkpoints):
    verify_selection(selection, selection_sha256, expected, checkpoints)
    receipt = verify_benchmark(bundle, expected, include_test=True)
    if not receipt["ready"]:
        raise ValueError("The historical benchmark coverage gate has not passed.")
    return copy_runtime(bundle, runtime, include_test=True)


def copy_runtime(bundle, runtime, *, include_test, progress=None):
    if runtime.exists() or runtime.resolve().is_relative_to(bundle.resolve()) or bundle.resolve().is_relative_to(runtime.resolve()):
        raise ValueError("Use a fresh runtime directory disjoint from the benchmark bundle.")
    runtime.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".benchmark-runtime-", dir=runtime.parent) as temporary:
        stage = Path(temporary) / "runtime"
        counts = {split: Counter() for split in ("train", "val", "test") if include_test or split != "test"}
        folders = ("development", "benchmark_holdout") if include_test else ("development",)
        for name in folders:
            source = bundle / name
            rows = table(source / "dataset_manifest.csv", OUTPUT_FIELDS)
            if progress:
                progress(f"Preparing a local {name} runtime with {len(rows):,} image and label pairs…")
            for index, row in enumerate(rows, 1):
                split, filename = row["split"], row["file"]
                for kind, leaf, checksum in (("images", filename, row["sha256"]),
                                             ("labels", Path(filename).with_suffix(".txt").name, row["label_sha256"])):
                    relative = Path(kind) / split / leaf
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(inside(source, relative.as_posix()), target)
                    if digest(target) != checksum:
                        raise ValueError(f"Benchmark runtime copy changed: {relative}")
                counts[split].update(box[0] for box in checked_boxes(target))
                if progress and (index % 250 == 0 or index == len(rows)):
                    progress(f"Prepared {index:,}/{len(rows):,} {name} pairs.")
        data = dict(path=str(runtime.resolve()), train="images/train", val="images/val", names=NAMES, nc=len(NAMES))
        if include_test:
            data["test"] = "images/test"
        (stage / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        write_json(stage / "class_instances.json", counts)
        stage.rename(runtime)
    if progress:
        progress(f"Runtime ready: {runtime / 'data.yaml'}")
    return runtime / "data.yaml", counts
