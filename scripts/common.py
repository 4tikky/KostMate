from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "configs/dataset_sources.yaml"
RAW = ROOT / "datasets/raw"
REPORTS = ROOT / "reports"
CANDIDATES = ROOT / "configs/class_candidates.yaml"
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    import csv

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
