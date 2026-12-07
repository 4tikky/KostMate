"""Audit Roboflow's split/images and split/labels YOLO export layout."""
import argparse
from collections import Counter
from pathlib import Path

from PIL import Image
from yaml import YAMLError

from scripts.common import CANDIDATES, RAW, REPORTS, SOURCES, read_yaml
from scripts.detect_duplicates import duplicate_groups, mirrored_hash, signatures
from scripts.generate_report import generate
from scripts.validate_annotations import overlapping_classes, validate

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def inspect(source, root, records, issues):
    name = source["id"]
    dataset = root / name
    summary = {key: source.get(key, "") for key in (
        "url", "version", "license", "attribution", "version_evidence", "license_evidence",
        "original_images", "augmented_images", "access_error")}
    summary.update(dataset=name, status="not_acquired")
    classes = {}
    if not dataset.is_dir():
        return summary, classes
    manifests = sorted(dataset.rglob("data.yaml"))
    if len(manifests) != 1:
        summary["status"] = "invalid_manifest"
        issues.append((name, "", "", None, "invalid_manifest"))
        return summary, classes
    summary["access_error"] = ""
    folder = manifests[0].parent
    try:
        config = read_yaml(manifests[0])
        names = config["names"]
        classes = dict(enumerate(names)) if isinstance(names, list) else {
            int(key): value for key, value in names.items()}
        if not classes or set(classes) != set(range(len(classes))) or not all(
                isinstance(value, str) and value.strip() for value in classes.values()):
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError, OSError, UnicodeError, YAMLError):
        summary["status"] = "invalid_manifest"
        issues.append((name, "", "", None, "invalid_manifest"))
        return summary, {}
    normalized = {label.casefold().strip() for label in classes.values()}
    if len(normalized) < len(classes):
        issues.append((name, "", "", None, "class_name_collision"))
    if config.get("nc", len(classes)) != len(classes):
        issues.append((name, "", "", None, "class_count_mismatch"))
    stats = Counter()
    hashes = set()
    for directory, split in SPLITS.items():
        images = folder / directory / "images"
        labels = folder / directory / "labels"
        expected = set()
        for image in sorted(images.rglob("*")):
            if not image.is_file() or image.suffix.lower() not in SUFFIXES:
                continue
            stats["images"] += 1
            stats[split] += 1
            relative = image.relative_to(images)
            label = labels / relative.with_suffix(".txt")
            if label in expected:
                issues.append((name, split, str(image.relative_to(dataset)), None, "shared_label_stem"))
            expected.add(label)
            boxes, errors = validate(label, classes)
            if overlapping_classes(boxes):
                errors.append((None, "overlapping_class_boxes"))
            row = dict(dataset=name, split=split, image=str(image.relative_to(dataset)),
                       path=image, boxes=boxes, size=None, sha256=None, dhash=None, mirror=None)
            try:
                with Image.open(image) as opened:
                    opened.load()
                    width, height = opened.size
                    row["sha256"], row["dhash"] = signatures(image, opened)
                    row["mirror"] = mirrored_hash(opened)
                    row["size"] = width, height
            except (OSError, ValueError, Image.DecompressionBombError):
                errors.append((None, "unreadable_image"))
                try:
                    row["sha256"], _ = signatures(image)
                except OSError:
                    pass
            if row["sha256"]:
                hashes.add(row["sha256"])
            records.append(row)
            stats["readable_images"] += row["size"] is not None
            stats["annotated_images"] += bool(boxes)
            stats["bounding_boxes"] += len(boxes)
            stats["missing_labels"] += (None, "missing_label") in errors
            stats["empty_labels"] += (None, "empty_label") in errors
            issues.extend((name, split, row["image"], line, code) for line, code in errors)
        for label in sorted(set(labels.rglob("*.txt")) - expected):
            issues.append((name, split, str(label.relative_to(dataset)), None, "orphan_label"))
    for key in ("images", "readable_images", "annotated_images", "bounding_boxes",
                "missing_labels", "empty_labels", "train", "val", "test"):
        summary[key] = stats[key]
    summary.update(status="audited" if stats["images"] else "no_supported_images",
                   classes=len(classes), unique_files=len(hashes),
                   unreadable_images=stats["images"] - stats["readable_images"])
    return summary, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--near-threshold", type=int, choices=range(0, 9), default=5)
    args = parser.parse_args()
    sources = read_yaml(args.sources)["sources"]
    records, issues, summaries, labels = [], [], [], {}
    for source in sources:
        summary, classes = inspect(source, args.raw, records, issues)
        summaries.append(summary)
        labels[source["id"]] = classes
        print(f'{source["id"]}: {summary["status"]}')
    duplicates = list(duplicate_groups([row for row in records if row["sha256"]], args.near_threshold))
    generate(args.reports, sources, read_yaml(CANDIDATES), summaries, labels, records, issues,
             duplicates, args.near_threshold)


if __name__ == "__main__":
    main()
