"""Write per-source YOLO copies and review reports without modifying raw exports."""

import argparse
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

from scripts.common import RAW, SOURCES, SPLITS, SUFFIXES, read_yaml, write_csv
from scripts.restore_datasets import dataset_manifest, source_ids
from scripts.validate_annotations import overlapping_classes, validate

FIELDS = ("dataset", "split", "image", "label", "line", "issue", "action")
TOTALS = ("images", "retained_images", "review_images", "retained_boxes",
          "removed_duplicate_rows", "orphan_labels")


def checked_classes(config, manifest):
    names = config["names"]
    if isinstance(names, list):
        classes = dict(enumerate(names))
    elif isinstance(names, dict):
        classes = {int(key): value for key, value in names.items()}
        if len(classes) != len(names):
            raise ValueError(f"{manifest}: colliding class IDs")
    else:
        raise ValueError(f"{manifest}: names must be a list or mapping")
    if (not classes or set(classes) != set(range(len(classes))) or
            any(not isinstance(label, str) or not label.strip() for label in classes.values())
            or len({label.strip().casefold() for label in classes.values()}) != len(classes)
            or config.get("nc", len(classes)) != len(classes)):
        raise ValueError(f"{manifest}: inconsistent or ambiguous class metadata")
    return classes


def split_pairs(folder):
    for name, split in SPLITS.items():
        image_dir = folder / name / "images"
        label_dir = folder / name / "labels"
        images = [path for path in sorted(image_dir.rglob("*"))
                  if path.is_file() and path.suffix.lower() in SUFFIXES]
        pairs = [(image, label_dir / image.relative_to(image_dir).with_suffix(".txt"))
                 for image in images]
        labels = {path for path in label_dir.rglob("*.txt") if path.is_file()}
        yield name, split, pairs, labels


def clean_source(dataset, manifest, output, issues):
    folder = manifest.parent
    config = read_yaml(manifest)
    classes = checked_classes(config, manifest)
    stats, emitted_splits = Counter(), set()
    output.mkdir()
    for metadata in folder.iterdir():
        if metadata.is_file() and metadata.name.lower().startswith(("readme", "license", "notice", "attribution")):
            shutil.copyfile(metadata, output / metadata.name)
    for name, split, pairs, labels in split_pairs(folder):
        label_uses = Counter(label for _, label in pairs)

        def issue(image, label, line, code, action):
            issues.append(dict(dataset=dataset, split=split, image=image, label=label,
                               line=line, issue=code, action=action))

        for label in sorted(labels - label_uses.keys()):
            issue("", label.relative_to(folder), None, "orphan_label", "review")
            stats["orphan_labels"] += 1
        for image, label in pairs:
            stats["images"] += 1
            image_path, label_path = image.relative_to(folder), label.relative_to(folder)
            boxes, problems = validate(label, classes)
            if label_uses[label] > 1:
                problems.append((None, "shared_label_stem"))
            if overlapping_classes(boxes):
                problems.append((None, "overlapping_class_boxes"))
            try:
                with Image.open(image) as opened:
                    opened.load()
            except (OSError, ValueError, Image.DecompressionBombError):
                problems.append((None, "unreadable_image"))
            review = any(code != "duplicate_annotation" for _, code in problems)
            for line, code in problems:
                issue(image_path, label_path, line, code, "review" if review else "removed_duplicate")
            if review:
                stats["review_images"] += 1
                continue
            for path in (image_path, label_path):
                (output / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image, output / image_path)
            text = "".join(f"{c} {x!r} {y!r} {w!r} {h!r}\n" for c, x, y, w, h in boxes)
            (output / label_path).write_text(text, encoding="utf-8")
            stats["retained_images"] += 1
            stats["retained_boxes"] += len(boxes)
            stats["removed_duplicate_rows"] += len(problems)
            emitted_splits.add(name)
    for key in ("path", "train", "val", "test"):
        config.pop(key, None)
    for split in sorted(emitted_splits):
        key = SPLITS[split]
        paths = [f"{name}/images" for name in sorted(emitted_splits) if SPLITS[name] == key]
        config[key] = paths[0] if len(paths) == 1 else paths
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return dict(dataset=dataset, **{field: stats[field] for field in TOTALS})


def clean(raw, output, ids):
    raw, output = raw.resolve(), output.resolve()
    if output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("The output and raw dataset trees must be disjoint")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    manifests = {name: dataset_manifest(raw / name) for name in ids}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clean-", dir=output.parent) as staging:
        destination = Path(staging) / "output"
        (destination / "datasets").mkdir(parents=True)
        issues = []
        summaries = [clean_source(name, manifest, destination / "datasets" / name, issues)
                     for name, manifest in manifests.items()]
        write_csv(destination / "summary.csv", ("dataset", *TOTALS), summaries)
        write_csv(destination / "issues.csv", FIELDS, issues)
        destination.rename(output)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=RAW.parent / "processed" / "phase2a")
    parser.add_argument("--sources", type=Path, default=SOURCES)
    args = parser.parse_args()
    for row in clean(args.raw, args.output, source_ids(args.sources)):
        print(f'{row["dataset"]}: {row["retained_images"]} retained, {row["review_images"]} for review')


if __name__ == "__main__":
    main()
