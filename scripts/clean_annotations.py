"""Write per-source YOLO copies and review reports without modifying raw exports."""

import argparse
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import yaml
from PIL import Image, ImageDraw

from scripts.common import RAW, SOURCES, SPLITS, SUFFIXES, read_yaml, write_csv
from scripts.restore_datasets import dataset_manifest, source_ids
from scripts.validate_annotations import inspect_labels, overlapping_classes, validate

FIELDS = ("dataset", "split", "image", "label", "line", "issue", "action")
TOTALS = ("images", "retained_images", "review_images", "retained_boxes",
          "removed_duplicate_rows", "orphan_labels", "original_bounding_boxes",
          "detected_polygons", "converted_polygons", "retained_converted_boxes",
          "recovered_images", "remaining_invalid_annotations")
CLASS_COUNTS = ("original_bounding_boxes", "converted_polygons",
                "retained_original_boxes", "retained_converted_boxes")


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


def deduplicate(annotations, problems):
    unique = {}
    for row in annotations:
        previous = unique.get(row.box)
        if previous is None:
            unique[row.box] = row
        elif row.polygon == previous.polygon:
            problems.append((row.line, "duplicate_annotation"))
        else:
            # A box and a polygon, or two different polygons, may describe distinct objects.
            problems.append((row.line, "ambiguous_box_collision"))
    return list(unique.values())


def preview(image, polygons, destination):
    with Image.open(image) as opened:
        view = opened.convert("RGB")
    view.thumbnail((640, 640))
    width, height = view.size
    sheet = Image.new("RGB", (width * 2 + 12, height + 22), "white")
    sheet.paste(view, (0, 22))
    sheet.paste(view, (width + 12, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 3), "Original polygons", fill="black")
    draw.text((width + 16, 3), "Converted boxes", fill="black")
    colors = ("cyan", "yellow", "magenta", "lime")
    for i, row in enumerate(polygons):
        color = colors[i % len(colors)]
        points = [(x * (width - 1), 22 + y * (height - 1)) for x, y in row.polygon]
        draw.line([*points, points[0]], fill=color, width=2)
        _, x, y, w, h = row.box
        draw.rectangle((width + 12 + (x - w / 2) * (width - 1),
                        22 + (y - h / 2) * (height - 1),
                        width + 12 + (x + w / 2) * (width - 1),
                        22 + (y + h / 2) * (height - 1)), outline=color, width=2)
    sheet.save(destination)


def clean_source(dataset, manifest, output, issues, class_rows, preview_dir, preview_rows):
    folder = manifest.parent
    config = read_yaml(manifest)
    classes = checked_classes(config, manifest)
    stats, emitted_splits = Counter(), set()
    output.mkdir()
    distribution = {class_id: Counter() for class_id in classes}
    for metadata in folder.iterdir():
        if metadata.is_file() and metadata.name.lower().startswith(("readme", "license", "notice", "attribution")):
            shutil.copyfile(metadata, output / metadata.name)
    for name, split, pairs, labels in split_pairs(folder):
        label_uses = Counter(label for _, label in pairs)
        preview_count = 0

        def issue(image, label, line, code, action):
            issues.append(dict(dataset=dataset, split=split, image=image, label=label,
                               line=line, issue=code, action=action))

        for label in sorted(labels - label_uses.keys()):
            issue("", label.relative_to(folder), None, "orphan_label", "review")
            stats["orphan_labels"] += 1
        for image, label in pairs:
            stats["images"] += 1
            image_path, label_path = image.relative_to(folder), label.relative_to(folder)
            annotations, problems, detected = inspect_labels(label, classes, allow_polygons=True)
            stats["detected_polygons"] += detected
            for row in annotations:
                count = "converted_polygons" if row.polygon else "original_bounding_boxes"
                stats[count] += 1
                distribution[row.box[0]][count] += 1
            unique = deduplicate(annotations, problems)
            boxes = [row.box for row in unique]
            stats["remaining_invalid_annotations"] += len({
                line for line, code in problems if line is not None and code != "duplicate_annotation"
            })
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
            polygons = [row for row in unique if row.polygon]
            if polygons:
                stats["recovered_images"] += 1
                stats["retained_converted_boxes"] += len(polygons)
                if preview_count < 4:
                    preview_count += 1
                    filename = f"{dataset}_{name}_{preview_count}.png"
                    preview(image, polygons, preview_dir / filename)
                    preview_rows.append(dict(dataset=dataset, split=split, image=image_path,
                                            preview=filename, polygons=len(polygons)))
            for row in unique:
                count = "retained_converted_boxes" if row.polygon else "retained_original_boxes"
                distribution[row.box[0]][count] += 1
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
    for class_id, label in classes.items():
        counts = distribution[class_id]
        class_rows.append(dict(dataset=dataset, class_id=class_id, class_name=label,
                               **{key: counts[key] for key in CLASS_COUNTS},
                               retained_boxes=counts["retained_original_boxes"] + counts["retained_converted_boxes"]))
    return dict(dataset=dataset, **{field: stats[field] for field in TOTALS})


def audit_output(directory, summaries):
    """Independently validate emitted labels in bbox-only mode and reconcile counts."""
    audit_rows = []
    for summary in summaries:
        name = summary["dataset"]
        dataset = directory / "datasets" / name
        manifest = dataset / "data.yaml"
        classes = checked_classes(read_yaml(manifest), manifest)
        image_count = box_count = 0
        for _, _, pairs, labels in split_pairs(dataset):
            if labels != {label for _, label in pairs} or len(labels) != len(pairs):
                raise ValueError(f"{name}: structural audit found unmatched image/label files")
            for image, label in pairs:
                boxes, problems = validate(label, classes)
                if not boxes or problems or overlapping_classes(boxes):
                    raise ValueError(f"{name}: structural audit failed for {image.relative_to(dataset)}")
                image_count += 1
                box_count += len(boxes)
        if (image_count, box_count) != (summary["retained_images"], summary["retained_boxes"]):
            raise ValueError(f"{name}: structural audit counts disagree with cleaning summary")
        audit_rows.append(dict(dataset=name, images=image_count, bounding_boxes=box_count, status="passed"))
    write_csv(directory / "structural_audit.csv", ("dataset", "images", "bounding_boxes", "status"), audit_rows)


def write_report(directory, summaries):
    totals = {field: sum(row[field] for row in summaries) for field in TOTALS}
    lines = ["# Phase 2A polygon conversion and structural audit", "",
             "These counts describe the inputs scanned by this run.", "", "| Metric | Count |", "|---|---:|"]
    lines.extend(f"| {key.replace('_', ' ')} | {value} |" for key, value in totals.items())
    lines.extend(["",
        "Original boxes are structurally valid five-column input rows before duplicate removal.",
        "Detected polygons are rows with an ID column and at least three complete coordinate pairs.",
        "Converted polygons passed class and geometry checks before image-level review.",
        "Recovered images were retained with converted boxes and would have failed the box-only parser.",
        "Remaining invalid annotations are counted once per invalid or ambiguous row within each image. "
        "File-level and image-level issues are listed separately in issues.csv.",
        "Class distribution compares original valid rows and conversion candidates with the boxes "
        "actually kept in the derived exports.",
        "",
        "The strict bounding-box audit checked emitted image/label pairing, box validity and totals.",
        "Review the indexed side-by-side previews for semantic and geometric suitability.", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def export_reports(directory):
    """Package report files and previews without including any dataset exports."""
    archive = directory.with_name(directory.name + "-reports.zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zipped:
        files = [*directory.glob("*.csv"), directory / "report.md",
                 *(directory / "previews").glob("*.png")]
        for path in sorted(files):
            zipped.write(path, path.relative_to(directory))
    return archive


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
        issues, class_rows, preview_rows = [], [], []
        preview_dir = destination / "previews"
        preview_dir.mkdir()
        summaries = [clean_source(name, manifest, destination / "datasets" / name,
                                  issues, class_rows, preview_dir, preview_rows)
                     for name, manifest in manifests.items()]
        write_csv(destination / "summary.csv", ("dataset", *TOTALS), summaries)
        write_csv(destination / "issues.csv", FIELDS, issues)
        write_csv(destination / "class_distribution.csv",
                  ("dataset", "class_id", "class_name", *CLASS_COUNTS, "retained_boxes"), class_rows)
        write_csv(destination / "preview_index.csv", ("dataset", "split", "image", "preview", "polygons"),
                  preview_rows)
        audit_output(destination, summaries)
        write_report(destination, summaries)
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
