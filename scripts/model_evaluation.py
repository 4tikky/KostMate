"""Dataset visualization, split-specific evaluation, and qualitative error diagnostics."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.common import write_csv
from scripts.model_training import dataset_counts, write_json
from scripts.validate_annotations import validate

METRIC_COLUMNS = ("split", "precision", "recall", "f1", "map50", "map50_95",
                  "preprocess_ms", "inference_ms", "postprocess_ms")
PER_CLASS = ("split", "class_id", "class_name", "instances", "precision", "recall", "f1", "ap50", "ap50_95")
PALETTE = {"correct": "#4ade80", "false_positive": "#f97316", "false_negative": "#fb7185",
           "wrong_class": "#facc15", "poor_localization": "#c084fc", "small_object": "#38bdf8"}


def harmonic(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def extract_metrics(metrics, split, names, class_instances):
    p, r, ap50, ap = map(float, metrics.box.mean_results())
    timing = metrics.speed
    row = dict(split=split, precision=p, recall=r, f1=harmonic(p, r), map50=ap50, map50_95=ap,
               **{f"{key}_ms": timing.get(key) for key in ("preprocess", "inference", "postprocess")})
    indices = {int(cls): i for i, cls in enumerate(metrics.box.ap_class_index)}
    details = []
    for cls, name in names.items():
        values = dict(precision=None, recall=None, f1=None, ap50=None, ap50_95=None)
        if cls in indices:
            cp, cr, ca50, ca = map(float, metrics.box.class_result(indices[cls]))
            values = dict(precision=cp, recall=cr, f1=harmonic(cp, cr), ap50=ca50, ap50_95=ca)
        details.append(dict(split=split, class_id=cls, class_name=name,
                            instances=class_instances.get(cls, 0), **values))
    return row, details


def labels_for(root, row, names):
    label = root / "labels" / row["split"] / Path(row["file"]).with_suffix(".txt")
    boxes, problems = validate(label, names)
    if problems or not boxes:
        raise ValueError(f"Invalid or empty label: {label}")
    return boxes


def summarize_dataset(root, records, names, out):
    """Generate measured class/group counts and stratified annotated examples."""
    from matplotlib import pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    images, groups = defaultdict(set), defaultdict(set)
    samples = {}
    for record in records:
        split = record["split"]
        for cls, *coords in labels_for(root, record, names):
            key = split, cls
            counts[split][cls] += 1
            images[key].add(record["file"])
            groups[key].add(record["group"])
            if split == "val":
                samples.setdefault(cls, record)
    rows = [dict(split=split, class_id=cls, class_name=name, boxes=counts[split][cls],
                 images=len(images[split, cls]), groups=len(groups[split, cls]))
            for split in ("train", "val", "test") for cls, name in names.items()]
    write_csv(out / "dataset_distribution.csv", tuple(rows[0]), rows)
    write_json(out / "dataset_split_counts.json", dataset_counts(records))
    fig, ax = plt.subplots(figsize=(10, 6))
    ids = list(names)
    for i, split in enumerate(("train", "val", "test")):
        ax.bar(np.arange(len(ids)) + (i - 1) * .26, [counts[split][c] for c in ids], .26, label=split)
    ax.set_xticks(np.arange(len(ids)), list(names.values()), rotation=35, ha="right")
    ax.set_ylabel("Bounding boxes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "class_imbalance.png")
    plt.close(fig)
    tiles = []
    for cls, record in samples.items():
        path = root / "images" / record["split"] / record["file"]
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        boxes = normalized_to_xyxy(labels_for(root, record, names), *image.size)
        annotate(image, [(box, names[c], "#4ade80") for c, box in boxes])
        image.thumbnail((275, 190))
        tiles.append((names[cls], image))
    if tiles:
        sheet = Image.new("RGB", (840, ((len(tiles) + 2) // 3) * 215), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (name, tile) in enumerate(tiles):
            x, y = (i % 3) * 280, (i // 3) * 215
            draw.text((x + 4, y + 2), name, fill="black")
            sheet.paste(tile, (x + 4, y + 17))
        sheet.save(out / "annotation_examples.jpg")
    return rows


def normalized_to_xyxy(boxes, width, height):
    return [(c, ((x - w / 2) * width, (y - h / 2) * height,
                  (x + w / 2) * width, (y + h / 2) * height)) for c, x, y, w, h in boxes]


def annotate(image, marks):
    draw = ImageDraw.Draw(image)
    for box, label, color in marks:
        draw.rectangle(tuple(box), outline=color, width=max(2, round(min(image.size) / 240)))
        x, y = max(0, box[0]), max(0, box[1] - 13)
        draw.text((x, y), label, fill=color, stroke_width=2, stroke_fill="black")


def iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def match_boxes(truth, predictions, threshold=.50):
    """Greedy class-agnostic IoU matches plus unmatched same-class localization hints."""
    pairs, used_truth, used_pred = [], set(), set()
    overlaps = sorted(((iou(t[1], p[1]), ti, pi) for ti, t in enumerate(truth)
                       for pi, p in enumerate(predictions)), reverse=True)
    for overlap, ti, pi in overlaps:
        if overlap < threshold:
            break
        if ti not in used_truth and pi not in used_pred:
            pairs.append((ti, pi, "correct" if truth[ti][0] == predictions[pi][0] else "wrong_class"))
            used_truth.add(ti)
            used_pred.add(pi)
    for overlap, ti, pi in overlaps:
        if .1 <= overlap < threshold and ti not in used_truth and pi not in used_pred and truth[ti][0] == predictions[pi][0]:
            pairs.append((ti, pi, "poor_localization"))
            used_truth.add(ti)
            used_pred.add(pi)
    pairs.extend((ti, None, "false_negative") for ti in range(len(truth)) if ti not in used_truth)
    pairs.extend((None, pi, "false_positive") for pi in range(len(predictions)) if pi not in used_pred)
    return pairs


def prediction_boxes(result):
    return [(int(cls), tuple(map(float, box)), float(score))
            for box, cls, score in zip(result.boxes.xyxy.cpu(), result.boxes.cls.cpu(), result.boxes.conf.cpu())]


def evaluate_split(model, split, data_yaml, reports, names, class_instances, *, imgsz=640, batch=16, device=0):
    if split not in ("val", "test"):
        raise ValueError("Use validation or the locked held-out test split")
    dedicated = reports / "figures" / split
    if dedicated.exists():
        raise FileExistsError(f"{split} evaluation exists. Preserve it in this experiment.")
    if dict(model.names) != names:
        raise ValueError("best.pt class ID order does not match approved data.yaml")
    metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device,
                        plots=True, nms=False, project=str(dedicated.parent), name=split, exist_ok=True)
    row, classes = extract_metrics(metrics, split, names, class_instances)
    write_csv(reports / ("validation_metrics.csv" if split == "val" else "test_metrics.csv"),
              METRIC_COLUMNS, [row])
    write_csv(reports / f"{split}_per_class.csv", PER_CLASS, classes)
    from scripts.phase2b_review import read_table
    combined = [row for stage in ("val", "test") for row in
                read_table(reports / f"{stage}_per_class.csv" if (reports / f"{stage}_per_class.csv").is_file() else None)]
    write_csv(reports / "per_class_metrics.csv", PER_CLASS, combined)
    benchmark = reports / "inference_benchmark.csv"
    rows = [r for r in read_table(benchmark if benchmark.is_file() else None) if r["workload"] != f"ultralytics_{split}"]
    rows.extend(dict(workload=f"ultralytics_{split}", backend="PyTorch", device=str(device),
                     stage=key, mean_ms=row[f"{key}_ms"]) for key in ("preprocess", "inference", "postprocess"))
    write_csv(benchmark, ("workload", "backend", "device", "stage", "mean_ms"), rows)
    return row, classes


def analyze_errors(model, root, records, names, reports, *, split="val", confidence=.25,
                   threshold=.50, limit=160, imgsz=640, device=0, seed=26):
    """Inspect a reproducible subset, without feeding the analysis into training."""
    import random

    if split not in ("val", "test"):
        raise ValueError("Error analysis expects val or test.")
    candidates = sorted((row for row in records if row["split"] == split), key=lambda r: r["file"])
    random.Random(seed).shuffle(candidates)
    # Each sampled image is drawn from a different available group before repeats.
    by_group = {}
    for row in candidates:
        by_group.setdefault(row["group"], row)
    subset = list(by_group.values())[:limit]
    out = reports / "predictions" / f"errors_{split}"
    out.mkdir(parents=True, exist_ok=True)
    tally, examples, confusions = Counter(), Counter(), Counter()
    index = []
    for record in subset:
        source = root / "images" / split / record["file"]
        result = model.predict(source=str(source), imgsz=imgsz, conf=confidence, device=device, nms=False, verbose=False)[0]
        image = Image.fromarray(result.orig_img[:, :, ::-1].copy())
        truth = normalized_to_xyxy(labels_for(root, record, names), *image.size)
        predictions = prediction_boxes(result)
        pairs = match_boxes(truth, predictions, threshold)
        tags = {kind for _, _, kind in pairs}
        if any((box[2] - box[0]) * (box[3] - box[1]) < .01 * image.width * image.height for _, box in truth):
            tags.add("small_object")
        tally.update(kind for _, _, kind in pairs)
        for ti, pi, kind in pairs:
            if kind == "wrong_class":
                confusions[names[truth[ti][0]], names[predictions[pi][0]]] += 1
        save_tags = sorted(tag for tag in tags if examples[tag] < 5)
        if save_tags:
            marks = []
            for ti, pi, kind in pairs:
                if ti is not None:
                    c, box = truth[ti]
                    marks.append((box, f"GT {names[c]}", PALETTE[kind]))
                if pi is not None:
                    c, box, conf = predictions[pi]
                    marks.append((box, f"{names[c]} {conf:.2f}", PALETTE[kind]))
            annotate(image, marks)
            target = out / f"{Path(record['file']).stem}.jpg"
            image.save(target)
            examples.update(save_tags)
            index.append(dict(split=split, file=record["file"], examples="|".join(save_tags),
                              annotated_path=target.relative_to(reports).as_posix()))
    write_csv(out / "examples.csv", ("split", "file", "examples", "annotated_path"), index)
    text = [f"## {split} diagnostic images", "", f"Inspected {len(subset)} independent-group examples "
            f"with confidence ≥ {confidence:.2f} and IoU ≥ {threshold:.2f}.",
            "Class-agnostic greedy IoU matching distinguishes localization from category errors. "
            "Unmatched same-class pairs with IoU ≥ 0.10 below the match threshold are poor-localization "
            "examples. This diagnostic matching is separate from the official AP calculation.",
            "", *[f"- {kind}: {n}" for kind, n in sorted(tally.items())], "",
            *[f"- Confusion {a} → {b}: {count}" for (a, b), count in confusions.most_common(10)], "",
            "The small-object tag denotes a ground-truth box under 1% of image area. Inspect the same "
            "examples for partial occlusion and visually similar products. Occlusion was not inferred "
            "automatically. Class imbalance, partial annotations and domain differences are hypotheses.", ""]
    path = reports / f"error_analysis_{split}.md"
    path.write_text("\n".join(text), encoding="utf-8")
    fragments = [p.read_text(encoding="utf-8") for p in sorted(reports.glob("error_analysis_*.md"))]
    (reports / "error_analysis.md").write_text("# Detection error analysis\n\n" + "\n".join(fragments), encoding="utf-8")
    return index


def summarize_experiment(local, names):
    """Update the training summary and model card from the files actually emitted."""
    import json

    from scripts.phase2b_review import read_table
    from scripts.prepare_dataset import digest

    reports = local / "reports"
    dataset = json.loads((reports / "dataset_provenance.json").read_text(encoding="utf-8"))
    attempts_file = reports / "training_attempts.jsonl"
    attempts = [json.loads(line) for line in attempts_file.read_text().splitlines()] if attempts_file.exists() else []
    history = reports / "training_history.csv"
    best = local / "weights/best.pt"
    evaluated = []
    for name in ("validation_metrics.csv", "test_metrics.csv"):
        path = reports / name
        if path.is_file():
            evaluated.extend(read_table(path))
    history_rows = len(read_table(history)) if history.is_file() else 0
    lines = ["# YOLO26n training summary", "", f"Approved dataset SHA-256: `{dataset['sha256']}`",
             f"Observed epoch rows: {history_rows}",
             f"Recorded training time: {sum(row['seconds'] for row in attempts):.1f} seconds.",
             f"Most recent attempt: {attempts[-1]['status'] if attempts else 'not started'}",
             f"best.pt SHA-256: `{digest(best)}`" if best.is_file() else "best.pt not available.", "",
             "Model selection uses validation. Held-out test metrics are reported separately. F1 is the "
             "harmonic mean of the reported precision and recall, with zero when both are zero.", ""]
    metric_lines = [f"- {row['split']}: precision {row['precision']}, recall {row['recall']}, "
                    f"F1 {row['f1']}, mAP@50 {row['map50']}, mAP@50–95 {row['map50_95']}."
                    for row in evaluated] or ["Standalone split evaluation has not been run."]
    lines.extend(metric_lines)
    (reports / "training_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    card = ["# KostMate YOLO26n model card", "",
            "For detecting and counting supported object categories in images for personal inventory. "
            "The detector cannot determine expiration dates, exact brands, remaining contents in opaque "
            "containers, or product safety.", "", "## Supported class IDs", "",
            *[f"- {i} — {name}" for i, name in names.items()], "",
            "## Training data and rights", "",
            f"Approved trusted public-source dataset. SHA-256 `{dataset['sha256']}`.",
            "Source license and attribution fields below were retained from approved exports. "
            "Unknown licenses require confirmation from the source.", ""]
    for source in dataset.get("sources", []):
        card.append(f"- {source['dataset']}: {source.get('license', 'unknown')}; "
                    f"{source.get('attribution') or 'attribution details unavailable'}. {source.get('source_url', '')}")
    distribution = reports / "dataset_distribution.csv"
    if distribution.is_file():
        rows = [row for row in read_table(distribution) if row["split"] == "train"]
        if rows:
            card.extend(["", "Training bounding boxes per class: " + ", ".join(
                f"{row['class_name']} {row['boxes']}" for row in rows) + "."])
    card.extend(["", "## Evaluation", "", *metric_lines, "",
                 "## Limitations", "",
                 "Structural auditing does not establish complete or correct semantic labels. "
                 "Classes have unequal samples and coverage. Review shampoo, toothbrush, lipstick "
                 "and serum separately. Some capture-session and augmentation lineage remains "
                 "unverified. Public dataset scores do not establish generalization to Indonesian "
                 "student housing. Evaluate independently collected boarding-house images separately.",
                 ""])
    (reports / "model_card.md").write_text("\n".join(card), encoding="utf-8")
