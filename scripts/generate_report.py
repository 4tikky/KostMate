"""Write audit tables, plots and stratified samples from measured records."""
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from scripts.common import write_csv

SUMMARY = ("dataset url version license attribution version_evidence license_evidence "
           "original_images augmented_images access_error status images readable_images "
           "unreadable_images unique_files annotated_images missing_labels empty_labels "
           "bounding_boxes classes train val test").split()
ACTIONS = {
    "missing_label": "Recover annotations or verify intentional background.",
    "empty_label": "Verify all target objects are absent before using as background.",
    "unreadable_image": "Recover image and recheck corresponding label.",
    "orphan_label": "Find the matching image or quarantine during preparation.",
    "class_name_collision": "Compare class definitions and inspect sampled instances.",
    "class_count_mismatch": "Reconcile nc and names with the original export.",
    "invalid_manifest": "Check layout and obtain a valid original data.yaml.",
    "shared_label_stem": "Verify which image owns the annotation file.",
    "overlapping_class_boxes": "Review potentially ambiguous labels visually.",
}


def charts(folder, summaries, records, distribution, candidates, mappings):
    def finish(name, title):
        plt.title(title)
        plt.tight_layout()
        plt.savefig(folder / f"{name}.png", dpi=140)
        plt.close()

    audited = [row for row in summaries if row["status"] == "audited"]
    names = [row["dataset"] for row in audited]
    plt.figure(figsize=(9, 4))
    plt.barh(names, [row["images"] for row in audited])
    plt.xlabel("Images")
    finish("image_counts", "Images per dataset")
    plt.figure(figsize=(9, 4))
    offsets = [0] * len(names)
    for split in ("train", "val", "test"):
        counts = [row[split] for row in audited]
        plt.barh(names, counts, left=offsets, label=split)
        offsets = [a + b for a, b in zip(offsets, counts)]
    plt.legend()
    finish("split_distribution", "Source split distribution")
    readable = [row for row in records if row["size"]]
    if readable:
        _, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].scatter(*zip(*(row["size"] for row in readable)), alpha=0.4)
        axes[0].set(xlabel="Width (px)", ylabel="Height (px)")
        axes[1].hist([row["size"][0] / row["size"][1] for row in readable], bins=20)
        axes[1].set(xlabel="Width / height", ylabel="Images")
        finish("image_resolution", "Image resolution and aspect ratio")
    areas = [w * h for row in records for _, _, _, w, h in row["boxes"]]
    if areas:
        plt.figure()
        plt.hist(areas, bins=20, range=(0, 1))
        plt.xlabel("Fraction of image area")
        plt.ylabel("Valid boxes")
        finish("box_sizes", "Bounding box area distribution")
    if distribution:
        plt.figure(figsize=(10, max(4, len(distribution) * .25)))
        names = [f'{row["dataset"]}/{row["class_name"]} [{row["class_id"]}]' for row in distribution]
        plt.barh(names, [row["instances"] for row in distribution])
        plt.xlabel("Valid annotated instances")
        finish("class_distribution", "Object instances per source class")
    targets = {(row["dataset"], row["class_id"]): row["proposed_name"] for row in mappings
               if row["decision"] == "include" and row["proposed_name"] in candidates}
    if targets:
        unique_images = defaultdict(set)
        instances = Counter()
        for row in readable:
            for box in row["boxes"]:
                target = targets.get((row["dataset"], box[0]))
                if target:
                    unique_images[target].add(row["sha256"])
                    instances[target] += 1
        _, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True)
        axes[0].barh(candidates, [len(unique_images[name]) for name in candidates])
        axes[0].set_xlabel("Readable byte-unique images")
        axes[1].barh(candidates, [instances[name] for name in candidates])
        axes[1].set_xlabel("Valid instances in readable files")
        finish("candidate_comparison", "Reviewed candidate coverage")


def samples(folder, records, labels):
    strata = defaultdict(dict)
    for row in records:
        if row["size"]:
            for class_id in {box[0] for box in row["boxes"]}:
                rows = strata[row["dataset"], class_id].setdefault(row["split"], [])
                if len(rows) < 3:
                    rows.append(row)
    index = []
    for (dataset, class_id), splits in sorted(strata.items()):
        files = [(split, rows[i]) for i in range(3) for split, rows in sorted(splits.items())
                 if i < len(rows)][:6]
        sheet = Image.new("RGB", (960, ((len(files) + 2) // 3) * 255), "white")
        filename = f"{dataset}_{class_id}.png"
        for position, (split, row) in enumerate(files):
            with Image.open(row["path"]) as opened:
                preview = opened.convert("RGB")
            preview.thumbnail((310, 222))
            width, height = preview.size
            draw = ImageDraw.Draw(preview)
            for label, x, y, w, h in row["boxes"]:
                color = "lime" if label == class_id else "orange"
                left, top = (x - w / 2) * width, (y - h / 2) * height
                draw.rectangle((left, top, (x + w / 2) * width, (y + h / 2) * height),
                               outline=color, width=2)
                draw.text((max(0, left), max(0, top)), labels[dataset][label],
                          fill=color, stroke_width=1, stroke_fill="black")
            x, y = position % 3 * 320, position // 3 * 255
            sheet.paste(preview, (x, y))
            ImageDraw.Draw(sheet).text((x + 4, y + 225), f"{position + 1}. {split}", fill="black")
            index.append(dict(sheet=filename, position=position + 1, dataset=dataset,
                              class_id=class_id, class_name=labels[dataset][class_id],
                              split=split, image=row["image"], manual_review="pending"))
        sheet.save(folder / filename)
    write_csv(folder / "index.csv", "sheet position dataset class_id class_name split image manual_review".split(), index)


def generate(folder, sources, categories, summaries, labels, records, issues, duplicates, threshold):
    folder.mkdir(parents=True, exist_ok=True)
    figures, previews = folder / "figures", folder / "samples"
    for directory in (figures, previews):
        directory.mkdir(exist_ok=True)
    candidates = [candidate for group in categories.values() for candidate in group]
    write_csv(folder / "dataset_summary.csv", SUMMARY, summaries)
    instances, images = Counter(), Counter()
    resolution = Counter()
    for row in records:
        keys = [(row["dataset"], box[0]) for box in row["boxes"]]
        instances.update(keys)
        images.update(set(keys))
        if row["size"]:
            resolution.update([(row["dataset"], *row["size"])])
    distribution, mappings = [], []
    for source in sources:
        dataset = source["id"]
        overrides = source.get("class_mapping", {})
        for class_id, label in labels[dataset].items():
            key = dataset, class_id
            distribution.append(dict(dataset=dataset, class_id=class_id, class_name=label,
                                     images=images[key], instances=instances[key]))
            review = overrides.get(label, {})
            mappings.append(dict(dataset=dataset, class_id=class_id, original_name=label,
                                 proposed_name=review.get("target", ""),
                                 decision=review.get("decision", "pending_review"),
                                 reason=review.get("reason", "Verify semantic meaning in the source and contact sheets."),
                                 additional_annotation=review.get("additional_annotation",
                                     "Review other target objects in these images before mixing sources.")))
    write_csv(folder / "class_distribution.csv", "dataset class_id class_name images instances".split(), distribution)
    write_csv(folder / "class_mapping.csv",
              "dataset class_id original_name proposed_name decision reason additional_annotation".split(), mappings)
    write_csv(folder / "resolution_distribution.csv", "dataset width height aspect_ratio images".split(),
              [dict(dataset=d, width=w, height=h, aspect_ratio=w/h, images=n)
               for (d, w, h), n in sorted(resolution.items())])
    write_csv(folder / "box_sizes.csv", "dataset split image class_id width height area".split(),
              [dict(dataset=row["dataset"], split=row["split"], image=row["image"],
                    class_id=c, width=w, height=h, area=w*h)
               for row in records for c, _, _, w, h in row["boxes"]])
    write_csv(folder / "data_quality_issues.csv", "dataset split image line issue corrective_action".split(),
              [dict(dataset=d, split=s, image=i, line=line, issue=code,
                    corrective_action=ACTIONS.get(code, "Compare with source and correct only in a derived dataset."))
               for d, s, i, line, code in issues])
    write_csv(folder / "duplicate_report.csv", "group_id match_types cross_source cross_split dataset split image sha256".split(),
              duplicates)
    if records:
        charts(figures, summaries, records, distribution, candidates, mappings)
    samples(previews, records, labels)
    checked = sum(row["status"] == "audited" for row in summaries)
    groups = len({row["group_id"] for row in duplicates})
    leak_groups = len({row["group_id"] for row in duplicates if row["cross_split"]})
    counts = (f"{len(records)} image files, {sum(instances.values())} valid box instances, "
              f"{len(issues)} automatic issue flags, {groups} duplicate groups, "
              f"and {leak_groups} groups spanning splits.") if records else (
                  "Image, annotation, and duplicate measurements are unavailable.")
    report = [
        "# KostMate Phase 1 dataset audit", "",
        f"Audited {checked} of {len(sources)} candidate sources. {counts}", "",
        "| Dataset | Status | Images | Valid boxes | Access result |", "|---|---|---:|---:|---|",
    ]
    for row in summaries:
        report.append(f'| {row["dataset"]} | {row["status"]} | {row.get("images", "—")} | '
                      f'{row.get("bounding_boxes", "—")} | {row["access_error"] or "—"} |')
    report.extend(["", "## Interpretation", "",
        "The summary CSV records source URLs, license and version evidence, split counts and annotation counts. "
        "A blank field is unavailable. Unique files are counted by SHA-256. Annotated images have at least "
        "one structurally valid box. Instances include valid boxes paired to unreadable files, which are flagged.",
        "",
        f"Near matches use 64-bit difference hashes (including horizontal flips), Hamming distance ≤ {threshold}, "
        "and connected components across all available sources. Review near matches and probable augmentation "
        "lineages manually. Crops, rotations and other strong edits can evade detection. Check each group for "
        "split leakage before any future split.",
        "",
        "The box-size CSV uses normalized width, height and area. Per-class counts use the "
        "exact published class ID.", "",
        "Structural validation does not establish semantic accuracy, label completeness, or license. Use the "
        "sample index and manual-review protocol to verify labels, omissions and domain fit. Class mappings "
        "remain pending per raw class until a reviewer records a decision. Empty labels may be intentional.",
        "", "See [feasibility and source alternatives](feasibility_recommendation.md) and "
        "[the review protocol](../docs/manual_review.md).", ""])
    (folder / "dataset_audit.md").write_text("\n".join(report), encoding="utf-8")
