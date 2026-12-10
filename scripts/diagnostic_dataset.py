"""Build reproducible diagnostic inputs and inspect the approved dataset without changing it."""

import argparse
import shutil
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageOps

from scripts.common import ROOT, read_yaml, write_csv
from scripts.detect_duplicates import duplicate_groups, mirrored_hash, signatures_from_pixels
from scripts.model_evaluation import annotate, labels_for, normalized_to_xyxy
from scripts.model_training import verify_approved, write_json
from scripts.prepare_dataset import digest
from scripts.validate_annotations import validate
from scripts.verify_browser_model import CLASSES

FOCUS = {"apple", "milk", "egg", "shampoo", "lipstick", "toothbrush"}
SPEC = ROOT / "configs/phase3.yaml"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
NAMES = dict(enumerate(CLASSES))


def cache_labels(approved, records):
    return {row["file"]: labels_for(approved, row, NAMES) for row in records}


def pick_validation(records, labels, per_class=4, seed=26):
    """Pick distinct groups per class with source diversity and mixed examples where available."""
    pool = defaultdict(list)
    for row in records:
        if row["split"] != "val":
            continue
        for cls in {box[0] for box in labels[row["file"]]}:
            pool[cls].append(row)
    selected = defaultdict(set)
    coverage = {}
    for cls, name in NAMES.items():
        groups, sources = set(), set()
        candidate_groups = {row["group"] for row in pool[cls]}
        for rank in range(min(per_class, len(candidate_groups))):
            def priority(row):
                mixed = len({box[0] for box in labels[row["file"]]}) > 1
                return (row["evaluation_lineage"] == "known_augmented" or row["augmented"].lower() == "true",
                        row["dataset"] in sources, mixed != bool(rank % 2),
                        row["evaluation_lineage"] != "verified_original",
                        sha256(f"{seed}:{name}:{row['sha256']}".encode()).hexdigest())
            row = min((r for r in pool[cls] if r["group"] not in groups), key=priority)
            groups.add(row["group"])
            sources.add(row["dataset"])
            selected[row["file"]].add(name)
        coverage[name] = {"available_groups": len(candidate_groups), "sampled_groups": len(groups),
                          "sources_sampled": sorted(sources)}
    return selected, coverage


def prepare_inputs(output, approved=None, external=None, per_class=4, *, fixtures=None):
    if per_class < 1:
        raise ValueError("Choose at least one validation group per class.")
    (output / "images").mkdir(parents=True, exist_ok=False)
    manifest = {"dataset_sha256": None, "validation_coverage": None, "cases": []}
    approved_hashes = defaultdict(set)

    def stage(path, kind, **details):
        case_id = f"{kind}-{len(manifest['cases']) + 1:04d}"
        name = case_id + path.suffix.lower()
        shutil.copyfile(path, output / "images" / name)
        manifest["cases"].append(dict(id=case_id, file=path.name, image=name, cohort=kind,
                                      sha256=digest(path), **details))

    if approved:
        spec = read_yaml(SPEC)["dataset"]
        records, names = verify_approved(approved, spec)
        if NAMES != names:
            raise ValueError("Approved class order differs from the baseline model.")
        labels = cache_labels(approved, records)
        selected, coverage = pick_validation(records, labels, per_class)
        manifest.update(dataset_sha256=spec["sha256"], validation_coverage=coverage)
        for row in records:
            approved_hashes[row["sha256"]].add(row["split"])
            if row["file"] in selected:
                stage(approved / "images/val" / row["file"], "val", source=row["dataset"],
                      group=row["group"], selected_for=sorted(selected[row["file"]]),
                      lineage=row["evaluation_lineage"], labels=labels[row["file"]])
    for folder, kind in ((external, "external"), (fixtures, "fixture")):
        if folder is None:
            continue
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            sidecar = path.with_suffix(".txt")
            labels = None
            if sidecar.is_file():
                labels, problems = validate(sidecar, NAMES)
                if problems:
                    raise ValueError(f"Invalid external label file {sidecar.name}: {problems}")
            stage(path, kind, labels=labels)
    if not manifest["cases"]:
        raise ValueError("Provide an approved dataset or a directory with diagnostic images.")
    hashes = defaultdict(set)
    for case in manifest["cases"]:
        hashes[case["sha256"]].add(case["cohort"])
    manifest["exact_overlap_across_cohorts"] = sorted(key for key, kinds in hashes.items() if len(kinds) > 1)
    manifest["external_exact_overlap_with_approved"] = {
        case["id"]: sorted(approved_hashes[case["sha256"]]) for case in manifest["cases"]
        if case["cohort"] == "external" and case["sha256"] in approved_hashes
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def dataset_audit(approved, out, near_threshold=5, review_per_class=6):
    """Audit aggregates, residual visual duplicate candidates and a manual inspection queue."""
    if not 0 <= near_threshold <= 10 or review_per_class < 1:
        raise ValueError("Choose a Hamming threshold from 0 to 10 and at least one review case.")
    spec = read_yaml(SPEC)["dataset"]
    records, names = verify_approved(approved, spec)
    if names != NAMES:
        raise ValueError("Unexpected class ordering.")
    out.mkdir(parents=True, exist_ok=True)
    labels = cache_labels(approved, records)
    box_counts, cooccurrence, dimensions = Counter(), Counter(), defaultdict(list)
    sources, image_counts, groups, lineages = Counter(), Counter(), defaultdict(set), Counter()
    class_lineages = Counter()
    perceptual = []
    for row in records:
        keys = row["split"], row["dataset"]
        sources[keys] += 1
        lineages[(*keys, row["evaluation_lineage"], row["augmented"], row["inclusion_basis"])] += 1
        label = labels[row["file"]]
        present = {cls for cls, *_ in label}
        for cls, *coords in label:
            key = (*keys, names[cls])
            box_counts[key] += 1
            dimensions[key].append(coords[2] * coords[3])
        for cls in present:
            key = (*keys, names[cls])
            image_counts[key] += 1
            groups[key].add(row["group"])
            lineage = "known_augmented" if row["augmented"].lower() == "true" else row["evaluation_lineage"]
            class_lineages[(*key, lineage)] += 1
        for first, second in combinations(sorted(present), 2):
            cooccurrence[(*keys, names[first], names[second])] += 1
        path = approved / "images" / row["split"] / row["file"]
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original)
            perceptual.append(dict(sha256=row["sha256"], dhash=signatures_from_pixels(image),
                                   mirror=mirrored_hash(image), split=row["split"], dataset=row["dataset"], image=row["file"]))
    distribution_rows = []
    for key in sorted(box_counts):
        area = sorted(dimensions[key])
        split, source, cls = key
        distribution_rows.append(dict(split=split, source=source, cls=cls, boxes=box_counts[key],
                                      images=image_counts[key], groups=len(groups[key]),
                                      known_augmented=class_lineages[(*key, "known_augmented")],
                                      verified_original=class_lineages[(*key, "verified_original")],
                                      unverified=class_lineages[(*key, "unverified")],
                                      median_normalized_area=area[len(area) // 2]))
    write_csv(out / "class_by_source.csv", ("split", "source", "cls", "boxes", "images", "groups",
                                            "known_augmented", "verified_original", "unverified", "median_normalized_area"), distribution_rows)
    write_csv(out / "lineage.csv", ("split","source","lineage","augmented","inclusion_basis","images"),
              [dict(zip(("split","source","lineage","augmented","inclusion_basis","images"), (*k, n)))
               for k, n in sorted(lineages.items())])
    write_csv(out / "cooccurrence.csv", ("split","source","class_a","class_b","images"),
              [dict(zip(("split","source","class_a","class_b","images"), (*k, n)))
               for k, n in sorted(cooccurrence.items())])
    cross = [row for row in duplicate_groups(perceptual, near_threshold) if row["cross_split"]]
    write_csv(out / "cross_split_visual_candidates.csv",
              ("group_id","match_types","cross_source","cross_split","dataset","split","image","sha256"), cross)
    write_json(out / "audit_summary.json", dict(
        dataset_sha256=spec["sha256"], splits=spec["splits"], independent_groups=len({r["group"] for r in records}),
        images_by_source=[{"split": k[0], "source": k[1], "images": n} for k, n in sorted(sources.items())],
        class_groups_by_split={
            split: {cls: len(set().union(*(g for (s, _, c), g in groups.items() if s == split and c == cls)))
                    for cls in CLASSES} for split in spec["splits"]
        },
        near_threshold=near_threshold,
        cross_split_visual_candidate_groups=len({row["group_id"] for row in cross}),
        cross_split_visual_candidate_images=len(cross),
        interpretation="dHash candidates need visual confirmation. Known augmentation flags and labels can be incomplete."
    ))
    write_review_queue(approved, out, records, labels, review_per_class)


def write_review_queue(approved, out, records, labels, per_class):
    pictures = out / "review_previews"
    pictures.mkdir(exist_ok=True)
    chosen = []
    for split in ("train", "val", "test"):
        # Reuse the sampling policy for each split without changing provenance.
        rows = [dict(row, split="val") for row in records if row["split"] == split]
        selections, _ = pick_validation(rows, labels, per_class)
        chosen.extend((row, selections[row["file"]] & FOCUS) for row in records
                      if row["split"] == split and row["file"] in selections and selections[row["file"]] & FOCUS)
    for row, focus in chosen:
        name = Path(row["file"]).with_suffix(".jpg").name
        with Image.open(approved / "images" / row["split"] / row["file"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        marks = normalized_to_xyxy(labels[row["file"]], *image.size)
        annotate(image, [(box, NAMES[cls], "#4ade80") for cls, box in marks])
        image.thumbnail((600, 600))
        image.save(pictures / name, quality=88)
    fields = ("file","split","source","group","focus","preview","object_vs_group_boxes","missing_objects",
              "semantic_consistency","brand_and_packaging","visual_context","notes")
    write_csv(out / "manual_review.csv", fields,
              [dict(file=row["file"], split=row["split"], source=row["dataset"], group=row["group"],
                    focus="+".join(sorted(focus)), preview=f"review_previews/{Path(row['file']).stem}.jpg")
               for row, focus in chosen])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--approved", type=Path)
    prepare.add_argument("--external", type=Path)
    prepare.add_argument("--per-class", type=int, default=4)
    prepare.add_argument("--fixtures", type=Path)
    audit = commands.add_parser("audit")
    audit.add_argument("approved", type=Path)
    audit.add_argument("output", type=Path)
    options = cli.parse_args()
    if options.command == "prepare":
        prepare_inputs(options.output, options.approved, options.external, options.per_class, fixtures=options.fixtures)
    else:
        dataset_audit(options.approved, options.output)


if __name__ == "__main__":
    main()
