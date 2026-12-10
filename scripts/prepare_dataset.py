"""Inventory, review, and prepare group-isolated Phase 2B YOLO candidates."""
import argparse
import csv
import hashlib
import itertools
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from scripts.clean_annotations import checked_classes, split_pairs
from scripts.common import ROOT, SOURCES, read_yaml, write_csv
from scripts.detect_duplicates import mirrored_hash, signatures
from scripts.preparation_groups import SPLIT_RATIOS, assign_groups, assign_splits, evaluation_eligible, group_classes, moderately_balance
from scripts.restore_datasets import dataset_manifest, source_ids
from scripts.validate_annotations import validate

CONFIG = ROOT / "configs/phase2b.yaml"
MANIFEST = ("file", "dataset", "source_split", "source_image", "group", "split",
            "augmented", "sha256", "label_sha256", "boxes", "inclusion_basis", "evaluation_lineage")
CANDIDATES = ("full", "moderate", "mvp")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(raw, ids):
    rows, catalogs = [], {}
    for dataset in ids:
        manifest = dataset_manifest(raw / dataset)
        classes = checked_classes(read_yaml(manifest), manifest)
        catalogs[dataset] = classes
        for _, split, pairs, labels in split_pairs(manifest.parent):
            if labels != {label for _, label in pairs} or len(labels) != len(pairs):
                raise ValueError(f"{dataset}/{split}: unmatched or shared Phase 2A labels")
            for image, label in pairs:
                boxes, issues = validate(label, classes)
                if issues or not boxes:
                    raise ValueError(f"Expected audited bbox-only Phase 2A labels: {label}")
                with Image.open(image) as opened:
                    opened.load()
                    exact, perceptual = signatures(image, opened)
                    mirror = mirrored_hash(opened)
                rows.append(dict(dataset=dataset, split=split, path=image,
                                 image=image.relative_to(manifest.parent).as_posix(),
                                 boxes=[(classes[c], *coords) for c, *coords in boxes],
                                 sha256=exact, dhash=perceptual, mirror=mirror))
    return rows, catalogs


@dataclass
class PreparationCache:
    """Runtime cache with input and settings checks before reviewed materialization."""
    key: tuple = ()
    rows: list | None = None
    catalogs: dict | None = None
    groups: dict | None = None
    prior_matched: int = 0

    def load(self, raw, ids, config, prior=None):
        paths = []
        for dataset in ids:
            manifest = dataset_manifest(raw / dataset)
            paths.append(manifest)
            for _, _, pairs, labels in split_pairs(manifest.parent):
                paths.extend(sorted({path for image, label in pairs for path in (image, label)} | labels))
        stamps = []
        for path in paths:
            if path.is_file():
                stat = path.stat()
                stamps.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
            else:
                stamps.append((str(path), None, None, None))
        inputs = (str(raw.resolve()), tuple(ids), tuple(stamps))
        grouping = json.dumps({key: config.get(key) for key in (
            "near_threshold", "session_patterns", "augmentation_patterns", "video_assignments")}, sort_keys=True)
        key = inputs, grouping, (str(prior), digest(prior)) if prior else None
        if self.key != key:
            if not self.key or self.key[0] != inputs:
                self.rows, self.catalogs = inventory(raw, ids)
            else:
                self.rows = [dict(row) for row in self.rows]
            self.groups, self.prior_matched = assign_groups(self.rows, config, prior)
            self.key = key
        return self.rows, self.catalogs, self.groups, self.prior_matched


def mapping_catalog(catalogs, config, targets):
    mappings, report = {}, []
    for dataset, classes in catalogs.items():
        overrides = config.get("mappings", {}).get(dataset, {})
        if unknown := set(overrides) - set(classes.values()):
            raise ValueError(f"{dataset}: review uses unknown labels {sorted(unknown)}")
        for label in classes.values():
            normalized = "_".join(label.casefold().strip().replace("-", " ").replace("_", " ").split())
            suggested = config.get("suggestions", {}).get(normalized, normalized)
            decision = overrides.get(label, {})
            status = decision.get("decision", "pending")
            target, evidence = decision.get("target", ""), decision.get("evidence", "")
            policy = (config.get("review_mode") == "trusted_public_dataset"
                      and decision.get("mapping_basis") == "trusted_public_label_policy")
            if (status not in ("include", "exclude", "pending")
                    or (status != "pending" and not policy and not str(evidence or "").strip())
                    or (status == "include" and target not in targets)):
                raise ValueError(f"Incomplete or invalid mapping review for {dataset}/{label}")
            mappings[dataset, label] = status, target
            report.append(dict(dataset=dataset, original_class=label,
                               suggested_target=suggested if suggested in targets else "",
                               decision=status, target=target if status == "include" else "",
                               evidence=evidence, class_review=("trusted_public_label_policy" if policy else
                                                               "verify semantics" if status == "pending" else "reviewed"),
                               reason=decision.get("reason", "")))
    return mappings, report


def select(rows, mappings, targets, config):
    """Require documented target coverage before removing reviewed non-target labels."""
    trusted = config.get("review_mode") == "trusted_public_dataset"
    sampling = config.get("sampling_review", False) and not trusted
    if sampling:
        from scripts.sampling_review import risk_flags

    categories = {name: category for category, names in config["candidates"].items() for name in names}
    selected, excluded = [], {}
    for record in rows:
        row = dict(record)
        key = row["dataset"], row["image"]
        review = config.get("image_review", {}).get(key[0], {}).get(key[1])
        if review is None:
            review = {} if sampling else config.get("source_coverage", {}).get(key[0], {})
        labels = [(mappings[row["dataset"], name], coords) for name, *coords in row["boxes"]]
        mapped = [(target, *coords) for (status, target), coords in labels
                  if status == "include" and target in targets]
        classes = {box[0] for box in mapped}
        individual = bool(str(review.get("evidence") or "").strip()
                          and targets <= set(review.get("classes", [])))
        sampled = False
        if sampling and not individual and row["image"] not in config.get("image_review", {}).get(key[0], {}):
            accepted = config.get("accepted_strata", {}).get(key[0], {})
            sampled = (bool(classes) and all(accepted.get(name, {}).get("evidence")
                                             and accepted[name].get("assessment_sha256") for name in classes)
                       and not risk_flags(row, {target for (status, target), _ in labels
                                                if status == "include"}, categories, config.get("held_cosmetic_labels", ())))
        if review.get("exclude"):
            reason = review.get("reason", "manual_exclusion")
        elif any(status == "pending" for (status, _), _ in labels):
            reason = "mapping_pending"
        elif not (trusted or individual or sampled):
            reason = "target_coverage_pending"
        elif not mapped:
            reason = "no_selected_objects"
        elif len(mapped) != len(set(mapped)):
            reason = "remapping_collision"
        else:
            row["mapped"] = sorted(mapped)
            row["inclusion_basis"] = "accepted_public_source_annotations" if trusted else (
                "sampling_based_acceptance" if sampled else (
                "individually_reviewed" if row["image"] in config.get("image_review", {}).get(key[0], {})
                else "source_coverage_review"))
            original = config.get("verified_originals", {}).get(key[0], {}).get(key[1], {})
            row["verified_original"] = (original.get("sha256") == row["sha256"]
                                        and bool(original.get("evidence")) and not row["augmented"])
            row["train_only"] = (key[0] in config.get("uncertain_eval_sources", [])
                                 and not row["verified_original"])
            selected.append(row)
            continue
        excluded[key] = reason
    return selected, excluded


def deduplicate_exact(rows, excluded):
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["sha256"]].append(row)
    result = []
    for copies in by_hash.values():
        consistent = len({tuple(row["mapped"]) for row in copies}) == 1
        chosen = min(copies, key=lambda row: (row["augmented"], row["dataset"], row["image"]))
        for row in copies:
            if consistent and row is chosen:
                result.append(row)
            else:
                excluded[row["dataset"], row["image"]] = (
                    "exact_duplicate" if consistent else "conflicting_exact_duplicate_labels")
    return result


def distribution(rows, field, stage):
    counts = defaultdict(lambda: [0, 0, set()])
    for row in rows:
        seen = set()
        for name, *_ in row[field]:
            counts[row["dataset"], name][0] += 1
            seen.add(name)
        for name in seen:
            item = counts[row["dataset"], name]
            item[1] += 1
            item[2].add(row["group"])
    return [dict(stage=stage, dataset=source, class_name=name, boxes=values[0],
                 images=values[1], groups=len(values[2]))
            for (source, name), values in sorted(counts.items())]


def validate_yolo(folder):
    config = read_yaml(folder / "data.yaml")
    classes = checked_classes(config, folder / "data.yaml")
    with (folder / "dataset_manifest.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError("Cannot validate an empty candidate")
    expected_ids = set(range(len(classes)))
    seen_groups, seen_hashes, filenames, observed_ids = {}, {}, set(), set()
    for row in records:
        split, name = row["split"], row["file"]
        if split not in SPLIT_RATIOS or Path(name).name != name or name in filenames:
            raise ValueError("Invalid or duplicate manifest filename or split")
        filenames.add(name)
        if seen_groups.setdefault(row["group"], split) != split:
            raise ValueError("Leakage: group spans multiple splits")
        if seen_hashes.setdefault(row["sha256"], split) != split:
            raise ValueError("Leakage: an exact image spans multiple splits")
        if split != "train" and row["augmented"] == "True":
            raise ValueError("An identifiable augmented sample entered evaluation")
        image = folder / "images" / split / name
        label = folder / "labels" / split / Path(name).with_suffix(".txt")
        boxes, issues = validate(label, classes)
        if (issues or not boxes or len(boxes) != int(row["boxes"])
                or digest(label) != row["label_sha256"] or digest(image) != row["sha256"]):
            raise ValueError(f"Candidate verification failed: {name}")
        observed_ids.update(box[0] for box in boxes)
    if observed_ids != expected_ids:
        raise ValueError("Candidate contains unused class IDs")
    file_count = sum(p.is_file() for tree in ("images", "labels") for p in (folder / tree).rglob("*"))
    if file_count != 2 * len(records):
        raise ValueError("Files exist outside the candidate manifest")
    return records


def candidate_preview(row, names, path):
    with Image.open(row["path"]) as opened:
        image = opened.convert("RGB")
    image.thumbnail((480, 480))
    width, height = image.size
    draw = ImageDraw.Draw(image)
    for name, x, y, w, h in row["mapped"]:
        left, top = (x - w / 2) * width, (y - h / 2) * height
        color = ("lime", "yellow", "cyan", "magenta")[names[name] % 4]
        draw.rectangle((left, top, (x + w / 2) * width, (y + h / 2) * height), outline=color, width=2)
        draw.text((max(0, left), max(0, top)), name, fill=color, stroke_width=1, stroke_fill="black")
    image.save(path)


def write_candidate(folder, rows, seed, variant, preview_dir, excluded):
    assignments = assign_splits(rows, seed)
    included = []
    for row in rows:
        split = assignments[row["group"]]
        if split != "train" and not evaluation_eligible(row):
            excluded.append(dict(variant=variant, dataset=row["dataset"], image=row["image"],
                                 reason="evaluation_ineligible_group_member"))
        else:
            included.append(dict(row, final_split=split))
    classes = sorted({box[0] for row in included for box in row["mapped"]})
    ids = {name: i for i, name in enumerate(classes)}
    for split in SPLIT_RATIOS:
        for tree in ("images", "labels"):
            (folder / tree / split).mkdir(parents=True)
    manifest = []
    previewed = set()
    for i, row in enumerate(included):
        split = row["final_split"]
        name = f"{row['dataset']}_{i + 1:06d}{row['path'].suffix.lower()}"
        shutil.copyfile(row["path"], folder / "images" / split / name)
        label = folder / "labels" / split / Path(name).with_suffix(".txt")
        label.write_text("".join(f"{ids[c]} {x!r} {y!r} {w!r} {h!r}\n"
                                 for c, x, y, w, h in row["mapped"]), encoding="utf-8")
        manifest.append(dict(file=name, dataset=row["dataset"], source_split=row["split"],
                             source_image=row["image"], group=row["group"], split=split,
                             augmented=row["augmented"], sha256=row["sha256"],
                             label_sha256=digest(label), boxes=len(row["mapped"]),
                             inclusion_basis=row.get("inclusion_basis", "individually_reviewed"),
                             evaluation_lineage=("verified_original" if row.get("verified_original") else
                                                 "known_augmented" if row["augmented"] else "unverified")))
        strata = {(split, c) for c, *_ in row["mapped"]}
        if strata - previewed:
            candidate_preview(row, ids, preview_dir / f"{variant}_{split}_{name}.png")
            previewed.update(strata)
    manifest_path = folder / "dataset_manifest.csv"
    write_csv(manifest_path, MANIFEST, manifest)
    (folder / "data.yaml").write_text(yaml.safe_dump(
        dict(train="images/train", val="images/val", test="images/test", nc=len(classes),
             names=classes), sort_keys=False), encoding="utf-8")
    return included, validate_yolo(folder)


def split_report(rows, variant):
    for split in SPLIT_RATIOS:
        subset = [row for row in rows if row["final_split"] == split]
        total = len(rows)
        yield dict(variant=variant, split=split, class_name="", images=len(subset),
                   boxes=sum(len(row["mapped"]) for row in subset), groups=len(group_classes(subset)),
                   image_fraction=len(subset) / total if total else "", target_fraction=SPLIT_RATIOS[split])
        names = sorted({box[0] for row in rows for box in row["mapped"]})
        for name in names:
            hits = [(row, sum(box[0] == name for box in row["mapped"])) for row in subset]
            yield dict(variant=variant, split=split, class_name=name, images=sum(n > 0 for _, n in hits),
                       boxes=sum(n for _, n in hits), groups=len({row["group"] for row, n in hits if n}),
                       image_fraction="", target_fraction="")


def chart(report_dir, before, splits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = Counter()
    for row in before:
        raw[row["class_name"]] += row["boxes"]
    top = raw.most_common(24)[::-1]
    if top:
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh([name for name, _ in top], [count for _, count in top])
        ax.set(xlabel="Bounding boxes", title="Most frequent original labels")
        fig.tight_layout()
        fig.savefig(report_dir / "original_classes.png")
        plt.close(fig)
    variants = sorted({r["variant"] for r in splits})
    if variants:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        for variant in variants:
            counts = Counter()
            for row in splits:
                if row["variant"] == variant and row["class_name"]:
                    counts[row["class_name"]] += row["boxes"]
            names = sorted(counts)
            axes[0].plot([counts[name] for name in names], names, "o", label=variant)
            summary = {r["split"]: r["images"] for r in splits if r["variant"] == variant and not r["class_name"]}
            axes[1].plot(list(SPLIT_RATIOS), [summary[s] for s in SPLIT_RATIOS], "o-", label=variant)
        axes[0].set(xlabel="Bounding boxes", title="Candidate class coverage")
        axes[1].set(ylabel="Images", title="Achieved split sizes")
        for ax in axes:
            ax.legend()
        fig.tight_layout()
        fig.savefig(report_dir / "candidate_comparison.png")
        plt.close(fig)


def describe_duplicates(groups, variants):
    assignments = {(variant, row["group"]): row["final_split"]
                   for variant, records in variants.items() for row in records}
    duplicates, leakage = [], []
    for group, members in groups.items():
        if len(members) < 2:
            continue
        sources = {row["dataset"] for row in members}
        original_splits = {row["split"] for row in members}
        reasons = members[0]["group_reasons"]
        needs_review = "near" in reasons.split("+") or "phase1_candidate" in reasons.split("+")
        for row in members:
            duplicates.append(dict(group=group, dataset=row["dataset"], image=row["image"],
                                   source_split=row["split"], reasons=reasons, augmented=row["augmented"],
                                   sha256=row["sha256"], cross_source=len(sources) > 1,
                                   cross_split=len(original_splits) > 1, needs_review=needs_review))
        leakage.append(dict(group=group, original_splits="+".join(sorted(original_splits)),
                            sources="+".join(sorted(sources)), review=needs_review,
                            **{variant: assignments.get((variant, group), "") for variant in CANDIDATES}))
    return duplicates, leakage


def recommend(directory, rows, emitted, comparison, splits, prior_matched, stage_config, leakage, categories):
    trusted = stage_config.get("review_mode") == "trusted_public_dataset"
    viable = [variant for variant in ("mvp", "moderate", "full")
              if {r["split"] for r in splits if r["variant"] == variant and not r["class_name"]
                  and r["images"]} == set(SPLIT_RATIOS)
              and all(r["groups"] for r in splits if r["variant"] == variant and r["class_name"])]
    choice = viable[0] if viable else None
    selected = sorted({box[0] for row in emitted.get(choice, []) for box in row["mapped"]})
    notes = ["# Phase 2B recommendation", ""]
    if stage_config.get("custom_mvp_only"):
        missing = set(stage_config["mvp_classes"]) - {
            box[0] for row in emitted.get("mvp", []) for box in row["mapped"]
        }
        if missing:
            notes += ["**Custom MVP coverage is incomplete.** Missing classes: "
                      + ", ".join(sorted(missing)) + ".", ""]
            choice = None
    if choice:
        notes += [f"Review **{choice}** first. Its emitted classes are {', '.join(selected)}.",
                  "These classes have measured groups in all three splits. Confirm their visual "
                  "diversity, packaging and local relevance before approval."]
        notes += [f"- {name}: " + ", ".join(f'{r["split"]} {r["groups"]} groups'
                     for r in splits if r["variant"] == choice and r["class_name"] == name)
                  for name in selected]
    else:
        notes += ["**Hold final training approval.** No reviewed candidate currently meets the requested image and class "
                  "coverage. Inspect pending mapping, scene coverage and split reports."]
    notes += ["", "## Architecture", ""]
    if choice:
        notes += ["Start the architecture review with one YOLO26n if the mixed-scene labels and "
                  "independent evaluation groups pass manual review. One session simplifies browser "
                  "inference, model export and maintenance."]
    elif any(row["images"] for row in categories):
        notes += ["Investigate category-specific models first where category coverage is better than "
                  "mixed-target coverage. Each category still needs independently reviewed splits."]
    else:
        notes += ["Defer architecture selection until mapping and coverage reviews yield enough "
                  "independent scenes for comparison."]
    notes += ["Category models require separate training runs, exports and browser sessions or routing. "
              "Use manual registration for unsupported categories.", "",
              "| Category-only review | Eligible images | Groups |",
              "|---|---:|---:|"]
    notes += [f'| {row["category"]} | {row["images"]} | {row["groups"]} |' for row in categories]
    notes += [
              "", "## Review required", "",
              "Verify oil is cooking oil and milk semantics match across sources. Inspect packaged "
              "and loose products, bundles and visually similar toiletry containers. Confirm whether "
              "targets in mixed scenes are labeled. Review perceptual candidates and video lineages "
              "and collect additional independent scenes for classes with thin evaluation coverage.",
              "Reserve an independently collected kos evaluation set outside all three splits.", ""]
    (directory / "final_class_recommendation.md").write_text("\n".join(notes), encoding="utf-8")
    lines = ["# KostMate Phase 2B preparation", "",
             f"Scanned {len(rows)} Phase 2A retained images. Reused {prior_matched} matching Phase 1 report rows.",
             f"Current grouping produced {len(leakage)} multi-image groups, "
             f'{sum("+" in row["original_splits"] for row in leakage)} spanning original splits and '
             f'{sum("+" in row["sources"] for row in leakage)} spanning sources.',
             "The supplied Phase 1 baseline was 2,924 candidate groups, with 75 spanning splits.",
             "The supplied Phase 2A baseline is 15,862 retained images and 66,193 boxes. "
             "The five withheld skincare images remain in the Phase 2A review set and were not scanned here.",
             "", "| Variant | Candidate images | Independent groups | Classes | Emitted images |",
             "|---|---:|---:|---:|---:|"]
    lines += [f'| {r["variant"]} | {r["images"]} | {r["groups"]} | {r["classes"]} | {r["emitted_images"]} |'
              for r in comparison]
    lines += ["", "The full option uses all approved evidence. Moderate selection removes whole "
              f'redundant groups only when every represented class stays at or above {stage_config["moderate_group_cap"]} groups. '
              f'The MVP defaults to {stage_config["min_mvp_groups"]} groups and '
              f'{stage_config["min_mvp_eval_groups"]} non-augmented groups per class before splitting, '
              "then applies the same balancing rule and repeats the mapping and scene coverage checks for that target set.",
              "", "Near-duplicate candidates are conservatively grouped and flagged for visual review. "
              "Exact duplicates with identical mapped labels can be reduced to one copy. Conflicting labels "
              "are quarantined. Split fractions are measured after omitting identifiable augmented "
              "derivatives from evaluation. The boarding-house evaluation set stays separate.",
              "", ("Trusted mode applies the established label policy. Structural validation does not "
                   "establish semantic label accuracy or annotation completeness." if trusted else
                   "Mappings require explicit review in manual mode."),
              "Promotion records the exact candidate content digest.", ""]
    if stage_config.get("sampling_review"):
        training_basis = Counter(row.get("inclusion_basis") for row in emitted.get("mvp", [])
                                 if row["final_split"] == "train")
        lines += ["## Sampling and evaluation review", "",
                  f"{training_basis['sampling_based_acceptance']} training images entered via explicitly "
                  "accepted strata. These images were not individually verified.",
                  "The experimental evaluation split must be reviewed and sealed before promotion.",
                  "", "Grouping review and lineage limitations:",
                  stage_config.get("grouping_review_evidence", ""), ""]
    (directory / "phase2b_report.md").write_text("\n".join(lines), encoding="utf-8")


def prepare(raw, output, ids, config, prior=None, *, cache=None):
    raw, output = raw.resolve(), output.resolve()
    final_root = (ROOT / "datasets/final").resolve()
    if (output.is_relative_to(raw) or raw.is_relative_to(output) or output.exists()
            or output.is_relative_to(final_root) or final_root.is_relative_to(output)):
        raise ValueError("Use a new output directory disjoint from both source and final datasets")
    targets = {name for group in config["candidates"].values() for name in group}
    if not targets:
        raise ValueError("Configure at least one target class")
    for section in ("mappings", "source_coverage", "image_review", "session_patterns", "augmentation_patterns", "video_assignments"):
        if unknown := set(config.get(section, {})) - set(ids):
            raise ValueError(f"{section} uses unknown source IDs: {sorted(unknown)}")
    rows, catalogs, groups, prior_matched = (cache or PreparationCache()).load(raw, ids, config, prior)
    known_images = {(row["dataset"], row["image"]) for row in rows}
    for dataset, overrides in config.get("image_review", {}).items():
        if unknown := {path for path in overrides if (dataset, path) not in known_images}:
            raise ValueError(f"{dataset}: image review references unknown files: {sorted(unknown)}")
    for dataset, assignments in config.get("video_assignments", {}).items():
        if any((dataset, path) not in known_images or not isinstance(video, str) or not video.strip()
               for path, video in assignments.items()):
            raise ValueError(f"{dataset}: video assignments must reference known images and non-empty IDs")
    mappings, mapping_rows = mapping_catalog(catalogs, config, targets)
    approved = {target for status, target in mappings.values() if status == "include"}
    seed = config["seed"]
    full, full_excluded = select(rows, mappings, approved, config)
    full = deduplicate_exact(full, full_excluded)
    moderate = moderately_balance(full, config["moderate_group_cap"], seed)
    full_counts = Counter(name for group in group_classes(full).values() for name in group)
    # For sparse sources, use the classes covered by each source to assess what may be
    # viable if a smaller class set is reviewed. These counts do not authorize a dataset.
    potential, potential_eval = defaultdict(set), defaultdict(set)
    for row in rows:
        key = row["dataset"]
        review = config.get("image_review", {}).get(key, {}).get(row["image"],
                 config.get("source_coverage", {}).get(key, {}))
        if review.get("exclude") or not str(review.get("evidence") or "").strip():
            continue
        for label, *_ in row["boxes"]:
            status, name = mappings[key, label]
            if status == "include" and name in review.get("classes", []):
                potential[name].add(row["group"])
                if not row["augmented"]:
                    potential_eval[name].add(row["group"])
    requested = set(config.get("mvp_classes", []))
    if requested - targets:
        raise ValueError("Unknown MVP classes in configuration")
    mvp_names = requested & approved if requested else {
        name for name in approved if len(potential[name]) >= config["min_mvp_groups"]
        and len(potential_eval[name]) >= config["min_mvp_eval_groups"]
    }
    mvp, mvp_excluded = select(rows, mappings, mvp_names, config)
    mvp = moderately_balance(deduplicate_exact(mvp, mvp_excluded), config["moderate_group_cap"], seed)
    methods = {"mvp": mvp} if config.get("custom_mvp_only") else dict(full=full, moderate=moderate, mvp=mvp)
    input_exclusions = dict(full=full_excluded, moderate=full_excluded, mvp=mvp_excluded)
    before = distribution(rows, "boxes", "original")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".phase2b-", dir=output.parent) as temp:
        directory = Path(temp) / "run"
        previews = directory / "previews"
        previews.mkdir(parents=True)
        preview_index = []
        # Source-label specimens support semantic review even if all mappings are pending.
        seen = set()
        for row in rows:
            labels = {(row["dataset"], name) for name, *_ in row["boxes"]}
            if labels - seen:
                name_map = {name: i for i, name in enumerate(sorted(catalogs[row["dataset"]].values()))}
                filename = f"input_{len(seen):05}.png"
                candidate_preview(dict(row, mapped=row["boxes"]), name_map, previews / filename)
                preview_index.append(dict(file=filename, dataset=row["dataset"], image=row["image"],
                                          labels="|".join(sorted(name for _, name in labels))))
                seen.update(labels)
        after = distribution(full, "mapped", "after_exact_dedup")
        comparison, emitted, split_rows, excluded, manifests, cooccurrences = [], {}, [], [], [], []
        for variant, pool in methods.items():
            chosen = {(row["dataset"], row["image"]) for row in pool}
            for row in rows:
                key = row["dataset"], row["image"]
                if key not in chosen:
                    excluded.append(dict(variant=variant, dataset=key[0], image=key[1],
                                         reason=input_exclusions[variant].get(key, "group_balancing")))
            candidate_dir = directory / "candidates" / variant
            final_rows, manifest_rows = (write_candidate(candidate_dir, pool, seed, variant, previews, excluded)
                                         if pool else ([], []))
            emitted[variant] = final_rows
            if final_rows:
                (candidate_dir / "review_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
                manifests.extend(dict(variant=variant, **row) for row in manifest_rows)
            after.extend(distribution(final_rows, "mapped", variant))
            split_rows.extend(split_report(final_rows, variant))
            counts = Counter(pair for row in pool for pair in itertools.combinations(
                sorted({box[0] for box in row["mapped"]}), 2))
            cooccurrences.extend(dict(variant=variant, class_a=a, class_b=b, images=n)
                                 for (a, b), n in sorted(counts.items()))
            independent = group_classes(pool)
            comparison.append(dict(variant=variant, images=len(pool), groups=len(independent),
                                   boxes=sum(len(row["mapped"]) for row in pool),
                                   classes=len(set().union(*independent.values())),
                                   emitted_images=len(final_rows)))
        duplicates, leakage = describe_duplicates(groups, emitted)
        categories = []
        for name, terms in config["candidates"].items():
            compatible, category_exclusions = select(rows, mappings, approved.intersection(terms), config)
            compatible = deduplicate_exact(compatible, category_exclusions)
            categories.append(dict(category=name, images=len(compatible), groups=len(group_classes(compatible)),
                                   coverage_pending=sum(reason == "target_coverage_pending"
                                                        for reason in category_exclusions.values())))
        reports = {
            "class_mapping": ("dataset original_class suggested_target decision target evidence class_review reason", mapping_rows),
            "class_distribution_before": ("stage dataset class_name boxes images groups", before),
            "class_distribution_after": ("stage dataset class_name boxes images groups", after),
            "duplicate_groups": ("group dataset image source_split reasons augmented sha256 cross_source cross_split needs_review", duplicates),
            "leakage_report": ("group original_splits sources review full moderate mvp", leakage),
            "balancing_comparison": ("variant images groups boxes classes emitted_images", comparison),
            "excluded_images": ("variant dataset image reason", excluded),
            "split_distribution": ("variant split class_name images boxes groups image_fraction target_fraction", split_rows),
            "dataset_manifest": ("variant " + " ".join(MANIFEST), manifests),
            "category_feasibility": ("category images groups coverage_pending", categories),
            "input_preview_index": ("file dataset image labels", preview_index),
            "cooccurrence": ("variant class_a class_b images", cooccurrences),
            "minority_availability": ("class_name reported_phase2a_candidate_boxes reviewed_groups_possible "
                                      "reviewed_non_augmented_groups_possible full_groups_after_dedup",
                [dict(class_name=name, reported_phase2a_candidate_boxes=count,
                      reviewed_groups_possible=len(potential[name]),
                      reviewed_non_augmented_groups_possible=len(potential_eval[name]),
                      full_groups_after_dedup=full_counts[name])
                 for classes in config["candidates"].values() for name, count in classes.items()]),
        }
        for name, (fields, records) in reports.items():
            write_csv(directory / f"{name}.csv", fields.split(), records)
        chart(directory, before, split_rows)
        recommend(directory, rows, emitted, comparison, split_rows, prior_matched, config, leakage, categories)
        directory.rename(output)
    return comparison


def approval_digest(candidate):
    validate_yolo(candidate)
    files = ("dataset_manifest.csv", "data.yaml", "review_config.yaml")
    review = read_yaml(candidate / "review_config.yaml")
    if review.get("review_mode") == "trusted_public_dataset":
        files += ("source_attribution.csv", "annotation_quality_limitations.md")
        docs = candidate / "source_docs"
        files += tuple(path.relative_to(candidate).as_posix() for path in sorted(docs.rglob("*"))
                       if path.is_file())
    elif review.get("sampling_review") or review.get("custom_mvp_only"):
        from scripts.sampling_review import verify_evaluation_seal
        verify_evaluation_seal(candidate)
        files += ("evaluation_reviews.csv",)
    payload = "|".join(f"{name}:{digest(candidate / name)}" for name in files)
    return hashlib.sha256(payload.encode()).hexdigest()


def promote(candidate, final, approved_digest):
    candidate, final = candidate.resolve(), final.resolve()
    if final.exists() or final.is_relative_to(candidate) or candidate.is_relative_to(final):
        raise ValueError("Choose a new final directory disjoint from its candidate")
    if not approved_digest or approval_digest(candidate) != approved_digest:
        raise ValueError("Approval must match the reviewed candidate SHA-256")
    records = validate_yolo(candidate)
    if {row["split"] for row in records} != set(SPLIT_RATIOS):
        raise ValueError("Final approval requires non-empty train, validation and test splits")
    classes = read_yaml(candidate / "data.yaml")["names"]
    review_config = read_yaml(candidate / "review_config.yaml")
    if review_config.get("custom_mvp_only") and set(classes) != set(review_config["mvp_classes"]):
        raise ValueError("Promotion requires all requested custom MVP classes")
    training_ids = set()
    for label in (candidate / "labels/train").glob("*.txt"):
        boxes, _ = validate(label, dict(enumerate(classes)))
        training_ids.update(box[0] for box in boxes)
    if training_ids != set(range(len(classes))):
        raise ValueError("Final approval requires training examples for every emitted class")
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".promote-", dir=final.parent) as temp:
        local = Path(temp) / "final"
        shutil.copytree(candidate, local)
        if approval_digest(local) != approved_digest:
            raise ValueError("Candidate changed during promotion")
        (local / "approval.json").write_text(json.dumps(
            {"approved_digest": approved_digest, "candidate": candidate.name}, indent=2) + "\n")
        local.rename(final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Phase 2A cleaned source root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--phase1-duplicates", type=Path)
    args = parser.parse_args()
    for row in prepare(args.raw, args.output, source_ids(args.sources),
                       read_yaml(args.config), args.phase1_duplicates):
        print(row)


if __name__ == "__main__":
    main()
