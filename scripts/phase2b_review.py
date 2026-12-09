"""Phase 2B proposals, visual review, and statistics-only provisional comparisons."""
import csv
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from scripts.common import ROOT, write_csv
from scripts.preparation_groups import group_classes, moderately_balance
from scripts.prepare_dataset import deduplicate_exact

PROPOSALS = ROOT / "configs/phase2b_proposals.yaml"
MAPPING_COLUMNS = ("dataset", "original_class", "proposed_action", "proposed_target",
                   "semantic_check", "decision", "approved_target", "evidence")
COVERAGE_COLUMNS = ("dataset", "image", "decision", "classes", "evidence")
STAT_COLUMNS = ("variant", "category", "class_name", "images", "boxes", "groups", "non_augmented_groups")
SEMANTIC_CHECKS = {
    "cooking_oil": "Confirm edible cooking oil versus cosmetic oil or generic containers.",
    "milk": "Check milk versus milk-like drinks and compare source definitions.",
    "egg": "Check individual eggs versus cartons or bundles.",
    "rice": "Check loose rice versus packaged rice and related products.",
    "bread": "Check loose items versus packaged products and bundles.",
}


def target_categories(config):
    return {name: category for category, terms in config["candidates"].items() for name in terms}


def propose_mappings(catalogs, config, policy, directory):
    """Catalog exact source label spellings from the inspected manifests."""
    targets = target_categories(config)
    suggestions = {**config.get("suggestions", {}), **policy.get("aliases", {})}
    ambiguous = set(policy.get("ambiguous_targets", []))
    result = []
    for dataset, classes in catalogs.items():
        for label in classes.values():
            normalized = "_".join(re.findall(r"\w+", label.casefold().replace("_", " ")))
            target = suggestions.get(normalized, normalized)
            matched = target in targets
            if not matched:
                check = "Check for an unlisted synonym before excluding as unrelated."
            elif target in ambiguous:
                check = SEMANTIC_CHECKS.get(target, "Check packaging and similar-looking products.")
            else:
                check = "Confirm equivalent source and target meanings."
            result.append(dict(dataset=dataset, original_class=label,
                               proposed_action="include" if matched else "exclude",
                               proposed_target=target if matched else "", semantic_check=check,
                               decision="", approved_target="", evidence=""))
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "proposed_mappings.csv", MAPPING_COLUMNS, result)
    document = {"state": "proposed_only", "sources": {}}
    for row in result:
        document["sources"].setdefault(row["dataset"], {})[row["original_class"]] = {
            "proposed_action": row["proposed_action"], "proposed_target": row["proposed_target"] or None,
            "semantic_check": row["semantic_check"], "review": "pending"}
    (directory / "proposed_mappings.yaml").write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return result


def read_table(path):
    if not path:
        return []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def apply_reviews(config, proposals, rows, mapping_edits=(), coverage_edits=()):
    """Convert explicit spreadsheet decisions to the existing reviewed schema."""
    reviewed = deepcopy(config)
    proposed = {(row["dataset"], row["original_class"]): row for row in proposals}
    images = {(row["dataset"], row["image"]) for row in rows}
    sources = {source for source, _ in proposed}
    targets = target_categories(config)

    def decisions(records, key_fields, known=None):
        seen = set()
        for row in records:
            action = row.get("decision", "").strip().casefold()
            if not action:
                continue
            key = tuple(row.get(field, "") for field in key_fields)
            if key in seen or (known is not None and key not in known):
                raise ValueError(f"Duplicate or unknown review entry: {key}")
            seen.add(key)
            evidence = row.get("evidence", "").strip()
            if action != "defer" and not evidence:
                raise ValueError(f"Review decision requires evidence: {key}")
            yield key, row, action, evidence

    for (dataset, label), row, action, evidence in decisions(
            mapping_edits, ("dataset", "original_class"), proposed):
        rules = reviewed.setdefault("mappings", {}).setdefault(dataset, {})
        if action == "defer":
            rules.pop(label, None)
        elif action == "reject":
            rules[label] = dict(decision="exclude", evidence=evidence)
        elif action == "approve":
            target = row.get("approved_target", "").strip()
            if not target:
                target = proposed[dataset, label]["proposed_target"]
            if target:
                if target not in targets:
                    raise ValueError(f"Unexpected target class: {target}")
                rules[label] = dict(decision="include", target=target, evidence=evidence)
            else:
                rules[label] = dict(decision="exclude", evidence=evidence)
        else:
            raise ValueError(f"Unsupported mapping decision: {action}")
    for (dataset, image), row, action, evidence in decisions(
            coverage_edits, ("dataset", "image"), images | {(source, "") for source in sources}):
        if image:
            rules = reviewed.setdefault("image_review", {}).setdefault(dataset, {})
            key = image
        else:
            rules = reviewed.setdefault("source_coverage", {})
            key = dataset
        if action == "defer":
            # An explicitly deferred image must not inherit an approved source rule.
            rules[key] = dict(classes=[]) if image else {}
        elif action in ("exclude", "reject"):
            rules[key] = dict(exclude=True, evidence=evidence)
        elif action == "approve":
            classes = [name for name in re.split(r"[|,\s]+", row.get("classes", "").strip()) if name]
            if not classes or set(classes) - targets.keys():
                raise ValueError(f"List reviewed target classes for {dataset}/{image}")
            rules[key] = dict(classes=sorted(set(classes)), evidence=evidence)
        else:
            raise ValueError(f"Unsupported completeness decision: {action}")
    return reviewed


def provisional_stats(rows, proposals, config, policy, directory):
    """Estimate candidates from proposals without emitting training images, labels or YAML."""
    directory.mkdir(parents=True, exist_ok=True)
    targets = target_categories(config)
    mapping = {(row["dataset"], row["original_class"]): row["proposed_target"] for row in proposals}

    def project(scope):
        selected = []
        for row in rows:
            boxes = sorted((target, *coords) for label, *coords in row["boxes"]
                           if (target := mapping[row["dataset"], label]) in scope)
            if boxes and len(boxes) == len(set(boxes)):
                selected.append(dict(row, mapped=boxes))
        return deduplicate_exact(selected, {})

    full = project(targets)
    independent = group_classes(full)
    non_augmented = group_classes(row for row in full if not row["augmented"])
    group_counts = {name: sum(name in names for names in independent.values()) for name in targets}
    eval_counts = {name: sum(name in names for names in non_augmented.values()) for name in targets}
    shortlist = []
    for category, terms in config["candidates"].items():
        eligible = [name for name in terms if group_counts[name] >= config["min_mvp_groups"]
                    and eval_counts[name] >= config["min_mvp_eval_groups"]]
        eligible.sort(key=lambda name: (-eval_counts[name], -group_counts[name], name))
        shortlist.extend(eligible[:policy.get("mvp_max_per_category", {}).get(category, 3)])
    cap, seed = config["moderate_group_cap"], config["seed"]
    pools = {"full": full, "moderate": moderately_balance(full, cap, seed),
             "mvp": moderately_balance(project(shortlist), cap, seed)}
    classes, comparison, categories = [], [], []
    for variant, pool in pools.items():
        stats = defaultdict(lambda: [0, 0, set(), set()])
        for row in pool:
            terms = set()
            for name, *_ in row["mapped"]:
                stats[name][1] += 1
                terms.add(name)
            for name in terms:
                values = stats[name]
                values[0] += 1
                values[2].add(row["group"])
                if not row["augmented"]:
                    values[3].add(row["group"])
        counts = [values[1] for values in stats.values()]
        comparison.append(dict(variant=variant, images=len(pool), boxes=sum(counts),
                               groups=len(group_classes(pool)),
                               non_augmented_groups=len({row["group"] for row in pool if not row["augmented"]}),
                               classes=len(stats), categories=len({targets[name] for name in stats}),
                               box_imbalance=round(max(counts) / min(counts), 2) if counts else ""))
        for name, category in targets.items():
            n, boxes, groups, independent_groups = stats[name]
            classes.append(dict(variant=variant, category=category, class_name=name, images=n, boxes=boxes,
                                groups=len(groups), non_augmented_groups=len(independent_groups)))
        for category in config["candidates"]:
            category_rows = [row for row in pool if any(targets[name] == category for name, *_ in row["mapped"])]
            categories.append(dict(variant=variant, category=category, images=len(category_rows),
                                   boxes=sum(targets[name] == category for row in category_rows
                                             for name, *_ in row["mapped"]),
                                   groups=len({row["group"] for row in category_rows}),
                                   non_augmented_groups=len({row["group"] for row in category_rows
                                                             if not row["augmented"]})))
    write_csv(directory / "provisional_category_coverage.csv", tuple(categories[0]), categories)
    write_csv(directory / "provisional_comparison.csv", tuple(comparison[0]), comparison)
    write_csv(directory / "provisional_class_statistics.csv", STAT_COLUMNS, classes)
    lines = ["# Phase 2B provisional analysis", "",
             "Statistics-only estimates from proposed mappings. Mapping and completeness reviews are pending.",
             f"Shortlist for visual review: {', '.join(shortlist) or 'none meet the configured group thresholds'}.",
             "Each category's shortlist prioritizes independently grouped non-augmented samples.",
             "Classes below the thresholds need more distinct evaluation examples or a narrower scope.",
             "", "Compare one multiclass model if mixed scenes have reviewed target coverage. "
             "Separate category models can help when cross-category completeness is sparse; each "
             "category still needs its own independent split and a deployment assessment.", ""]
    (directory / "provisional_scope.md").write_text("\n".join(lines), encoding="utf-8")
    return comparison, classes, shortlist


def contact_sheet(rows, destination, title, *, columns=3, tile_width=300, tile_height=214):
    cols, width, height = columns, tile_width, tile_height
    image_height = height - 48
    sheet = Image.new("RGB", (cols * width, 26 + height * ((len(rows) + cols - 1) // cols)), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    draw.text((7, 5), title, fill="black")
    for i, row in enumerate(rows):
        left, top = (i % cols) * width + 5, (i // cols) * height + 28
        with Image.open(row["path"]) as opened:
            image = ImageOps.contain(opened.convert("RGB"), (width - 10, image_height))
        sheet.paste(image, (left, top))
        w, h = image.size
        for j, (name, x, y, bw, bh) in enumerate(row["boxes"]):
            x1, x2 = [left + max(0, min(w - 1, value * w)) for value in (x - bw / 2, x + bw / 2)]
            y1, y2 = [top + max(0, min(h - 1, value * h)) for value in (y - bh / 2, y + bh / 2)]
            color = ("lime", "yellow", "cyan", "magenta")[j % 4]
            draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
            draw.text((x1, y1), name[:34], fill=color, stroke_width=1, stroke_fill="black")
        original = ", ".join(sorted({box[0] for box in row["boxes"]}))
        draw.text((left, top + image_height + 3), f"{row['dataset']} · {row['group']}"[:45], fill="black")
        draw.text((left, top + image_height + 17), original[:47], fill="black")
        draw.text((left, top + image_height + 31), row["path"].name[:47], fill="black")
    sheet.save(destination, format="PNG")


def independent_examples(records, limit=9):
    ranked = sorted(records, key=lambda row: (row["augmented"], row["image"]))
    picked, seen = [], set()
    for augmented in (False, True):
        subset = [row for row in ranked if row["augmented"] == augmented]
        # Alternate dense and sparse scenes and small and large bounding boxes.
        orders = [sorted(subset, key=key) for key in (
            lambda row: -len({box[0] for box in row["boxes"]}),
            lambda row: len(row["boxes"]),
            lambda row: min(box[3] * box[4] for box in row["boxes"]),
            lambda row: -max(box[3] * box[4] for box in row["boxes"]),
        )]
        for candidates in zip(*orders):
            for row in candidates:
                if row["group"] in seen:
                    continue
                seen.add(row["group"])
                picked.append(row)
                if len(picked) == limit:
                    return picked
    return picked


def make_review_materials(rows, groups, proposals, directory):
    previews = directory / "contact_sheets"
    previews.mkdir(parents=True, exist_ok=True)
    mapping = {(row["dataset"], row["original_class"]): row for row in proposals}
    buckets = defaultdict(list)
    for row in rows:
        for label in {box[0] for box in row["boxes"]}:
            proposal = mapping[row["dataset"], label]
            key = proposal["proposed_target"] or f"unmapped:{label}"
            if not buckets[row["dataset"], key] or buckets[row["dataset"], key][-1] is not row:
                buckets[row["dataset"], key].append(row)
    index = []
    coverage = {}
    for n, ((dataset, target), records) in enumerate(sorted(buckets.items()), 1):
        sample = independent_examples(records)
        filename = f"mapping_{n:03d}.png"
        contact_sheet(sample, previews / filename, f"{dataset} · {target}")
        for i, row in enumerate(sample, 1):
            index.append(dict(kind="mapping", topic=target, sheet=filename, tile=i,
                              dataset=dataset, image=row["image"], group=row["group"],
                              original_classes="|".join(sorted({box[0] for box in row["boxes"]})),
                              augmented=row["augmented"], packaging_observed="", review_notes=""))
            key = dataset, row["image"]
            coverage[key] = dict(dataset=dataset, image=row["image"], decision="", classes="", evidence="")
    for topic, targets in (
        ("skincare_lookalikes", {"sunscreen", "moisturizer", "serum", "lipstick"}),
        ("daily_lookalikes", {"shampoo", "soap", "toothpaste", "toothbrush"}),
    ):
        chosen, seen = [], set()
        for dataset, target in sorted(buckets):
            if target in targets:
                samples = independent_examples(buckets[dataset, target])
                row = next((record for record in samples if record["group"] not in seen), None)
                if row:
                    seen.add(row["group"])
                    chosen.append(row)
        if chosen:
            filename = f"{topic}.png"
            contact_sheet(chosen[:9], previews / filename, topic.replace("_", " "))
            for i, row in enumerate(chosen[:9], 1):
                index.append(dict(kind="lookalike", topic=topic, sheet=filename, tile=i,
                                  dataset=row["dataset"], image=row["image"], group=row["group"],
                                  original_classes="|".join(sorted({box[0] for box in row["boxes"]})),
                                  augmented=row["augmented"], packaging_observed="", review_notes=""))
    for dataset, _ in buckets:
        coverage[dataset, ""] = dict(dataset=dataset, image="", decision="", classes="", evidence="")
    duplicates = [(key, value) for key, value in groups.items() if len(value) > 1]
    prioritized = {}
    selectors = (
        lambda batch: len({row["dataset"] for row in batch}) > 1,
        lambda batch: len({row["split"] for row in batch}) > 1,
        lambda batch: any("capture_session" in row["group_reasons"] for row in batch),
        lambda batch: any(row["augmented"] for row in batch),
        lambda batch: True,
    )
    for selector in selectors:
        samples = [(key, batch) for key, batch in duplicates if key not in prioritized and selector(batch)]
        for key, batch in sorted(samples, key=lambda item: (-len(item[1]), item[0]))[:3]:
            prioritized[key] = batch
    for key, members in prioritized.items():
        sample = sorted(members, key=lambda row: (row["augmented"], row["dataset"], row["image"]))
        # Keep examples from different sources or original splits before filling remaining slots.
        distinct = {}
        for row in sample:
            distinct.setdefault((row["dataset"], row["split"], row["augmented"]), row)
        first = list(distinct.values())
        chosen = (first + [row for row in sample if row not in first])[:9]
        name = f"duplicate_{key}.png"
        contact_sheet(chosen, previews / name, f"{key} · {len(members)} images · {members[0]['group_reasons']}")
        for i, row in enumerate(chosen, 1):
            index.append(dict(kind="duplicate", topic=key, sheet=name, tile=i, dataset=row["dataset"],
                              image=row["image"], group=key, augmented=row["augmented"],
                              original_classes="|".join(sorted({box[0] for box in row["boxes"]})),
                              packaging_observed="", review_notes=""))
    fields = ("kind", "topic", "sheet", "tile", "dataset", "image", "group", "original_classes",
              "augmented", "packaging_observed", "review_notes")
    write_csv(directory / "contact_sheet_index.csv", fields, index)
    write_csv(directory / "completeness_review.csv", COVERAGE_COLUMNS,
              [coverage[key] for key in sorted(coverage)])
    summary = []
    for dataset in ("all", *sorted({row["dataset"] for row in rows})):
        subset = [row for row in rows if dataset == "all" or row["dataset"] == dataset]
        related = {row["group"] for row in subset if len(groups[row["group"]]) > 1}
        summary.append(dict(dataset=dataset, images=len(subset), multi_image_groups=len(related),
                            cross_split_groups=sum(len({r["split"] for r in groups[key]}) > 1 for key in related),
                            cross_source_groups=sum(len({r["dataset"] for r in groups[key]}) > 1 for key in related),
                            explicit_session_images=sum(bool(row["session_keys"]) for row in subset),
                            augmented_images=sum(row["augmented"] for row in subset),
                            unmarked_stem_collisions=sum(row["unmarked_name_collision"] for row in subset)))
    write_csv(directory / "grouping_summary.csv", tuple(summary[0]), summary)
    write_csv(directory / "lineage_review.csv",
              ("dataset", "image", "group", "group_size", "reasons", "lineage_key", "marked_name",
               "session_keys", "possible_numbered_sequence", "unmarked_name_collision", "augmented"),
              [dict(dataset=row["dataset"], image=row["image"], group=row["group"],
                    group_size=len(groups[row["group"]]), reasons=row["group_reasons"],
                    lineage_key=row["lineage_key"], marked_name=row["lineage_marked"],
                    session_keys="|".join(row["session_keys"]),
                    possible_numbered_sequence=re.sub(r"(?:[_-]|frame)\d+$", "", row["lineage_key"], flags=re.I)
                    if re.search(r"(?:[_-]|frame)\d+$", row["lineage_key"], flags=re.I) else "",
                    unmarked_name_collision=row["unmarked_name_collision"], augmented=row["augmented"])
               for row in rows])
    (directory / "visual_review.md").write_text(
        "# Visual review\n\n"
        "Sheets prioritize distinct leakage groups, non-augmented images, dense and sparse scenes, "
        "and different box sizes. Packaging, bundles and lookalike products must be confirmed "
        "visually. Record what appears in the editable contact sheet index; the pipeline does not "
        "infer packaged versus unpackaged status. Inspect competing skincare and toiletry labels "
        "and mixed scenes before applying source-wide completeness.\n\n"
        "Use lineage_review.csv to inspect skincare frame names, largest groups, explicit "
        "augmentation markers and ambiguous repeated stems. Numeric prefix hints do not create "
        "groups automatically. Similar unmarked stems are flagged for review. Exact/perceptual "
        "and historical evidence still group images independently of filename rules.\n",
        encoding="utf-8")
    return index
