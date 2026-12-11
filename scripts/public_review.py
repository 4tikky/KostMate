"""Draft and review limited public-source batches without claiming individual verification."""

import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from scripts.common import write_csv
from scripts.model_evaluation import annotate, normalized_to_xyxy
from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.prepare_v2 import (LICENSES, MANIFEST, NAMES, box_scene, checked_boxes, deterministic_json,
                                group_rows, image_info, inside, rights_register, table)
from scripts.public_sources import download
from scripts.verify_browser_model import CLASSES

PRIORITY = ("apple", "milk", "egg", "shampoo", "lipstick", "toothbrush",
            "serum", "moisturizer", "sunscreen", "bread", "rice", "banana")
BLOCKED_FLAGS = {"target_crowd", "target_group_or_depiction", "invalid_target_box",
                 "invalid_or_empty_annotation", "rotation_review"}
BATCH_FIELDS = ("batch", "source", "class", "fingerprint", "images", "groups", "sampled_groups",
                "contact_sheet", "decision", "reviewer", "reviewed_on", "notes")
RIGHTS_FIELDS = ("source", "metadata_sha256", "owner", "version", "license", "license_url",
                 "attribution", "per_image", "decision", "scope", "reviewed_by", "reviewed_on", "evidence")


def hash_json(value):
    return hashlib.sha256(deterministic_json(value)).hexdigest()


def keyed(prefix, value):
    return prefix + "-" + hashlib.sha256(value.encode()).hexdigest()[:20]


def write_table(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".pending")
    write_csv(temporary, fields, rows)
    temporary.replace(path)


def acquire_draft(work, tag, metadata, candidates, mapping, *, limit=60, consider=None):
    """Keep source bytes intact, and write draft records and box labels for review."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag) or limit < 1:
        raise ValueError("Invalid source ID or image quota.")
    if not mapping or set(mapping.values()) - set(CLASSES):
        raise ValueError("Map reviewed exact source class names to frozen KostMate IDs.")
    work = work.resolve()
    staged = work / "public_drafts" / tag
    stage_images, stage_labels = staged / "images", staged / "labels"
    for path in (stage_images, stage_labels):
        path.mkdir(parents=True, exist_ok=True)
    identity = metadata.get("identity", tag)
    staged_metadata = {"provider": metadata["provider"], "identity": identity, "owner": metadata["owner"],
                       "version": str(metadata["version"]), "license": metadata["license"],
                       "license_url": metadata["license_url"], "attribution": metadata["attribution"],
                       "evidence": metadata["evidence"], "per_image": metadata["per_image"]}
    existing = staged / "source.json"
    if existing.exists() and json.loads(existing.read_text()) != staged_metadata:
        raise ValueError("Use a new source ID when release or terms change.")
    write_json(existing, staged_metadata)

    eligible, excluded = [], []
    for item in candidates:
        boxes = sorted({(CLASSES.index(mapping[raw]), *coords) for raw, *coords in item["boxes"] if raw in mapping})
        if not boxes:
            continue
        if set(item["flags"]) & BLOCKED_FLAGS:
            excluded.append({"source_id": item["id"], "reason": "+".join(item["flags"])})
            continue
        if item["lineage"] == "known_augmented":
            excluded.append({"source_id": item["id"], "reason": "known_augmented_excluded"})
            continue
        if staged_metadata["per_image"] == "yes" and not (item.get("rights", {}).get("license_url")
                and item["rights"].get("attribution_url")):
            excluded.append({"source_id": item["id"], "reason": "per_photo_license_or_attribution_link_missing"})
            continue
        classes = {CLASSES[box[0]] for box in boxes}
        if consider and classes.isdisjoint(consider):
            continue
        eligible.append((item, boxes, classes))

    # Spend the image budget across requested classes, including fewer common banana scenes.
    counts, chosen_originals, staged_rows, grouping = Counter(), set(), [], []
    remaining = sorted(eligible, key=lambda row: (len(row[2]) < 2,
                       max(box[3] * box[4] for box in row[1]) < .03, keyed(tag, row[0]["id"])))
    while remaining and len(staged_rows) < limit:
        best_index = min(range(len(remaining)), key=lambda i: min(
            (counts[name], PRIORITY.index(name)) for name in remaining[i][2]))
        item, boxes, classes = remaining.pop(best_index)
        if item["original"] in chosen_originals:
            excluded.append({"source_id": item["id"], "reason": "repeated_source_original"})
            continue
        row_id = keyed(tag, item["id"])
        suffix = item.get("extension") or item["path"].suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            excluded.append({"source_id": item["id"], "reason": "unsupported_image_extension"})
            continue
        image = stage_images / (row_id + suffix)
        label = stage_labels / (row_id + ".txt")
        if item.get("url"):
            # Keep transport resumability files separate from the copied draft data.
            try:
                downloaded = download(item["url"], work / "public_cache" / tag / "photos" / image.name, row_id)
            except ValueError as error:
                if not str(error).endswith(("HTTP 404", "HTTP 410")):
                    raise
                excluded.append({"source_id": item["id"], "reason": "public_photo_missing"})
                continue
            if not image.exists() or digest(image) != digest(downloaded):
                shutil.copyfile(downloaded, image)
        elif not image.exists() or digest(image) != digest(item["path"]):
            shutil.copyfile(item["path"], image)
        try:
            exact, dhash, mirror, size = image_info(image)
            if item.get("dimensions") and tuple(item["dimensions"]) != size:
                raise ValueError("Dataset labels and decoded image dimensions differ.")
        except (OSError, ValueError):
            excluded.append({"source_id": item["id"], "reason": "invalid_image_or_dimensions"})
            continue
        label.write_text("".join(" ".join(map(str, box)) + "\n" for box in boxes), encoding="utf-8")
        checked_boxes(label)
        rights = item.get("rights", {})
        original = keyed("public-orig", f"{identity}:{item['original']}")
        session = keyed("public-session", f"{identity}:{item['session']}")
        kept = dict(id=row_id, source=tag, role="train", image=image.relative_to(work).as_posix(),
                    label=label.relative_to(work).as_posix(), capture_session=session, original_id=original,
                    product_groups="", lineage=item["lineage"], scene=box_scene(boxes), annotation_review="",
                    rights_ref="")
        group = {**kept, "sha256": exact, "dhash": dhash, "mirror": mirror, "baseline_group": "",
                 "dataset": tag, "split": "train"}
        staged_rows.append(dict(row=kept, original_source_id=item["id"], sha256=exact, label_sha256=digest(label),
                                boxes=boxes, classes=sorted(classes), rights=rights, width=size[0], height=size[1],
                                dhash=dhash, mirror=mirror))
        grouping.append(group)
        chosen_originals.add(item["original"])
        counts.update(classes)
    if not staged_rows:
        raise ValueError(f"{tag}: no usable public image drafts after rights and integrity filters.")
    # Group reviewed candidates conservatively. Exact copies with conflicting labels are held.
    groups = list(group_rows(grouping, 5))
    index = {row["id"]: row for row in grouping}
    by_hash = defaultdict(list)
    by_group = Counter(group[0]["group"] for group in groups if len(group) > 1)
    for item in staged_rows:
        item["group"] = index[item["row"]["id"]]["group"]
        by_hash[item["sha256"]].append(item)
    removed = set()
    for duplicates in by_hash.values():
        if len(duplicates) == 1:
            continue
        same = all(item["boxes"] == duplicates[0]["boxes"] for item in duplicates)
        for item in duplicates[1:] if same else duplicates:
            removed.add(item["row"]["id"])
            excluded.append({"source_id": item["original_source_id"], "reason": "exact_duplicate" if same else "conflicting_exact_labels"})
    staged_rows = [item for item in staged_rows if item["row"]["id"] not in removed]
    if not staged_rows:
        raise ValueError(f"{tag}: all drafts were quarantined by duplicate checks.")
    write_json(staged / "records.json", staged_rows)
    write_table(staged / "draft_inputs.csv", MANIFEST, [item["row"] for item in staged_rows])
    write_table(staged / "excluded.csv", ("source_id", "reason"), excluded)
    write_json(staged / "risk_summary.json", {"label_completeness": "unverified; mapped labels may omit other supported objects",
                                              "near_or_lineage_groups": len(by_group), "excluded": len(excluded),
                                              "scenes": Counter(item["row"]["scene"] for item in staged_rows),
                                              "lineage": Counter(item["row"]["lineage"] for item in staged_rows)})
    return staged_rows


def sheet(work, selected, output):
    columns, tw, th = 3, 220, 190
    canvas = Image.new("RGB", (columns * tw, ((len(selected) + columns - 1) // columns) * th), "#f6f5f0")
    draw = ImageDraw.Draw(canvas)
    for i, item in enumerate(selected):
        with Image.open(inside(work, item["row"]["image"])) as original:
            sample = ImageOps.exif_transpose(original).convert("RGB")
        boxes = normalized_to_xyxy(item["boxes"], *sample.size)
        annotate(sample, [(box, NAMES[ix], "#24ff8a") for ix, box in boxes])
        sample.thumbnail((tw - 10, th - 35))
        x, y = (i % columns) * tw + 5, (i // columns) * th
        canvas.paste(sample, (x, y + 18))
        draw.text((x, y + 2), item["row"]["id"][-16:], fill="black")
        draw.text((x, y + th - 16), f"{item['row']['scene']} | {len(boxes)} boxes", fill="black")
    canvas.save(output, quality=88)


def source_records(work, tags):
    for tag in tags:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag):
            raise ValueError("Invalid source ID in draft selection.")
        base = work / "public_drafts" / tag
        yield tag, json.loads((base / "source.json").read_text()), json.loads((base / "records.json").read_text())


def batches(work, tags, sample_size=9):
    """Regenerate tables while retaining only decisions bound to the same data and sample."""
    if sample_size < 1 or len(set(tags)) != len(tags):
        raise ValueError("Use a positive sample size and unique source IDs.")
    out = work / "public_review"
    contacts = out / "contact_sheets"
    contacts.mkdir(parents=True, exist_ok=True)
    prior = {row["batch"]: row for row in table(out / "batches.csv", BATCH_FIELDS)} if (out / "batches.csv").exists() else {}
    prior_rights = {row["source"]: row for row in table(out / "draft_licenses.csv", RIGHTS_FIELDS)} if (out / "draft_licenses.csv").exists() else {}
    summaries, licenses, distribution, sizes, shared = [], [], [], Counter(), []
    for tag, meta, records in source_records(work, tags):
        for item in records:
            shared.append({**item["row"], "dataset": tag, "split": "train", "baseline_group": "",
                           "sha256": item["sha256"], "dhash": item["dhash"], "mirror": item["mirror"]})
        # Include the per-image rights metadata in the version that a reviewer accepts.
        rights_digest = hash_json([meta, [(item["row"]["id"], item["rights"]) for item in records]])
        rows = {key: meta[key] for key in ("owner", "version", "license", "license_url", "attribution", "per_image")}
        rights = dict(source=tag, metadata_sha256=rights_digest, decision="pending", scope="",
                      reviewed_by="", reviewed_on="", evidence="", **rows)
        previous = prior_rights.get(tag, {})
        if previous.get("metadata_sha256") == rights_digest:
            rights.update({k: previous[k] for k in ("decision", "scope", "reviewed_by", "reviewed_on", "evidence")})
        licenses.append(rights)
        strata = defaultdict(list)
        for item in records:
            for cls in item["classes"]:
                strata[cls].append(item)
            for cls, _, _, w, h in item["boxes"]:
                size = "small_lt_0.01" if w * h < .01 else "medium_lt_0.09" if w * h < .09 else "large_gte_0.09"
                sizes[tag, NAMES[cls], size] += 1
        for cls, items in sorted(strata.items(), key=lambda pair: PRIORITY.index(pair[0])):
            strata_groups = {item["group"] for item in items}
            by_scene = defaultdict(list)
            for item in sorted(items, key=lambda row: hash_json(row["row"]["id"])):
                by_scene[item["row"]["scene"]].append(item)
            picked = []
            groups = set()
            while len(picked) < sample_size:
                previous_size = len(picked)
                for bucket in by_scene.values():
                    current = next((item for item in bucket if item["group"] not in groups), None)
                    if current:
                        picked.append(current)
                        groups.add(current["group"])
                    if len(picked) == sample_size:
                        break
                if len(picked) == previous_size:
                    break
            batch_id = tag + "--" + cls
            preview = contacts / (batch_id + ".jpg")
            sheet(work, picked, preview)
            fingerprint = hash_json([rights_digest, items, [item["row"]["id"] for item in picked]])
            summary = {"batch": batch_id, "source": tag, "class": cls, "fingerprint": fingerprint, "images": len(items),
                       "groups": len(strata_groups), "sampled_groups": len(groups),
                       "contact_sheet": preview.relative_to(work).as_posix(),
                       "decision": "pending", "reviewer": "", "reviewed_on": "", "notes": ""}
            saved = prior.get(batch_id, {})
            if saved.get("fingerprint") == fingerprint:
                summary.update({k: saved[k] for k in ("decision", "reviewer", "reviewed_on", "notes")})
            summaries.append(summary)
            distribution.append(dict(source=tag, cls=cls, images=len(items), groups=len(strata_groups),
                                     boxes=sum(sum(NAMES[box[0]] == cls for box in item["boxes"]) for item in items)))
    overlap_fields = ("group", "id", "source", "sha256", "reasons")
    overlaps = [{k: row[k] for k in overlap_fields}
                for members in group_rows(shared, 5) if len({row["source"] for row in members}) > 1
                for row in members]
    write_table(out / "cross_source_candidates.csv", overlap_fields, overlaps)
    write_table(out / "batches.csv", BATCH_FIELDS, summaries)
    write_table(out / "draft_licenses.csv", RIGHTS_FIELDS, licenses)
    write_table(out / "distribution.csv", ("source", "cls", "images", "groups", "boxes"), distribution)
    write_table(out / "object_sizes.csv", ("source", "class", "area_bin", "boxes"), [
        {"source": a, "class": b, "area_bin": c, "boxes": n} for (a, b, c), n in sorted(sizes.items())])
    return summaries


def set_decisions(work, *, batches_by_id=None, rights_by_id=None, reviewer, reviewed_on):
    """Record one evidenced decision per source or class stratum."""
    root = work / "public_review"
    for filename, fields, key, edit, reviewer_field in (
        ("batches.csv", BATCH_FIELDS, "batch", batches_by_id, "reviewer"),
        ("draft_licenses.csv", RIGHTS_FIELDS, "source", rights_by_id, "reviewed_by"),
    ):
        if not edit:
            continue
        path = root / filename
        rows = {row[key]: row for row in table(path, fields)}
        for identifier, detail in edit.items():
            if identifier not in rows:
                raise ValueError(f"Unknown {key}: {identifier}")
            editable = {"decision", "notes"} if key == "batch" else {"decision", "scope", "evidence"}
            if set(detail) - editable or detail.get("decision") not in {"accept", "reject", "pending"}:
                raise ValueError(f"Invalid review fields for {identifier}")
            if not reviewer.strip() or not re.fullmatch(r"\d{4}-\d\d-\d\d", reviewed_on):
                raise ValueError("Record a reviewer and date.")
            if detail["decision"] == "accept" and (not detail.get("notes" if key == "batch" else "evidence", "").strip()
                    or key == "source" and detail.get("scope") not in {"private_training", "redistribution"}):
                raise ValueError(f"Acceptance requires review evidence and, for rights, an approved scope: {identifier}")
            rows[identifier].update(detail)
            rows[identifier][reviewer_field] = reviewer.strip()
            rows[identifier]["reviewed_on"] = reviewed_on
        write_table(path, fields, rows.values())


def merge(path, fields, key, rows, replace_scope=None):
    """Keep manual rows, update only rows belonging to the explicit managed source scope."""
    before = table(path, fields) if path.exists() else []
    if replace_scope is not None:
        before = [row for row in before if not replace_scope(row)]
    combined = {row[key]: row for row in before}
    if len(combined) != len(before):
        raise ValueError(f"Duplicate {key} values in {path.name}")
    for row in rows:
        if row[key] in combined and combined[row[key]] != row:
            raise ValueError(f"Existing manual intake conflicts with {row[key]}")
        combined[row[key]] = row
    write_table(path, fields, [combined[name] for name in sorted(combined)])


def admit_public(work, tags, sample_size=9, excluded_ids=()):
    """Refresh stale assessments and add only rights-approved, sampled-batch train rows."""
    batches(work, tags, sample_size)
    review = work / "public_review"
    decisions = {row["batch"]: row for row in table(review / "batches.csv", BATCH_FIELDS)}
    rights = {row["source"]: row for row in table(review / "draft_licenses.csv", RIGHTS_FIELDS)}
    releases, accepted, admitted = [], [], []
    for tag, meta, records in source_records(work, tags):
        decision = rights[tag]
        if decision["decision"] != "accept":
            continue
        if not all(decision.get(key) for key in ("reviewed_by", "reviewed_on", "evidence", "scope")):
            raise ValueError(f"Missing rights signoff for {tag}")
        # Preserve source-level decision and all accepted per-image metadata in the private intake.
        rights_path = review / (tag + "-attribution.json")
        write_json(rights_path, {"release": meta, "decision": decision,
                                 "records": {item["row"]["id"]: {"source_image_id": item["original_source_id"],
                                                               **item["rights"]} for item in records}})
        release = {key: decision[key] for key in LICENSES}
        release["evidence"] += f" | {rights_path.relative_to(work).as_posix()}"
        releases.append(release)
        for item in records:
            row = dict(item["row"])
            if row["id"] in excluded_ids:
                continue
            reviews = [decisions[f"{tag}--{cls}"] for cls in item["classes"]]
            if any(batch["decision"] != "accept" for batch in reviews):
                continue
            if any(not all(batch[k] for k in ("reviewer", "reviewed_on", "notes")) for batch in reviews):
                raise ValueError(f"Missing sampled class review evidence for {row['id']}")
            if digest(inside(work, row["image"])) != item["sha256"] or digest(inside(work, row["label"])) != item["label_sha256"]:
                raise ValueError(f"Draft changed after review: {row['id']}")
            row["annotation_review"] = "public_batch:" + hash_json(reviews)
            accepted.append(row)
            admitted.append({"id": row["id"], "source": tag, "annotation_review": row["annotation_review"],
                             "policy": "sampled_batch_acceptance_not_individual_verification",
                             "batches": reviews, "image_sha256": item["sha256"], "label_sha256": item["label_sha256"],
                             "source_image_id": item["original_source_id"], "image_rights": item["rights"],
                             "source_rights": decision})
    # Validate the merged license register before changing either intake table.
    existing = work / "licenses.csv"
    old = table(existing, LICENSES) if existing.exists() else []
    before = [row for row in old if not (row["source"] in tags and " | public_review/" in row["evidence"])]
    for row in releases:
        if any(old_row["source"] == row["source"] for old_row in before):
            raise ValueError(f"Public upload conflicts with a manual license row: {row['source']}")
    pending = review / ".licenses-to-validate.csv"
    write_table(pending, LICENSES, [*before, *releases])
    rights_register(pending)
    if admitted:
        receipt = review / ("admission-" + hash_json(admitted) + ".json")
        write_json(receipt, admitted)
        for row in accepted:
            row["rights_ref"] = f"{receipt.relative_to(work).as_posix()}#{row['id']}"
    merge(work / "inputs.csv", MANIFEST, "id", accepted,
          lambda row: row["source"] in tags and row["annotation_review"].startswith("public_batch:"))
    pending.replace(existing)
    return {"converted_to_train_intake": len(accepted), "approved_source_rights": len(releases)}
