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


def ensure_source_mutable(work, tag):
    path = work / "inputs.csv"
    if path.is_file() and any(row["source"] == tag and row["annotation_review"].startswith("public_batch:")
                              for row in table(path, MANIFEST)):
        raise ValueError(f"{tag} has accepted intake. Reuse its draft or choose a new source ID to protect it.")


def match_source_mapping(mapping, source_names):
    """Keep exact semantic mappings and tolerate case/whitespace-only export changes."""
    folded = defaultdict(set)
    for label, target in mapping.items():
        folded[label.strip().casefold()].add(target)
    return {label: mapping[label] if label in mapping else next(iter(folded[label.strip().casefold()]))
            for label in source_names if label in mapping or len(folded[label.strip().casefold()]) == 1}


def candidate_boxes(item, mapping, per_image, consider):
    codes = set(item["flags"]) & BLOCKED_FLAGS
    if codes:
        detail = sorted({issue for _, issue in item.get("label_issues", ())})
        return [], set(), "+".join(detail or sorted(codes))
    boxes = sorted({(CLASSES.index(mapping[raw]), *coords) for raw, *coords in item["boxes"] if raw in mapping})
    if not boxes:
        return [], set(), "no_mapped_boxes"
    if item["lineage"] == "known_augmented":
        return [], set(), "known_augmented_excluded"
    if per_image and not (item.get("rights", {}).get("license_url") and item["rights"].get("attribution_url")):
        return [], set(), "per_photo_license_or_attribution_link_missing"
    classes = {CLASSES[box[0]] for box in boxes}
    if consider and classes.isdisjoint(consider):
        return [], set(), "no_priority_class"
    return boxes, classes, ""


def acquire_draft(work, tag, metadata, candidates, mapping, *, limit=60, consider=None, max_per_session=None,
                  balance_source_labels=False, screening_dir=None, revision=None, label_brands=None):
    """Keep source bytes intact, and write draft records and box labels for review."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag) or limit < 1:
        raise ValueError("Invalid source ID or image quota.")
    if max_per_session is not None and (type(max_per_session) is not int or max_per_session < 1):
        raise ValueError("Session limit must be a positive integer.")
    if (not mapping and screening_dir is None) or set(mapping.values()) - set(CLASSES):
        raise ValueError("Map reviewed exact source class names to frozen KostMate IDs.")
    work = work.resolve()
    dry_run = screening_dir is not None
    if not dry_run:
        ensure_source_mutable(work, tag)
    staged = work / "public_drafts" / tag
    if revision is not None:
        if not re.fullmatch(r"[a-f0-9]{64}", revision):
            raise ValueError("Invalid public draft revision.")
        staged = staged / "revisions" / revision
    stage_images, stage_labels = staged / "images", staged / "labels"
    if not dry_run:
        for path in (stage_images, stage_labels):
            path.mkdir(parents=True, exist_ok=True)
    identity = metadata.get("identity", tag)
    staged_metadata = {"provider": metadata["provider"], "identity": identity, "owner": metadata["owner"],
                       "version": str(metadata["version"]), "license": metadata["license"],
                       "license_url": metadata["license_url"], "attribution": metadata["attribution"],
                       "evidence": metadata["evidence"], "per_image": metadata["per_image"]}
    existing = staged / "source.json"
    if not dry_run and existing.exists() and json.loads(existing.read_text()) != staged_metadata:
        raise ValueError("Use a new source ID when release or terms change.")
    if not dry_run:
        write_json(existing, staged_metadata)

    eligible, excluded = [], []
    observed_labels, mapped_labels, label_issues = Counter(), Counter(), Counter()
    decode_failures = []
    source_lineage = Counter()
    inspected = 0
    for item in candidates:
        inspected += 1
        source_lineage[item["lineage"]] += 1
        observed_labels.update(raw for raw, *_ in item["boxes"])
        label_issues.update(code for _, code in item.get("label_issues", ()))
        if dry_run:
            if not item.get("path"):
                raise ValueError("A dry-run diagnosis needs local exported images.")
            try:
                item["diagnostic_pixels"] = image_info(item["path"])
            except (OSError, ValueError):
                item["diagnostic_pixels"] = None
                decode_failures.append(item["id"])
        boxes, classes, reason = candidate_boxes(item, mapping, staged_metadata["per_image"] == "yes", consider)
        if reason:
            excluded.append({"source_id": item["id"], "reason": reason})
            continue
        mapped_labels.update(CLASSES[box[0]] for box in boxes)
        eligible.append((item, boxes, classes))

    def save_screening(status):
        report_folder = screening_dir if dry_run else staged
        report_folder.mkdir(parents=True, exist_ok=True)
        write_table(report_folder / "excluded.csv", ("source_id", "reason"), excluded)
        evidence = metadata.get("evidence", {})
        write_json(report_folder / "screening.json", {
            "status": status, "dry_run": dry_run, "images_inspected": inspected,
            "exported_class_names": evidence.get("export_class_names"),
            "configured_mapping": evidence.get("configured_mapping", mapping), "effective_mapping": mapping,
            "observed_valid_raw_boxes": observed_labels,
            "unmapped_valid_raw_boxes": {label: count for label, count in observed_labels.items() if label not in mapping},
            "unmapped_declared_classes": sorted(set(evidence.get("export_class_names", [])) - set(mapping)),
            "mapped_boxes_before_selection": mapped_labels, "annotation_issue_counts": label_issues,
            "image_decode_failures_all_scanned": decode_failures if dry_run else None,
            "source_lineage_counts": source_lineage,
            "exclusions": Counter(row["reason"] for row in excluded),
            "sampling": {"cap_images": limit, "max_per_session": max_per_session,
                         "balance_source_labels": balance_source_labels, "eligible_before_sampling": len(eligible),
                         "selected_before_exact_deduplication": selected_before_dedup,
                         "not_examined_after_cap": len(remaining), "retained_drafts": len(staged_rows),
                         "multi_image_candidate_groups": len(by_group)},
        })

    # Spend the image budget across requested classes, including fewer common banana scenes.
    counts, labels, sessions, brands = Counter(), Counter(), Counter(), Counter()
    label_brands = label_brands or {}
    chosen_originals, staged_rows, grouping = set(), [], []
    selected_before_dedup, by_group = 0, {}
    remaining = sorted(eligible, key=lambda row: (len(row[2]) < 2,
                       max(box[3] * box[4] for box in row[1]) < .03, keyed(tag, row[0]["id"])))
    while remaining and len(staged_rows) < limit:
        def priority(row):
            candidate, _, classes = row
            products = {name for name, *_ in candidate["boxes"] if name in mapping}
            return (min((counts[name], PRIORITY.index(name)) for name in classes),
                    min((brands[label_brands[product]] for product in products if product in label_brands), default=0),
                    min((labels[product] for product in products), default=0) if balance_source_labels else 0)
        best_index = min(range(len(remaining)), key=lambda i: priority(remaining[i]))
        item, boxes, classes = remaining.pop(best_index)
        if max_per_session and sessions[item["session"]] >= max_per_session:
            excluded.append({"source_id": item["id"], "reason": "session_quota"})
            continue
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
        if not dry_run:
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
            if dry_run and item["diagnostic_pixels"] is None:
                raise ValueError("Image could not be decoded.")
            exact, dhash, mirror, size = item["diagnostic_pixels"] if dry_run else image_info(image)
            if item.get("dimensions") and tuple(item["dimensions"]) != size:
                raise ValueError("Dataset labels and decoded image dimensions differ.")
        except (OSError, ValueError):
            excluded.append({"source_id": item["id"], "reason": "invalid_image_or_dimensions"})
            continue
        label_data = "".join(" ".join(map(str, box)) + "\n" for box in boxes)
        if not dry_run:
            label.write_text(label_data, encoding="utf-8")
            checked_boxes(label)
        label_sha = hashlib.sha256(label_data.encode()).hexdigest() if dry_run else digest(label)
        rights = item.get("rights", {})
        original = keyed("public-orig", f"{identity}:{item['original']}")
        session = keyed("public-session", f"{identity}:{item['session']}")
        kept = dict(id=row_id, source=tag, role="train", image=image.relative_to(work).as_posix(),
                    label=label.relative_to(work).as_posix(), capture_session=session, original_id=original,
                    product_groups="", lineage=item["lineage"], scene=box_scene(boxes), annotation_review="",
                    rights_ref="")
        group = {**kept, "sha256": exact, "dhash": dhash, "mirror": mirror, "baseline_group": "",
                 "dataset": tag, "split": "train"}
        products = sorted({name for name, *_ in item["boxes"] if name in mapping})
        staged_rows.append(dict(row=kept, original_source_id=item["id"], sha256=exact, label_sha256=label_sha,
                                boxes=boxes, classes=sorted(classes), rights=rights, width=size[0], height=size[1],
                                dhash=dhash, mirror=mirror, source_labels=products))
        grouping.append(group)
        chosen_originals.add(item["original"])
        counts.update(classes)
        labels.update(products)
        brands.update({label_brands[name] for name in products if name in label_brands})
        sessions[item["session"]] += 1
    selected_before_dedup = len(staged_rows)
    if not staged_rows:
        save_screening("empty")
        if dry_run:
            return []
        raise ValueError(f"{tag}: no usable drafts. See public_drafts/{tag}/screening.json and excluded.csv.")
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
        save_screening("empty_after_duplicate_checks")
        if dry_run:
            return []
        raise ValueError(f"{tag}: all drafts were quarantined by duplicate checks. See its screening report.")
    save_screening("simulated" if dry_run else "drafted")
    if dry_run:
        return staged_rows
    write_json(staged / "records.json", staged_rows)
    write_table(staged / "draft_inputs.csv", MANIFEST, [item["row"] for item in staged_rows])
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
        products = ", ".join(item.get("source_labels", ()))
        caption = item["row"]["id"][-10:] + (f" {products[:23]}" if products else "")
        draw.text((x, y + 2), caption, fill="black")
        draw.text((x, y + th - 16), f"{item['row']['scene']} | {len(boxes)} boxes", fill="black")
    canvas.save(output, quality=88)


def draft_directory(work, tag, *, initial=False):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag):
        raise ValueError("Invalid source ID in draft selection.")
    base = work / "public_drafts" / tag
    pointer = base / "active_revision.json"
    if initial or not pointer.is_file():
        return base
    revision = json.loads(pointer.read_text())["revision"]
    if not re.fullmatch(r"[a-f0-9]{64}", revision):
        raise ValueError(f"Invalid active draft revision for {tag}.")
    return base / "revisions" / revision


def read_draft(folder):
    return json.loads((folder / "source.json").read_text()), json.loads((folder / "records.json").read_text())


def source_records(work, tags):
    for tag in tags:
        yield tag, *read_draft(draft_directory(work, tag))


def draft_rights_digest(work, tag, meta, records):
    base = draft_directory(work, tag, initial=True)
    if draft_directory(work, tag) != base:
        original_meta, original_records = read_draft(base)
        # A mapping-only revision of the same source-level grant keeps the
        # original rights fingerprint. Sample/label fingerprints still change.
        if meta == original_meta and meta["per_image"] == "no":
            records = original_records
    return hash_json([meta, [(item["row"]["id"], item["rights"]) for item in records]])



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
    requested = set(tags)
    active = {tag: (meta, records) for tag, meta, records in source_records(work, tags)}
    # Retain other sources' strata. Report cross-source connections separately, since
    # contact sheets and their review fingerprint use within-source independent groups.
    known = requested | {row["source"] for row in prior.values()}
    available = [tag for tag in sorted(known) if (draft_directory(work, tag) / "records.json").is_file()]
    for tag, _, records in source_records(work, available):
        for item in records:
            shared.append({**item["row"], "dataset": tag, "split": "train", "baseline_group": item["group"],
                           "sha256": item["sha256"], "dhash": item["dhash"], "mirror": item["mirror"]})
    overlap_fields = ("group", "id", "source", "sha256", "reasons")
    overlaps = [{k: row[k] for k in overlap_fields}
                for members in group_rows(shared, 5) if len({row["source"] for row in members}) > 1
                for row in members]
    overlap_path = out / "cross_source_candidates.csv"
    historical = {row["id"]: row for row in table(overlap_path, overlap_fields)} if overlap_path.is_file() else {}
    cross = {row["id"]: row for row in overlaps}
    affected = {row["source"] for identifier, row in (historical | cross).items()
                if historical.get(identifier, {}).get("group") != cross.get(identifier, {}).get("group")}
    active.update({tag: (meta, records) for tag, meta, records in source_records(
        work, [tag for tag in available if tag in affected and tag not in active])})
    scope = set(active)
    for tag, (meta, records) in active.items():
        # Include the per-image rights metadata in the version that a reviewer accepts.
        rights_digest = draft_rights_digest(work, tag, meta, records)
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
            batch_id = tag + "--" + cls
            saved = prior.get(batch_id, {})
            # Preserve an unselected source's original sample cap while documenting a new overlap.
            limit = sample_size if tag in requested or not saved else int(saved["sampled_groups"])
            picked = []
            groups = set()
            while len(picked) < limit:
                previous_size = len(picked)
                for bucket in by_scene.values():
                    current = next((item for item in bucket if item["group"] not in groups), None)
                    if current:
                        picked.append(current)
                        groups.add(current["group"])
                    if len(picked) == limit:
                        break
                if len(picked) == previous_size:
                    break
            preview = contacts / (batch_id + ".jpg")
            evidence = [rights_digest, items, [item["row"]["id"] for item in picked]]
            linked_groups = {item["row"]["id"]: cross[item["row"]["id"]]["group"]
                             for item in items if item["row"]["id"] in cross}
            if linked_groups:
                evidence.append(linked_groups)
            fingerprint = hash_json(evidence)
            summary = {"batch": batch_id, "source": tag, "class": cls, "fingerprint": fingerprint, "images": len(items),
                       "groups": len(strata_groups), "sampled_groups": len(groups),
                       "contact_sheet": preview.relative_to(work).as_posix(),
                       "decision": "pending", "reviewer": "", "reviewed_on": "", "notes": ""}
            if saved.get("fingerprint") == fingerprint:
                summary.update({k: saved[k] for k in ("decision", "reviewer", "reviewed_on", "notes")})
            if not preview.is_file() or saved.get("fingerprint") != fingerprint:
                sheet(work, picked, preview)
            summaries.append(summary)
            distribution.append(dict(source=tag, cls=cls, images=len(items), groups=len(strata_groups),
                                     boxes=sum(sum(NAMES[box[0]] == cls for box in item["boxes"]) for item in items)))
    write_table(overlap_path, overlap_fields, overlaps)
    active_batches = {row["batch"]: row for row in summaries}
    active_rights = {row["source"]: row for row in licenses}
    changes = []
    for kind, fingerprint, previous, current in (("batch", "fingerprint", prior, active_batches),
            ("rights", "metadata_sha256", prior_rights, active_rights)):
        for identifier, old in previous.items():
            if old["source"] not in scope:
                continue
            latest = current.get(identifier, {})
            if old[fingerprint] == latest.get(fingerprint):
                continue
            evidence = out / "review_history" / (hash_json(old) + ".json")
            evidence.parent.mkdir(exist_ok=True)
            write_json(evidence, old)
            changes.append(dict(kind=kind, id=identifier, source=old["source"], previous=old[fingerprint],
                                current=latest.get(fingerprint, ""), previous_decision=old["decision"],
                                reason="fingerprint_changed" if latest else "stratum_retired",
                                historical_record=evidence.relative_to(work).as_posix()))
    change_fields = ("kind", "id", "source", "previous", "current", "previous_decision", "reason", "historical_record")
    path = out / "review_changes.csv"
    history = table(path, change_fields) if path.exists() else []
    distinct = {tuple(row[field] for field in change_fields): row for row in history + changes}
    write_table(path, change_fields, distinct.values())
    write_table(out / "batches.csv", BATCH_FIELDS, [*(row for row in prior.values() if row["source"] not in scope), *summaries])
    write_table(out / "draft_licenses.csv", RIGHTS_FIELDS,
                [*(row for row in prior_rights.values() if row["source"] not in scope), *licenses])

    def update_stats(name, fields, records):
        path = out / name
        old = table(path, fields) if path.is_file() else []
        write_table(path, fields, [*(row for row in old if row["source"] not in scope), *records])

    update_stats("distribution.csv", ("source", "cls", "images", "groups", "boxes"), distribution)
    update_stats("object_sizes.csv", ("source", "class", "area_bin", "boxes"), [
        {"source": a, "class": b, "area_bin": c, "boxes": n} for (a, b, c), n in sorted(sizes.items())])
    changed_ids = {row["id"] for row in distinct.values() if row["kind"] == "batch"
                   and row["previous_decision"] == "accept"}
    return [*summaries, *(row for row in prior.values() if row["source"] not in scope
                         and row["batch"] in changed_ids and row["decision"] != "accept")]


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


def pending_overlap_ids(work, decisions):
    review = work / "public_review"
    changes = table(review / "review_changes.csv", ("kind", "id", "previous_decision"))
    reopened = {item["id"] for item in changes if item["kind"] == "batch" and item["previous_decision"] == "accept"
                and item["id"] in decisions and decisions[item["id"]]["decision"] != "accept"}
    if not reopened:
        return set()
    overlaps = table(review / "cross_source_candidates.csv", ("source", "id", "group"))
    sources = sorted({row["source"] for row in overlaps if any(
        name.startswith(row["source"] + "--") for name in reopened)})
    affected = {item["row"]["id"] for tag, _, records in source_records(work, sources)
                for item in records if any(f"{tag}--{cls}" in reopened for cls in item["classes"])}
    blocked_groups = {row["group"] for row in overlaps if row["id"] in affected}
    return {row["id"] for row in overlaps if row["group"] in blocked_groups}


def admit_public(work, tags, sample_size=9, excluded_ids=()):
    """Refresh stale assessments and add only rights-approved, sampled-batch train rows."""
    batches(work, tags, sample_size)
    review = work / "public_review"
    decisions = {row["batch"]: row for row in table(review / "batches.csv", BATCH_FIELDS)}
    rights = {row["source"]: row for row in table(review / "draft_licenses.csv", RIGHTS_FIELDS)}
    pending_overlap = pending_overlap_ids(work, decisions)
    held_for_overlap_review = 0
    inputs = work / "inputs.csv"
    previous_intake = {row["id"]: row for row in table(inputs, MANIFEST)} if inputs.exists() else {}
    existing = work / "licenses.csv"
    old = table(existing, LICENSES) if existing.exists() else []
    existing_sources = {row["source"] for row in old}
    releases, accepted, admitted = [], [], []
    for tag, meta, records in source_records(work, tags):
        decision = rights[tag]
        if decision["decision"] != "accept":
            continue
        if not all(decision.get(key) for key in ("reviewed_by", "reviewed_on", "evidence", "scope")):
            raise ValueError(f"Missing rights signoff for {tag}")
        # Preserve source-level decision and all accepted per-image metadata in the private intake.
        rights_path = review / (tag + "-attribution.json")
        if tag not in existing_sources:
            write_json(rights_path, {"release": meta, "decision": decision,
                                     "records": {item["row"]["id"]: {"source_image_id": item["original_source_id"],
                                                                   **item["rights"]} for item in records}})
            release = {key: decision[key] for key in LICENSES}
            release["evidence"] += f" | {rights_path.relative_to(work).as_posix()}"
            releases.append(release)
        elif not rights_path.is_file():
            raise ValueError(f"{tag} conflicts with a manually managed rights record.")
        for item in records:
            row = dict(item["row"])
            if row["id"] in excluded_ids:
                continue
            previous = previous_intake.get(row["id"])
            if previous and previous["source"] == tag and previous["annotation_review"].startswith("public_batch:"):
                continue
            reviews = [decisions[f"{tag}--{cls}"] for cls in item["classes"]]
            if any(batch["decision"] != "accept" for batch in reviews):
                continue
            if row["id"] in pending_overlap:
                held_for_overlap_review += 1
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
    pending = review / ".licenses-to-validate.csv"
    write_table(pending, LICENSES, [*old, *releases])
    rights_register(pending)
    if admitted:
        receipt = review / ("admission-" + hash_json(admitted) + ".json")
        write_json(receipt, admitted)
        for row in accepted:
            row["rights_ref"] = f"{receipt.relative_to(work).as_posix()}#{row['id']}"
    merge(inputs, MANIFEST, "id", accepted)
    pending.replace(existing)
    return {"converted_to_train_intake": len(accepted), "approved_source_rights": len(releases),
            "previous_intake_preserved": len(previous_intake), "held_for_overlap_review": held_for_overlap_review}
