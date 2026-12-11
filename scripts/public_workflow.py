"""Run source adapters and stage reviewed custom and diagnostic bundles."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.clean_annotations import split_pairs
from scripts.prepare_dataset import digest
from scripts.common import read_yaml
from scripts.custom_annotation import CUSTOM_ROLES
from scripts.external_provenance import EXTERNAL_LINEAGE, EXTERNAL_SOURCE
from scripts.prepare_v2 import (BASELINE, CLASSES, CONFIG, CUSTOM_REVIEW_PREFIX, LICENSES, MANIFEST, box_scene,
                                checked_boxes, group_rows, image_info, indexed, load_baseline, load_new_rows,
                                protected_external_matches, rights_register, table)
from scripts.public_review import (acquire_draft, candidate_boxes, draft_directory, ensure_source_mutable, keyed, match_source_mapping,
                                   merge, write_table)
from scripts.model_training import write_json
from scripts.roboflow_normalization import extract_roboflow
from scripts.public_sources import (COCO_ARCHIVE, COCO_NAMES, OPEN_IMAGES, OI_NAMES, coco_candidates, download, extract,
                                    open_images_candidates, roboflow_archive, roboflow_candidates, roboflow_layout, roboflow_metadata)

CC_BY = "https://creativecommons.org/licenses/by/4.0/"
COCO_TERMS = "https://cocodataset.org/#termsofuse"
OI_TERMS = "https://storage.googleapis.com/openimages/web/download_v7.html"


def acquire_public(work, source, key=None):
    """Explicit opt-in for one release. Source/image rights still need independent signoff."""
    work = work.resolve()
    tag = source["id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag):
        raise ValueError("Source IDs must use lower-case ASCII, digits, underscores or hyphens.")
    ensure_source_mutable(work, tag)
    deteksi_policy = source.get("mapping_policy") == "deteksi_export_products"
    label_brands = None
    if deteksi_policy:
        if (tag != "rf_sunscreen_deteksi_v3" or source["provider"] != "roboflow"
                or source.get("project") != "deteksiskincare/skincare-detection" or source.get("version") != 3):
            raise ValueError("The Deteksi product catalog is limited to the pinned v3 source.")
        if (draft_directory(work, tag) / "records.json").is_file():
            raise ValueError("Use the B2c cached retry to preserve and revise the existing Deteksi draft.")
    cache = work / "public_cache" / tag
    provider = source["provider"]
    if provider == "roboflow":
        details = roboflow_metadata(source["project"], key, source["version"])
        if details.get("type") != "object-detection" or details.get("license") != source["expected_license"]:
            raise ValueError("Roboflow task or license differs from the reviewed selection.")
        if not source.get("license_url"):
            raise ValueError("Record the reviewed terms URL when selecting a Roboflow version.")
        declared = details.get("license_url", "").rstrip("/")
        if declared and declared != source["license_url"].rstrip("/"):
            raise ValueError("Roboflow published terms URL differs from the reviewed selection.")
        if details["release"].get("augmentation") and not source.get("allow_augmented_release"):
            raise ValueError("Selected version has published augmentation settings. Choose a non-augmented release.")
        if source.get("local_archive"):
            archive = Path(source["local_archive"])
            if not source.get("archive_sha256") or digest(archive) != source["archive_sha256"]:
                raise ValueError("The manually supplied Roboflow archive does not match its recorded SHA-256.")
        else:
            archive = roboflow_archive(details, key, cache)
        dataset, normalization = extract_roboflow(archive, cache / "yolo", cache / "archive_checks")
        metadata = dict(identity="roboflow:" + details["project"], owner=details["owner"], version=str(details["version"]), license=details["license"],
                        license_url=source["license_url"], per_image=source.get("per_image", "no"),
                        attribution=details["url"], evidence={**details, "archive_sha256": digest(archive)})
        if normalization:
            metadata["evidence"]["archive_normalization"] = normalization
        if metadata["per_image"] != "no":
            raise ValueError("A Roboflow export lacks automated per-photo terms. Review those outside this adapter.")
        _, names = roboflow_layout(dataset)
        metadata["evidence"]["export_class_names"] = list(names.values())
        metadata["evidence"]["configured_mapping"] = source["mapping"]
        candidates = roboflow_candidates(dataset)
        if deteksi_policy:
            from scripts.sunscreen_mapping import propose_sunscreens

            proposed = propose_sunscreens(names)
            mapping = {row["exported_label"]: row["target"] for row in proposed if row["target"]}
            label_brands = {row["exported_label"]: row["brand"].casefold() for row in proposed if row["target"]}
        else:
            mapping = match_source_mapping(source["mapping"], names.values())
        if not mapping:
            raise ValueError(f"None of the reviewed labels are present in export data.yaml: {list(names.values())}")
    elif provider == "coco":
        split = source.get("split", "val2017")
        if split not in {"train2017", "val2017"}:
            raise ValueError("Select train2017 or val2017 for COCO.")
        original = source.get("local_instances")
        archive = None
        if not original:
            archive = download(COCO_ARCHIVE, work / "public_cache" / "coco2017_shared" / "annotations.zip", "coco:2017:instances")
            original = extract(archive, archive.parent / "metadata") / f"annotations/instances_{split}.json"
        instances = Path(original)
        if instances.name != f"instances_{split}.json":
            raise ValueError("Select the official instances JSON matching the configured COCO split.")
        candidates, mapping = coco_candidates(instances, source["license_ids"], split), COCO_NAMES
        metadata = dict(identity="coco", owner="COCO Consortium and photographers", version=split,
                        license="COCO annotations and per-image licenses", license_url=COCO_TERMS,
                        attribution=COCO_TERMS, per_image="yes",
                        evidence=dict(instances_sha256=digest(instances), reviewed_license_ids=source["license_ids"],
                                      archive_sha256=digest(archive) if archive else None))
    elif provider == "open_images":
        original = Path(source["local_metadata"]) if source.get("local_metadata") else cache
        if not source.get("local_metadata"):
            for filename, url in OPEN_IMAGES.items():
                download(url, cache / filename, "open-images:validation:" + filename)
        candidates = open_images_candidates(original, source["license_urls"])
        mapping = OI_NAMES
        metadata = dict(identity="open_images", owner="Open Images and credited photographers", version="V7 box task / published validation files",
                        license="Open Images annotations and per-image licenses", license_url=OI_TERMS,
                        attribution=OI_TERMS, per_image="yes",
                        evidence=dict(files={name: digest(original / name) for name in OPEN_IMAGES},
                                      reviewed_license_urls=source["license_urls"]))
    else:
        raise ValueError(f"Unrecognized dataset provider: {provider}")
    return len(acquire_draft(work, tag, {"provider": provider, **metadata}, candidates,
                             mapping, limit=source.get("limit", 60), consider=source.get("consider"),
                             max_per_session=source.get("max_per_session"),
                             balance_source_labels=source.get("balance_source_labels", False), label_brands=label_brands))


RETRY_IDS = ("rf_serum_glowface_v3", "rf_sunscreen_honasa_v2", "rf_rice_bags_v4")


def cached_draft_source_ids(work, tags):
    return [tag for tag in tags if (draft_directory(work, tag) / "source.json").is_file()
            and (draft_directory(work, tag) / "records.json").is_file()]


def retry_public_sources(work, catalog, expansion_ids, key=None, retry_ids=RETRY_IDS):
    """Retry only failed sources and reopen all completed drafts for B3."""
    outcomes = {}
    for tag in retry_ids:
        if cached_draft_source_ids(work, (tag,)):
            outcomes[tag] = {"status": "existing_draft_preserved"}
            continue
        try:
            outcomes[tag] = {"status": "drafted", "candidates": acquire_public(work, catalog[tag], key)}
        except (OSError, ValueError) as error:
            outcomes[tag] = {"status": "blocked", "detail": str(error)}
    return outcomes, cached_draft_source_ids(work, dict.fromkeys([*expansion_ids, *retry_ids]))


def diagnose_roboflow_screening(work, source):
    """Replay selection from the cached YOLO data without rewriting any draft or admission."""
    tag = source["id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag) or source["provider"] != "roboflow":
        raise ValueError("Select a valid Roboflow source for screening diagnosis.")
    cache = work / "public_cache" / tag / "yolo"
    if not cache.is_dir():
        raise FileNotFoundError(f"No cached extraction for {tag}. Reuse the Colab intake that produced the drafts.")
    _, names = roboflow_layout(cache)
    mapping = match_source_mapping(source["mapping"], names.values())
    evidence = {"export_class_names": list(names.values()), "configured_mapping": source["mapping"]}
    meta = dict(provider="roboflow", identity="roboflow:" + source.get("project", tag),
                owner="", version=source["version"], license=source["expected_license"],
                license_url=source["license_url"], attribution="", evidence=evidence, per_image=source.get("per_image", "no"))
    output = work / "public_review" / "screening_diagnostics" / tag
    records = acquire_draft(work, tag, meta, roboflow_candidates(cache), mapping,
                            limit=source.get("limit", 60), consider=source.get("consider"),
                            max_per_session=source.get("max_per_session"),
                            balance_source_labels=source.get("balance_source_labels", False), screening_dir=output)
    path = output / "screening.json"
    result = json.loads(path.read_text())
    historical = draft_directory(work, tag) / "records.json"
    if historical.is_file():
        ids = {item["original_source_id"] for item in json.loads(historical.read_text())}
        replay = {item["original_source_id"] for item in records}
        result["saved_draft_comparison"] = {"saved_count": len(ids), "matched": len(ids & replay),
                                            "only_saved": sorted(ids - replay), "only_replay": sorted(replay - ids)}
    write_json(path, result)
    return result


def diagnose_roboflow(work, source, extracted=None):
    """Measure why a cached YOLO export produced no drafts without rewriting it."""
    tag = source["id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag) or source["provider"] != "roboflow":
        raise ValueError("Select a valid Roboflow source for diagnosis.")
    cache = work / "public_cache" / tag
    if extracted is None:
        extracted = cache / "yolo"
        if not extracted.is_dir():
            archive = cache / "export.zip"
            if not archive.is_file():
                raise FileNotFoundError(f"No cached export for {tag}. Use the original Colab intake.")
            extracted = extract(archive, cache / "yolo")
    root, names = roboflow_layout(extracted)
    visible_before = {path.relative_to(extracted).as_posix()
                      for _, _, pairs, _ in split_pairs(root) for path, _ in pairs}
    effective = match_source_mapping(source["mapping"], names.values())
    rows = []
    raw = Counter()
    for item in roboflow_candidates(extracted):
        raw.update(name for name, *_ in item["boxes"])
        _, _, legacy = candidate_boxes(item, source["mapping"], source.get("per_image") == "yes", source.get("consider"))
        # Reproduce the old early bail-out when no exact mapped boxes existed.
        if item["id"] not in visible_before:
            legacy = "layout_not_visible_to_previous_adapter"
        elif not any(name in source["mapping"] for name, *_ in item["boxes"]):
            legacy = "no_exact_mapped_boxes"
        _, _, now = candidate_boxes(item, effective, source.get("per_image") == "yes", source.get("consider"))
        problem = ""
        try:
            image_info(item["path"])
        except (OSError, ValueError):
            problem = "invalid_image_or_dimensions"
        rows.append({"image": item["id"], "legacy_gate": legacy or problem or "eligible",
                     "current_gate": now or problem or "eligible", "image_error": problem,
                     "label_issues": "+".join(sorted({code for _, code in item["label_issues"]}))})
    out = work / "public_review" / f"{tag}-diagnostic.json"
    out.parent.mkdir(exist_ok=True)
    diagnosis = {"source": tag, "inspected_images": len(rows), "legacy_images_visible": len(visible_before),
                 "export_classes": names, "observed_raw_boxes": raw,
                 "legacy_outcomes": Counter(row["legacy_gate"] for row in rows),
                 "current_outcomes": Counter(row["current_gate"] for row in rows),
                 "configured_mapping": source["mapping"], "effective_mapping": effective}
    write_json(out, diagnosis)
    write_table(out.with_suffix(".csv"), ("image", "legacy_gate", "current_gate", "image_error", "label_issues"), rows)
    return diagnosis


def stage_custom(work, role, reviewer_receipt="", *, approve_all_test_annotations=False, admit=False, approved=None):
    """Stage a reviewed export or use the existing diagnostic and legacy test import."""
    if role in CUSTOM_ROLES and (role != "test" or (work / "custom_test" / "intake.csv").exists()):
        return stage_custom_bundles(work, [role], admit=admit, approved=approved)
    if role not in {"test", "diagnostic"}:
        raise ValueError("This helper stages only independent test and diagnostic files.")
    base = work / ("custom_test" if role == "test" else "phase8a_diagnostic")
    images = base / "images"
    if not images.is_dir():
        raise FileNotFoundError(f"Stage image originals under {images}")
    metadata = base / "session_products.csv"
    product_groups = {row["session"]: row["product_groups"] for row in table(metadata, ("session", "product_groups"))} if metadata.is_file() else {}
    rows = []
    for image in sorted(path for path in images.rglob("*") if path.is_file()
                        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
        image_info(image)
        relative = image.relative_to(images)
        stem = relative.stem
        if role == "test" and ("__" not in stem or not all(stem.split("__", 1))):
            raise ValueError(f"Use session__photo filenames for the independent test: {image.name}")
        session = stem.split("__", 1)[0]
        label = base / "labels" / relative.with_suffix(".txt")
        row = dict(id=keyed(role, relative.as_posix()), source="custom" if role == "test" else "phase8a",
                   role=role, image=image.relative_to(work).as_posix(), label="",
                   capture_session=f"custom:{session}", original_id=f"custom:{relative.with_suffix('').as_posix()}",
                   product_groups=product_groups.get(session, ""), lineage="original" if role == "test" else "unverified",
                   scene="", annotation_review="", rights_ref="")
        if role == "test":
            boxes = checked_boxes(label)
            row.update(label=label.relative_to(work).as_posix(), scene=box_scene(boxes),
                       annotation_review=reviewer_receipt.strip())
        rows.append(row)
    if not rows:
        raise ValueError(f"No eligible diagnostic images in {images}")
    write_table(base / "draft_inputs.csv", MANIFEST, rows)
    if role == "diagnostic":
        merge(work / "inputs.csv", MANIFEST, "id", rows)
    elif approve_all_test_annotations:
        if not reviewer_receipt.strip() or "custom" not in rights_register(work / "licenses.csv"):
            raise ValueError("Record the individual test review receipt and custom source rights before admission.")
        merge(work / "inputs.csv", MANIFEST, "id", rows)
    return len(rows)


def stage_custom_bundles(work, roles, *, admit=False, approved=None, baseline_spec=None):
    """Validate local exports and report cross-role grouping before appending their intake rows."""
    if not roles or len(set(roles)) != len(roles) or set(roles) - set(CUSTOM_ROLES):
        raise ValueError("Choose distinct custom roles from train, val and test.")
    staged = []
    for role in roles:
        base = f"custom_{role}"
        rows = table(work / base / "intake.csv", MANIFEST)
        if not rows:
            raise ValueError(f"No reviewed photos in {base}/intake.csv")
        for row in rows:
            origin = (row["source"], row["lineage"])
            if (row["role"] != role or origin not in {("custom", "original"), (EXTERNAL_SOURCE, EXTERNAL_LINEAGE)}
                    or not row["image"].startswith(f"{base}/images/") or not row["label"].startswith(f"{base}/labels/")
                    or not row["annotation_review"].startswith(CUSTOM_REVIEW_PREFIX)):
                raise ValueError(f"Expected an individually reviewed {role} export in {base}: {row['id']}")
        staged.extend(rows)

    manifest = work / "inputs.csv"
    existing = indexed(table(manifest, MANIFEST), "id") if manifest.exists() else {}
    pending = indexed(staged, "id")
    for row in staged:
        if row["id"] in existing and existing[row["id"]] != row:
            raise ValueError(f"Custom export conflicts with existing intake for {row['id']}")
    rights = rights_register(work / "licenses.csv")
    config = read_yaml(CONFIG)
    loaded = load_new_rows(work, (existing | pending).values(), rights)
    external_ids = {row["id"] for row in staged if row["source"] == EXTERNAL_SOURCE}
    if external_ids:
        if approved is None:
            raise ValueError("Restore approved V1 before external photo preflight and admission.")
        spec = baseline_spec if baseline_spec is not None else read_yaml(BASELINE)["dataset"]
        loaded = load_baseline(approved, rights, None, spec) + loaded
    indexed(loaded, "id")
    protected_matches = protected_external_matches(loaded, external_ids, config["near_threshold"])
    groups = group_rows(loaded, config["near_threshold"])
    issues, stats = [], {}
    for group in groups:
        selected = [row for row in group if row["id"] in pending]
        if not selected:
            continue
        roles_in_group = {row["role"] for row in group}
        hashes = Counter(row["sha256"] for row in group)
        exact = any(hashes[row["sha256"]] > 1 for row in selected)
        references = sorted({ref for row in selected for ref in protected_matches.get(row["id"], ())})
        if len(roles_in_group) > 1 or exact or references:
            issues.append(dict(group=selected[0]["group"], roles=sorted(roles_in_group),
                               ids=sorted(row["id"] for row in group), evidence=selected[0]["reasons"],
                               exact_duplicate=exact, protected_visual_matches=references))
    targets = config["collection_targets"]
    minimum = dict(train=targets["minority_training_groups"], val=targets["validation_groups_per_class"],
                   test=targets["test_groups_per_class"])
    for role in roles:
        selected = [row for row in loaded if row["id"] in pending and row["role"] == role]
        boxes = Counter(box[0] for row in selected for box in row["boxes"])
        class_groups = defaultdict(set)
        for row in selected:
            for box in row["boxes"]:
                class_groups[box[0]].add(row["group"])
        stats[role] = dict(images=len(selected), independent_groups=len({row["group"] for row in selected}),
                           class_boxes={name: boxes[i] for i, name in enumerate(CLASSES)},
                           class_groups={name: len(class_groups[i]) for i, name in enumerate(CLASSES)},
                           groups_per_class_goal=minimum[role],
                           below_goal=[name for i, name in enumerate(CLASSES) if len(class_groups[i]) < minimum[role]])
        if role == "test":
            stats[role]["image_goal"] = targets["independent_test"]
    added = len(pending.keys() - existing.keys()) if admit and not issues else 0
    scope = ("Custom exports grouped against approved V1 and current intake." if external_ids
             else "Custom exports grouped against current intake. Stage E checks approved V1 overlap and final coverage.")
    report = dict(custom_exports=stats, leakage_conflicts=issues, admitted_rows=added, scope=scope)
    report_path = work / ("custom_staging_" + "_".join(sorted(roles)) + ".json")
    if admit and not issues:
        merge(manifest, MANIFEST, "id", staged)
    write_json(report_path, report)
    if admit and issues:
        raise ValueError(f"Custom admission stopped on duplicate or cross-role overlap. See {report_path.name}.")
    return report


def register_custom_rights(work, values):
    record = {"source": "custom", "per_image": "no", **values}
    if set(record) != set(LICENSES):
        raise ValueError("Fill the source rights fields once for the custom collection.")
    register_photo_rights(work, record)


def register_external_rights(work, *, reviewer, reviewed_on):
    """Record approval of the per-image review policy, without granting rights to any individual photo."""
    register_photo_rights(work, dict(source=EXTERNAL_SOURCE, owner="Individual creators in photo receipts",
                                   version="external-photo-receipts-v2", license="Per-image CC0, PDM or CC BY",
                                   license_url="https://creativecommons.org/share-your-work/cclicenses/",
                                   attribution="See each image's source and attribution receipt",
                                   scope="private_training", per_image="yes", reviewed_by=reviewer.strip(),
                                   reviewed_on=reviewed_on,
                                   evidence="Each external image requires a publisher record and individual rights review."))


def register_photo_rights(work, record):
    pending = work / ".custom-rights.csv"
    write_table(pending, LICENSES, [record])
    try:
        rights_register(pending)
        merge(work / "licenses.csv", LICENSES, "source", [record])
    finally:
        pending.unlink(missing_ok=True)


def baseline_rights(work, approved, *, reviewed=None):
    """Draft source rows from the verified V1 receipt and accept only explicit source decisions."""
    source_csv = approved / "source_attribution.csv"
    source_fields = ("dataset", "source_url", "workspace", "version", "license", "license_evidence",
                     "attribution", "source_documents")
    rows = []
    for source in table(source_csv, source_fields):
        rows.append(dict(source=source["dataset"], owner=source["workspace"], version=source["version"],
                         license=source["license"], license_url="", attribution=source["attribution"],
                         scope="", per_image="no", reviewed_by="", reviewed_on="",
                         evidence=f"V1 source record: {source['source_url']} | {source['license_evidence']}",
                         source_url=source["source_url"], source_documents=source["source_documents"]))
    draft = work / "public_review" / "v1_draft_licenses.csv"
    write_table(draft, (*LICENSES, "source_url", "source_documents"), rows)
    if reviewed:
        proposals = {row["source"]: row for row in rows}
        accepted = []
        allowed = set(LICENSES) - {"source", "per_image"}
        for source, updates in reviewed.items():
            if source not in proposals or set(updates) - allowed or not updates.get("evidence"):
                raise ValueError(f"Reviewed evidence is required for V1 source {source}.")
            row = {key: proposals[source][key] for key in LICENSES}
            row.update(updates)
            row["evidence"] += f" | source record: {proposals[source]['source_url']}"
            accepted.append(row)
        pending = draft.with_name(".validate-v1-licenses.csv")
        write_table(pending, LICENSES, accepted)
        try:
            rights_register(pending)
            merge(work / "licenses.csv", LICENSES, "source", accepted)
        finally:
            pending.unlink(missing_ok=True)
    return draft
