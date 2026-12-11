"""Prepare a private YOLO26 V2 candidate plus a separately sealed external test set."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from scripts.common import ROOT, read_yaml, write_csv
from scripts.detect_duplicates import duplicate_groups, mirrored_hash, signatures_from_pixels
from scripts.external_provenance import EXTERNAL_LINEAGE, EXTERNAL_SOURCE, PHOTO_LINEAGES, check_provenance
from scripts.model_evaluation import annotate, normalized_to_xyxy
from scripts.model_training import verify_approved, write_json
from scripts.prepare_dataset import digest
from scripts.preparation_groups import lineage
from scripts.rights_quarantine import PINTEREST_QUARANTINE, quarantined_photos, require_clear_rights
from scripts.validate_annotations import validate
from scripts.verify_browser_model import CLASSES

NAMES = dict(enumerate(CLASSES))
CONFIG = ROOT / "configs/phase8b.yaml"
BASELINE = ROOT / "configs/phase3.yaml"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ROLES = {"development", "train", "val", "test", "diagnostic"}
LINEAGE = PHOTO_LINEAGES | {"known_augmented", "unverified"}
SCENES = {"single", "same_category", "mixed_category", "negative"}
CATEGORIES = dict(zip(CLASSES, ("pantry", "pantry", "pantry", "pantry", "beauty", "pantry", "beauty",
                                "pantry", "beauty", "essentials", "beauty", "essentials")))
MANIFEST = ("id", "source", "role", "image", "label", "capture_session", "original_id", "product_groups",
            "lineage", "scene", "annotation_review", "rights_ref")
LICENSES = ("source", "owner", "version", "license", "license_url", "attribution", "scope",
            "per_image", "reviewed_by", "reviewed_on", "evidence")
REVIEW = ("file", "sha256", "decision", "evidence")
PUBLIC_EXCLUSIONS_FILE = "public_training_exclusions.csv"
PUBLIC_EXCLUSIONS = ("id", "source", "role", "sha256", "reviewer", "reviewed_on", "reason")
REQUIRED_PUBLIC_EXCLUSION_IDS = {"rf_milk_v1-4d446e264a057d90dccb"}
SEAL_FIELDS = ("id", "source", "image", "label", "sha256", "label_sha256", "capture_session", "original_id",
               "product_groups", "lineage", "scene", "annotation_review", "rights_ref")


def table(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(columns).issubset(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path.name}: expected the unique columns {', '.join(columns)}")
        rows = []
        for number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}:{number}: inconsistent number of fields")
            rows.append({key: row[key].strip() for key in columns})
        return rows


def indexed(rows, key):
    result = {}
    for row in rows:
        if not row[key] or row[key] in result:
            raise ValueError(f"Missing or repeated {key}: {row[key]!r}")
        result[row[key]] = row
    return result


def rights_register(path):
    rights = indexed(table(path, LICENSES), "source")
    for source, row in rights.items():
        if (any(not value for value in row.values()) or row["scope"] not in {"private_training", "redistribution"}
                or row["per_image"] not in {"yes", "no"}
                or not row["license_url"].startswith(("https://", "internal:"))
                or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["reviewed_on"])
                or row["license"].lower() in {"unknown", "n/a", "pending", "unverified"}):
            raise ValueError(f"Missing or invalid verified rights for {source}")
    return rights


def inside(root, relative):
    path = Path(relative)
    if not relative or path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise ValueError(f"Use a safe relative input path: {relative!r}")
    result = (root / path).resolve(strict=True)
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError(f"Input escapes its source directory: {relative!r}")
    return result


def image_info(path):
    if path.suffix.lower() not in IMAGE_TYPES:
        raise ValueError(f"Unsupported input image format: {path.name}")
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Animated or multi-frame image not supported: {path.name}")
        aligned = ImageOps.exif_transpose(image)
        return digest(path), signatures_from_pixels(aligned), mirrored_hash(aligned), aligned.size


def checked_boxes(label):
    boxes, issues = validate(label, NAMES)
    if issues and not (issues == [(None, "empty_label")] and not label.read_text(encoding="utf-8-sig").strip()):
        raise ValueError(f"Invalid YOLO labels in {label.name}: {issues}")
    return boxes


def box_scene(boxes):
    if not boxes:
        return "negative"
    if len(boxes) == 1:
        return "single"
    return "mixed_category" if len({CATEGORIES[NAMES[box[0]]] for box in boxes}) > 1 else "same_category"


def verify_public_admission(root, row, receipts):
    reference, _, record_id = row["rights_ref"].partition("#")
    token = re.fullmatch(r"public_review/admission-([0-9a-f]{64})\.json", reference)
    if row["role"] != "train" or not token or record_id != row["id"]:
        raise ValueError(f"Sampled public admission must retain its receipt and use train only: {row['id']}")
    if reference not in receipts:
        contents = json.loads(inside(root, reference).read_text(encoding="utf-8"))
        if hashlib.sha256(deterministic_json(contents)).hexdigest() != token[1]:
            raise ValueError("Public acceptance receipt changed.")
        receipts[reference] = indexed(contents, "id")
    proof = receipts[reference].get(record_id) or {}
    if (proof.get("source") != row["source"] or proof.get("annotation_review") != row["annotation_review"]
            or proof.get("image_sha256") != row["sha256"] or proof.get("label_sha256") != row["label_sha256"]):
        raise ValueError(f"Public image or labels changed since review: {row['id']}")


CUSTOM_REVIEW_PREFIX = "custom_review:"
CUSTOM_REVIEW_BOUND = ("id", "role", "sha256", "label_sha256", "lineage", "capture_session", "original_id",
                       "product_groups", "rights_ref")


def has_custom_review(row):
    return (row["source"] == EXTERNAL_SOURCE or row["lineage"] == EXTERNAL_LINEAGE
            or row["annotation_review"].startswith(CUSTOM_REVIEW_PREFIX)
            or row["id"].startswith(("custom-train-", "custom-val-", "custom-test-")))


def verify_custom_review(root, row):
    reference = row["annotation_review"].removeprefix(CUSTOM_REVIEW_PREFIX)
    role = row["role"]
    external = row["source"] == EXTERNAL_SOURCE
    token = re.fullmatch(rf"custom_{re.escape(role)}/reviews/([0-9a-f]{{64}})\.json", reference)
    if (not row["annotation_review"].startswith(CUSTOM_REVIEW_PREFIX) or row["source"] not in {"custom", EXTERNAL_SOURCE}
            or role not in {"train", "val", "test"} or not token):
        raise ValueError(f"Invalid individual review reference for {row['id']}")
    path = inside(root, reference)
    record = json.loads(path.read_text(encoding="utf-8"))
    if (digest(path) != token[1] or any(record.get(key) != row[key] for key in CUSTOM_REVIEW_BOUND)
            or record.get("schema") != (2 if external else 1) or record.get("decision") != "reviewed_complete"
            or not record.get("reviewer", "").strip() or not row["rights_ref"].strip()
            or record.get("method") not in {"manual", "v1_assisted"}
            or (role == "test" and record["method"] != "manual")):
        raise ValueError(f"Individual review receipt or reviewed files changed for {row['id']}")
    date.fromisoformat(record["reviewed_on"])
    if external:
        evidence = record.get("external_provenance", {})
        row["source_lineage"] = check_provenance(evidence, row["sha256"])
        if row["lineage"] != EXTERNAL_LINEAGE or row["rights_ref"] != evidence["source_id"]:
            raise ValueError(f"External photo needs its per-image rights receipt: {row['id']}")
    elif row["lineage"] == EXTERNAL_LINEAGE:
        raise ValueError(f"External provenance cannot be recorded as a self-captured photo: {row['id']}")
    return reference


def public_exclusions(path):
    try:
        records = indexed(table(path, PUBLIC_EXCLUSIONS), "id")
    except FileNotFoundError:
        return {}
    for row in records.values():
        validate_public_exclusion(row)
    return records


def validate_public_exclusion(row):
    if (any(not value for value in row.values()) or row["role"] != "train"
            or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["reviewed_on"])):
        raise ValueError("Public training exclusions require an ID, source, train role, SHA-256, reviewer, date and reason.")
    date.fromisoformat(row["reviewed_on"])


def register_public_training_exclusion(root, *, image_id, source, reviewer, reviewed_on, reason):
    """Record a post-admission exclusion using the image and label bound to the intake receipt."""
    row = indexed(table(root / "inputs.csv", MANIFEST), "id").get(image_id)
    if (row is None or row["source"] != source or row["role"] != "train"
            or not row["annotation_review"].startswith("public_batch:")):
        raise ValueError(f"Expected an admitted public training row from {source}: {image_id}")
    row.update(sha256=digest(inside(root, row["image"])), label_sha256=digest(inside(root, row["label"])))
    verify_public_admission(root, row, {})
    record = dict(id=image_id, source=source, role="train", sha256=row["sha256"],
                  reviewer=reviewer.strip(), reviewed_on=reviewed_on.strip(), reason=reason.strip())
    validate_public_exclusion(record)
    path = root / PUBLIC_EXCLUSIONS_FILE
    records = public_exclusions(path)
    if image_id in records:
        if records[image_id] != record:
            raise ValueError(f"A different exclusion is already registered for {image_id}.")
        return record
    with tempfile.TemporaryDirectory(prefix=".public-exclusions-", dir=root) as temporary:
        pending = Path(temporary) / path.name
        write_csv(pending, PUBLIC_EXCLUSIONS, [*records.values(), record])
        pending.replace(path)
    return record


def apply_public_exclusions(rows, exclusions):
    intake = indexed(rows, "id")
    pending = (REQUIRED_PUBLIC_EXCLUSION_IDS & intake.keys()) - exclusions.keys()
    if pending:
        raise ValueError(f"Register the required public training exclusion before building: {', '.join(sorted(pending))}")
    by_hash = defaultdict(list)
    for record in exclusions.values():
        row = intake.get(record["id"])
        if (row is None or not row["annotation_review"].startswith("public_batch:")
                or any(row[key] != record[key] for key in ("source", "role", "sha256"))):
            raise ValueError(f"Public exclusion does not match its admitted intake row: {record['id']}")
        by_hash[record["sha256"]].append(record)
    audit = []
    for row in rows:
        if row["sha256"] not in by_hash:
            continue
        if row["role"] == "test":
            raise ValueError(f"Sealed test image matches a public training exclusion: {row['id']}")
        row["excluded"] = "public_training_exclusion"
        for record in by_hash[row["sha256"]]:
            audit.append(dict(record, matched_id=row["id"], matched_source=row["source"], matched_role=row["role"],
                              match="registered_id" if row["id"] == record["id"] else "exact_sha256"))
    return audit


def load_new(root, manifest_path, rights, only_test=False):
    return load_new_rows(root, table(manifest_path, MANIFEST), rights, only_test=only_test)


def load_new_rows(root, intake, rights, *, only_test=False):
    records = []
    receipts = {}
    manifest = indexed((dict(row) for row in intake), "id")
    for row in sorted(manifest.values(), key=lambda item: item["id"]):
        role = row["role"]
        if role not in ROLES or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", row["id"]):
            raise ValueError(f"Invalid acquisition role or ID for {row['id']}")
        if only_test and role != "test":
            continue
        if not row["source"] or not row["capture_session"] or not row["original_id"] or row["lineage"] not in LINEAGE:
            raise ValueError(f"Assign source, capture session and original lineage for {row['id']}")
        if role == "test" and row["source"] not in {"custom", EXTERNAL_SOURCE}:
            raise ValueError("Independent test images must come from reviewed self-captured or external photographs.")
        if role != "diagnostic":
            license_row = rights.get(row["source"])
            if license_row is None or (license_row["per_image"] == "yes" and not row["rights_ref"]):
                raise ValueError(f"Missing verified source or per-image rights for {row['id']}")
            if row["source"] == EXTERNAL_SOURCE and license_row["per_image"] != "yes":
                raise ValueError("External source must retain per-image rights evidence.")
            if row["scene"] not in SCENES or not row["annotation_review"]:
                raise ValueError(f"Document complete annotation review and scene type for {row['id']}")
            if role in {"test", "val"} and row["lineage"] not in PHOTO_LINEAGES:
                raise ValueError(f"Evaluation requires documented original photographs: {row['id']}")
        image = inside(root, row["image"])
        _, marked_augmented, _, _ = lineage({"path": image, "image": row["image"], "dataset": row["source"]}, {})
        if role != "diagnostic" and row["lineage"] in PHOTO_LINEAGES and marked_augmented:
            raise ValueError(f"Review augmentation evidence before declaring an original: {row['id']}")
        label = inside(root, row["label"]) if role != "diagnostic" else None
        exact, dhash, mirror, size = image_info(image)
        if role == "diagnostic" and (row["label"] or row["scene"]):
            raise ValueError(f"Keep diagnostic images outside the training annotation workflow: {row['id']}")
        boxes = checked_boxes(label) if label else []
        if label and box_scene(boxes) != row["scene"]:
            raise ValueError(f"Scene type conflicts with reviewed boxes for {row['id']}")
        row.update(path=image, label_path=label, boxes=boxes, sha256=exact, dhash=dhash, mirror=mirror, size=size,
                   label_sha256=digest(label) if label else "", dataset=row["source"],
                   split=role, baseline_group="", excluded="")
        if row["annotation_review"].startswith("public_batch:"):
            verify_public_admission(root, row, receipts)
        if has_custom_review(row):
            verify_custom_review(root, row)
        records.append(row)
    require_clear_rights(records, quarantined_photos(root / PINTEREST_QUARANTINE))
    return records


def load_baseline(approved, rights, review_path, spec):
    original, names = verify_approved(approved, spec)
    if names != NAMES:
        raise ValueError("V1 class order differs from the frozen V2 mapping.")
    reviews = indexed(table(review_path, REVIEW), "file") if review_path else {}
    rows = []
    for row in original:
        image = inside(approved, f"images/{row['split']}/{row['file']}")
        label = inside(approved, f"labels/{row['split']}/{Path(row['file']).with_suffix('.txt')}")
        exact, dhash, mirror, size = image_info(image)
        review = reviews.pop(row["file"], None)
        if review and (review["sha256"] != exact or review["decision"] not in {"exclude", "retain"} or not review["evidence"]):
            raise ValueError(f"Invalid or stale V1 review for {row['file']}")
        if exact != row["sha256"] or digest(label) != row["label_sha256"]:
            raise ValueError(f"Source changed after approval verification: {row['file']}")
        role = "train" if row["split"] == "train" else "legacy_eval"
        rights_row = rights.get(row["dataset"])
        # The baseline attribution was recorded by source. Per-image policies need new evidence.
        excluded = ("baseline_review_excluded: " + review["evidence"] if review and review["decision"] == "exclude"
                    else "baseline_source_rights_unverified" if not rights_row or rights_row["per_image"] != "no" else "")
        _, augmented_name, _, _ = lineage({"path": Path(row["source_image"]), "image": row["source_image"],
                                          "dataset": row["dataset"]}, {})
        status = ("known_augmented" if row["augmented"].lower() == "true" or augmented_name
                  else "original" if row["evaluation_lineage"] == "verified_original" else "unverified")
        boxes = checked_boxes(label)
        rows.append(dict(id="v1-" + Path(row["file"]).stem, role=role, split=role, source=row["dataset"],
                         v1_split=row["split"], v1_file=row["file"], source_split=row["source_split"],
                         v1_lineage=row["evaluation_lineage"],
                         dataset=row["dataset"], image="v1/" + row["source_image"], label="v1/" + label.name,
                         path=image, label_path=label, sha256=exact, label_sha256=row["label_sha256"],
                         baseline_group=row["group"], lineage=status, capture_session="", original_id="", product_groups="",
                         scene=box_scene(boxes), annotation_review=review["evidence"] if review else "phase2b_approved",
                         rights_ref="", boxes=boxes, dhash=dhash, mirror=mirror, size=size, excluded=excluded))
    if reviews:
        raise ValueError(f"V1 review contains unknown files: {', '.join(sorted(reviews)[:5])}")
    return rows


def deterministic_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def test_seal(records, rights):
    rows = [{key: row[key] for key in SEAL_FIELDS} for row in records if row["role"] == "test"]
    hashes = {row["sha256"] for row in rows}
    if not rows or len(hashes) != len(rows):
        raise ValueError("Seal a nonempty independent test set without exact duplicate images.")
    sources = {row["source"] for row in rows}
    schema = 2 if EXTERNAL_SOURCE in sources else 1
    source_rights = {source: rights[source] for source in sorted(sources)} if schema == 2 else rights["custom"]
    body = {"schema": schema, "names": list(CLASSES), "rights": source_rights, "records": sorted(rows, key=lambda row: row["id"])}
    return {**body, "sha256": hashlib.sha256(deterministic_json(body)).hexdigest()}


def protected_external_matches(rows, external_ids, threshold):
    """Identify exact and candidate visual matches between external photos and protected intake."""
    if not external_ids:
        return {}
    protected = {row["id"] for row in rows if row["source"] != EXTERNAL_SOURCE}
    matches = defaultdict(set)
    for item in duplicate_groups([dict(row, image=row["id"]) for row in rows], threshold):
        matches[item["group_id"]].add(item["image"])
    result = {}
    for group in matches.values():
        references = sorted(protected & group)
        if references:
            result.update({identifier: references for identifier in external_ids & group})
    return result


def group_rows(rows, threshold):
    """Union declared original, session, product and V1 groups with exact and mirrored dHash matches."""
    parents = list(range(len(rows)))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(a, b):
        a, b = sorted((root(a), root(b)))
        parents[b] = a

    known = {}
    evidence = defaultdict(set)
    for i, row in enumerate(rows):
        tokens = [("declared_session", row["capture_session"]), ("declared_original", row["original_id"]),
                  ("baseline_group", row["baseline_group"])]
        tokens.extend(("product_instance", key.strip()) for key in row["product_groups"].split(";"))
        tokens.extend(("external_source_lineage", key) for key in row.get("source_lineage", ()))
        if row["baseline_group"]:
            found, _, family, marked = lineage({"path": Path(row["image"]), "image": row["image"],
                                                "dataset": row["dataset"]}, {})
            tokens.extend(("v1_filename_session", (row["source"], key)) for _, key in found)
            if marked:
                tokens.append(("v1_filename_family", (row["source"], family)))
        for kind, key in tokens:
            if key:
                first = known.setdefault((kind, key), i)
                if first != i:
                    join(first, i)
                    evidence[i].add(kind)
    by_id = {row["id"]: i for i, row in enumerate(rows)}
    material = [dict(row, image=row["id"]) for row in rows]
    near = {}
    for item in duplicate_groups(material, threshold):
        i = by_id[item["image"]]
        join(near.setdefault(item["group_id"], i), i)
        evidence[i].update(item["match_types"].split("+"))
    result, reasons = defaultdict(list), defaultdict(set)
    for i, row in enumerate(rows):
        group = root(i)
        result[group].append(row)
        reasons[group].update(evidence[i])
    for group, members in result.items():
        token = "\n".join(sorted(row["id"] for row in members)).encode("utf-8")
        for row in members:
            row.update(group="g-" + hashlib.sha256(token).hexdigest()[:16],
                       reasons="+".join(sorted(reasons[group])))
    return result.values()


def assign(groups, config):
    """Protect fixed roles, then stratify reviewed new originals into development validation."""
    adaptive = []
    class_total, val_groups = Counter(), Counter()
    val_count = 0
    val_sources = Counter()
    for members in groups:
        all_roles = {row["role"] for row in members}
        if "test" in all_roles and all_roles != {"test"}:
            raise ValueError(f"Locked test group {members[0]['group']} overlaps roles: {sorted(all_roles)}")
        roles = {row["role"] for row in members if row["excluded"] != "public_training_exclusion"
                 or row["role"] in {"diagnostic", "legacy_eval"}}
        if {"train", "val"} <= roles and not roles & {"diagnostic", "legacy_eval"}:
            raise ValueError(f"Explicit train and validation overlap in group {members[0]['group']}")
        if "val" in roles and roles & {"diagnostic", "legacy_eval"}:
            raise ValueError(f"Explicit validation overlaps reserved images in group {members[0]['group']}")
        if roles & {"diagnostic", "legacy_eval"}:
            for row in members:
                if row["role"] in {"development", "train"} and row["excluded"] != "public_training_exclusion":
                    row["excluded"] = "overlaps_reserved_diagnostic_or_v1_eval"
            continue
        if roles == {"test"}:
            continue
        active = [row for row in members if not row["excluded"]]
        if not active:
            continue
        terms = {box[0] for row in active for box in row["boxes"]}
        eligible = [row for row in active if row["lineage"] in PHOTO_LINEAGES]
        if "val" in roles:
            if len(eligible) != len(active):
                raise ValueError(f"Fixed validation group has non-original rows: {active[0]['group']}")
            for row in active:
                row["split"] = "val"
            val_count += len(active)
            val_groups.update(terms)
            val_sources.update({row["source"] for row in active})
        elif "train" in roles or len(eligible) != len(active):
            for row in active:
                row["split"] = "train"
        else:
            adaptive.append((active, terms))
            class_total.update(terms)

    target = round(config["validation_fraction"] * (sum(len(m) for m, _ in adaptive) + val_count))
    order = lambda members: hashlib.sha256(f"{config['seed']}:{members[0]['group']}".encode()).digest()
    source_total = Counter(source for members, _ in adaptive for source in {row["source"] for row in members})
    adaptive.sort(key=lambda item: (min((class_total[c] for c in item[1]), default=float("inf")),
                                     min(source_total[row["source"]] for row in item[0]), order(item[0])))
    selected = Counter()
    for members, terms in adaptive:
        rare_coverage = any(class_total[c] > 1 and not val_groups[c] for c in terms)
        leaves_train = not any(selected[c] + 1 >= class_total[c] for c in terms if class_total[c])
        group_sources = {row["source"] for row in members}
        source_coverage = any(source_total[source] > 1 and not val_sources[source] for source in group_sources)
        take_validation = leaves_train and (rare_coverage or source_coverage or val_count < target)
        split = "val" if take_validation else "train"
        if take_validation:
            val_count += len(members)
            val_groups.update(terms)
            selected.update(terms)
            val_sources.update(group_sources)
        for row in members:
            row["split"] = split


def select_unique(rows):
    kept, seen, groups = [], {}, {}
    for row in sorted(rows, key=lambda item: (bool(item["baseline_group"]), item["id"])):
        if row["excluded"] or row["role"] in {"diagnostic", "legacy_eval"}:
            continue
        split = row["split"]
        group = row["group"]
        if split not in {"train", "val", "test"} or groups.setdefault(group, split) != split:
            raise ValueError(f"Cross-split or unset split for group {group}")
        previous = seen.get(row["sha256"])
        if previous:
            if sorted(previous["boxes"]) != sorted(row["boxes"]):
                raise ValueError(f"Exact image has conflicting reviewed annotations: {previous['id']} and {row['id']}")
            row["excluded"] = "exact_duplicate"
            continue
        seen[row["sha256"]] = row
        kept.append(row)
    return kept


OUTPUT_FIELDS = ("id", "file", "source", "role", "split", "group", "reasons", "baseline_group",
                 "image", "label", "sha256", "label_sha256", "capture_session", "original_id",
                 "product_groups", "lineage", "scene", "annotation_review", "rights_ref", "width", "height", "boxes")


def materialize(folder, rows):
    for split in sorted({row["split"] for row in rows}):
        for name in ("images", "labels"):
            (folder / name / split).mkdir(parents=True)
    for row in rows:
        split = row["split"]
        suffix = row["path"].suffix.lower()
        filename = row["id"] + suffix
        image = folder / "images" / split / filename
        label = folder / "labels" / split / Path(filename).with_suffix(".txt")
        shutil.copyfile(row["path"], image)
        shutil.copyfile(row["label_path"], label)
        if digest(image) != row["sha256"] or digest(label) != row["label_sha256"]:
            raise ValueError(f"Input changed while copying {row['id']}")
        row.update(file=filename, width=row["size"][0], height=row["size"][1])
    write_csv(folder / "dataset_manifest.csv", OUTPUT_FIELDS,
              [{**{key: row[key] for key in OUTPUT_FIELDS if key != "boxes"}, "boxes": len(row["boxes"])} for row in rows])


def coverage_summary(kept, config):
    by_split = defaultdict(list)
    group_counts = defaultdict(set)
    for row in kept:
        split = row["split"]
        by_split[split].append(row)
        for cls in {box[0] for box in row["boxes"]}:
            group_counts[split, cls].add(row["group"])
    targets = config["collection_targets"]
    coverage = {split: {name: len(group_counts[split, cls]) for cls, name in NAMES.items()}
                for split in ("train", "val", "test")}
    minimum = {"train": 1, "val": targets["validation_groups_per_class"], "test": targets["test_groups_per_class"]}
    gaps = {split: [name for name, count in terms.items() if count < minimum[split]] for split, terms in coverage.items()}
    test_below_goal = len(by_split["test"]) < targets["independent_test"]
    return {
        "images": {split: len(by_split[split]) for split in coverage},
        "groups": {split: len({row["group"] for row in by_split[split]}) for split in coverage},
        "class_groups": coverage, "coverage_gaps": gaps, "minimum_groups_per_class": minimum,
        "training_groups_below_collection_goal": [name for name, count in coverage["train"].items()
                                                  if count < targets["minority_training_groups"]],
        "training_collection_goal_per_class": targets["minority_training_groups"],
        "test_image_goal": targets["independent_test"], "test_below_image_goal": test_below_goal,
        "ready_for_experiment_review": not any(gaps.values()) and not test_below_goal,
    }


def report(folder, rows, kept, config, public_exclusion_audit, quarantine_count):
    source_groups = defaultdict(set)
    distribution, sources, scales, scenes = Counter(), Counter(), Counter(), Counter()
    for row in kept:
        split, source = row["split"], row["source"]
        sources[split, source, row["lineage"]] += 1
        scenes[split, row["scene"]] += 1
        for cls in {box[0] for box in row["boxes"]}:
            source_groups[split, source, NAMES[cls]].add(row["group"])
            distribution[split, source, NAMES[cls], "images"] += 1
        for cls, _, _, width, height in row["boxes"]:
            area = width * height
            scale = "small_lt_0.01" if area < .01 else "medium_lt_0.09" if area < .09 else "large_gte_0.09"
            scales[split, source, NAMES[cls], scale] += 1
            distribution[split, source, NAMES[cls], "boxes"] += 1

    def write_counts(name, fields, data):
        write_csv(folder / name, (*fields, "count"),
                  [{**dict(zip(fields, key)), "count": n} for key, n in sorted(data.items())])

    distribution.update({(*key, "groups"): len(groups) for key, groups in source_groups.items()})
    write_counts("distribution.csv", ("split", "source", "class", "unit"), distribution)
    write_counts("object_scale.csv", ("split", "source", "class", "scale"), scales)
    write_counts("sources_and_lineage.csv", ("split", "source", "lineage"), sources)
    write_counts("scenes.csv", ("split", "scene"), scenes)
    audit_fields = ("id", "source", "role", "sha256", "group", "reasons", "excluded")
    write_csv(folder / "exclusions.csv", audit_fields, [
        {field: row[field] if field != "excluded" else row[field] or row["role"] for field in audit_fields}
        for row in rows if row["excluded"] or row["role"] in {"diagnostic", "legacy_eval"}
    ])
    write_csv(folder / PUBLIC_EXCLUSIONS_FILE, (*PUBLIC_EXCLUSIONS, "matched_id", "matched_source", "matched_role", "match"),
              public_exclusion_audit)
    previews = folder / "previews"
    previews.mkdir()
    pictured = set()
    for row in kept:
        # Keep sealed test images out of routine report previews.
        stratum = row["split"], row["source"], row["scene"]
        if row["split"] == "test" or stratum in pictured:
            continue
        pictured.add(stratum)
        with Image.open(row["path"]) as photo:
            sample = ImageOps.exif_transpose(photo).convert("RGB")
        boxes = normalized_to_xyxy(row["boxes"], *sample.size)
        annotate(sample, [(box, NAMES[cls], "#51ffbf") for cls, box in boxes])
        sample.thumbnail((640, 640))
        sample.save(previews / (row["id"] + ".jpg"))

    summary = {
        **coverage_summary(kept, config),
        "custom_development_scenes": dict(Counter(row["scene"] for row in kept
                                                   if row["source"] == "custom" and row["split"] in {"train", "val"})),
        "external_development_scenes": dict(Counter(row["scene"] for row in kept
                                                     if row["source"] == EXTERNAL_SOURCE and row["split"] in {"train", "val"})),
        "public_training_exclusions": {
            "registered_images": sum(row["match"] == "registered_id" for row in public_exclusion_audit),
            "matched_rows": len({row["matched_id"] for row in public_exclusion_audit}),
        },
        "pinterest_quarantined": quarantine_count,
        "leakage_check": "Passed exact SHA, mirrored dHash candidate grouping and declared lineage checks on available inputs.",
        "limitations": "Unknown lineage, visual matches missed by dHash, and incomplete V1 annotations remain possible.",
    }
    write_json(folder / "summary.json", summary)
    return summary


def development_digest(folder):
    dataset = [digest(folder / name) for name in ("data.yaml", "dataset_manifest.csv", "licenses.csv")]
    dataset.extend(f"{p.name}:{digest(p)}" for p in sorted((folder / "public_review").glob("admission-*.json")))
    dataset.extend(f"{p.relative_to(folder).as_posix()}:{digest(p)}"
                   for p in sorted(folder.glob("custom_*/reviews/*.json")))
    for name in (PUBLIC_EXCLUSIONS_FILE, PINTEREST_QUARANTINE):
        ledger = folder / name
        if ledger.exists():
            dataset.append(f"{name}:{digest(ledger)}")
    return hashlib.sha256("|".join(dataset).encode("utf-8")).hexdigest()


def candidate_rows(baseline, new, exclusions, quarantine, config):
    rows = [dict(row) for row in (*baseline, *new)]
    require_clear_rights(rows, quarantine)
    exclusion_audit = apply_public_exclusions(rows, exclusions)
    external_ids = {row["id"] for row in rows if row["source"] == EXTERNAL_SOURCE and not row["excluded"]}
    overlaps = protected_external_matches(rows, external_ids, config["near_threshold"])
    if overlaps:
        first = min(overlaps)
        raise ValueError(f"External photo {first} overlaps protected input: {', '.join(overlaps[first])}")
    assign(group_rows(rows, config["near_threshold"]), config)
    return rows, select_unique(rows), exclusion_audit


def development_preflight(approved, root, *, review_path=None, config=None, baseline_spec=None):
    """Measure the same eligible groups as a build without writing a dataset or assuming a test seal."""
    config = config if config is not None else read_yaml(CONFIG)
    spec = baseline_spec if baseline_spec is not None else read_yaml(BASELINE)["dataset"]
    rights = rights_register(root / "licenses.csv")
    new = load_new(root, root / "inputs.csv", rights)
    require_diagnostics(new, config)
    baseline = load_baseline(approved, rights, review_path, spec)
    exclusions = public_exclusions(root / PUBLIC_EXCLUSIONS_FILE)
    quarantine = quarantined_photos(root / PINTEREST_QUARANTINE)
    public_only = [row for row in new if row["role"] == "diagnostic" or row["annotation_review"].startswith("public_batch:")]
    report = {"status": "coverage_only_test_seal_not_checked", "pinterest_quarantined": len(quarantine)}
    for scope, records in (("v1_and_admitted_public", public_only), ("all_current_eligible_intake", new)):
        _, kept, _ = candidate_rows(baseline, records, exclusions, quarantine, config)
        report[scope] = coverage_summary(kept, config)
    return report


def require_diagnostics(new, config):
    expected_count = config["expected_diagnostic_images"]
    diagnostic_count = len({row["sha256"] for row in new if row["role"] == "diagnostic"})
    if diagnostic_count < expected_count:
        raise ValueError(f"Stage at least {expected_count} unique previously inspected diagnostic images for "
                         f"exclusion checks. Found {diagnostic_count} distinct SHA-256 hashes.")


def build(approved, root, manifest_path, rights_path, lock_path, expected_lock, output,
          *, review_path=None, config=None, baseline_spec=None):
    config = config if config is not None else read_yaml(CONFIG)
    baseline_spec = baseline_spec if baseline_spec is not None else read_yaml(BASELINE)["dataset"]
    output = output.resolve()
    for original in (approved.resolve(), root.resolve()):
        if output.is_relative_to(original) or original.is_relative_to(output):
            raise ValueError("Choose a new output directory disjoint from all input directories.")
    if output.exists():
        raise FileExistsError(output)
    if not 0 < config["validation_fraction"] < 1 or not 0 <= config["near_threshold"] <= 10:
        raise ValueError("Invalid validation fraction or Hamming threshold.")
    rights = rights_register(rights_path)
    new = load_new(root, manifest_path, rights)
    require_diagnostics(new, config)
    seal = test_seal(new, rights)
    recorded = json.loads(lock_path.read_text(encoding="utf-8"))
    if recorded != seal or expected_lock != seal["sha256"]:
        raise ValueError("Locked test data, annotations, rights, metadata or expected SHA-256 changed.")
    baseline = load_baseline(approved, rights, review_path, baseline_spec)
    exclusions = public_exclusions(root / PUBLIC_EXCLUSIONS_FILE)
    quarantine = quarantined_photos(root / PINTEREST_QUARANTINE)
    rows, kept, public_exclusion_audit = candidate_rows(baseline, new, exclusions, quarantine, config)
    if not any(row["split"] == "train" for row in kept):
        raise ValueError("No usable, rights-verified training images remain.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v2-", dir=output.parent) as staging:
        candidate = Path(staging) / "candidate"
        training = candidate / "development"
        evaluation = candidate / "locked_evaluation"
        reports = candidate / "reports"
        for folder in (training, evaluation, reports):
            folder.mkdir(parents=True)
        develop_rows = [row for row in kept if row["split"] in {"train", "val"}]
        test_rows = [row for row in kept if row["split"] == "test"]
        materialize(training, develop_rows)
        materialize(evaluation, test_rows)
        public_receipts = {row["rights_ref"].partition("#")[0] for row in develop_rows
                           if row["annotation_review"].startswith("public_batch:")}
        for reference in sorted(public_receipts):
            target = training / reference
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(inside(root, reference), target)
        for folder, records in ((training, develop_rows), (evaluation, test_rows)):
            for row in records:
                if has_custom_review(row):
                    reference = verify_custom_review(root, row)
                    target = folder / reference
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(root / reference, target)
        if exclusions:
            write_csv(training / PUBLIC_EXCLUSIONS_FILE, PUBLIC_EXCLUSIONS, exclusions.values())
        if quarantine:
            write_json(training / PINTEREST_QUARANTINE, list(quarantine.values()))
        write_csv(training / "licenses.csv", LICENSES, [rights[source] for source in sorted({row["source"] for row in develop_rows})])
        manifest = {"train": "images/train", "val": "images/val", "names": dict(enumerate(CLASSES))}
        (training / "images/val").mkdir(exist_ok=True)
        (training / "data.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        write_json(evaluation / "test_seal.json", seal)
        summary = report(reports, rows, kept, config, public_exclusion_audit, len(quarantine))
        receipt = dict(baseline_dataset_sha256=baseline_spec["sha256"], development_sha256=development_digest(training),
                       test_sha256=expected_lock, config=config, review_ready=summary["ready_for_experiment_review"])
        write_json(candidate / "candidate.json", receipt)
        verify_bundle(candidate, expected_lock)
        candidate.rename(output)
    return receipt


def verify_bundle(candidate, expected_test):
    """Recheck the exported test bytes and manifests against the externally recorded seal."""
    development = candidate / "development"
    evaluation = candidate / "locked_evaluation"
    seal = json.loads((evaluation / "test_seal.json").read_text(encoding="utf-8"))
    receipt = json.loads((candidate / "candidate.json").read_text(encoding="utf-8"))
    actual = seal.pop("sha256")
    if actual != expected_test or actual != receipt["test_sha256"] or actual != hashlib.sha256(deterministic_json(seal)).hexdigest():
        raise ValueError("Exported test seal differs from the separately recorded SHA-256.")
    if development_digest(development) != receipt["development_sha256"]:
        raise ValueError("Development manifest or rights ledger changed.")
    exclusions = public_exclusions(development / PUBLIC_EXCLUSIONS_FILE)
    excluded_ids = exclusions.keys() | REQUIRED_PUBLIC_EXCLUSION_IDS
    excluded_hashes = {row["sha256"] for row in exclusions.values()}
    quarantine = quarantined_photos(development / PINTEREST_QUARANTINE)
    locked = indexed(seal["records"], "id")
    seen_groups, seen_hashes = {}, {}
    for folder, splits in ((development, {"train", "val"}), (evaluation, {"test"})):
        expected_files = set()
        rows = indexed(table(folder / "dataset_manifest.csv", OUTPUT_FIELDS), "id")
        require_clear_rights(rows.values(), quarantine)
        if folder == evaluation and set(rows) != set(locked):
            raise ValueError("Exported test manifest differs from the sealed set.")
        for row in rows.values():
            split, name = row["split"], row["file"]
            if row["id"] in excluded_ids or row["sha256"] in excluded_hashes:
                raise ValueError(f"Export contains a public training exclusion: {row['id']}")
            if split not in splits or Path(name).name != name:
                raise ValueError("Unexpected output file or split.")
            if split == "test" and any(row[key] != locked[row["id"]][key] for key in SEAL_FIELDS):
                raise ValueError(f"Sealed test row changed: {row['id']}")
            if has_custom_review(row):
                verify_custom_review(folder, row)
            if seen_groups.setdefault(row["group"], split) != split or seen_hashes.setdefault(row["sha256"], split) != split:
                raise ValueError("Exported dataset has cross-split group or image overlap.")
            for part, filename, checksum in (("images", name, row["sha256"]),
                    ("labels", Path(name).with_suffix(".txt").name, row["label_sha256"])):
                path = inside(folder, f"{part}/{split}/{filename}")
                if digest(path) != checksum:
                    raise ValueError(f"Exported file changed: {path.name}")
                expected_files.add(Path(part) / split / filename)
        emitted = {p.relative_to(folder) for part in ("images", "labels")
                   for p in (folder / part).rglob("*") if p.is_file()}
        if emitted != expected_files:
            raise ValueError("Unexpected files outside the exported manifests.")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("lock", help="Seal the reviewed original test set without exporting images.")
    prepare = commands.add_parser("build", help="Build private development and locked evaluation folders.")
    verify = commands.add_parser("verify", help="Verify an exported bundle against the retained test SHA-256.")
    verify.add_argument("candidate", type=Path)
    verify.add_argument("--test-sha256", required=True)
    for command in (lock, prepare):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--rights", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--approved", type=Path, required=True)
    prepare.add_argument("--lock", type=Path, required=True)
    prepare.add_argument("--test-sha256", required=True)
    prepare.add_argument("--v1-review", type=Path)
    prepare.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    if args.command == "lock":
        rights = rights_register(args.rights)
        seal = test_seal(load_new(args.root, args.manifest, rights, only_test=True), rights)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(seal, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(seal["sha256"])
    elif args.command == "verify":
        print(json.dumps(verify_bundle(args.candidate, args.test_sha256), indent=2))
    else:
        result = build(args.approved, args.root, args.manifest, args.rights, args.lock,
                       args.test_sha256, args.out, review_path=args.v1_review, config=read_yaml(args.config))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
