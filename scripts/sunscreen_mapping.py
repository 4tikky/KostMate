"""Correct only the Deteksi Skincare v3 draft using its cached export and Colab report."""

import json
import unicodedata
from collections import Counter

from scripts.common import ROOT
from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.prepare_v2 import inside, table
from scripts.public_review import (BATCH_FIELDS, RIGHTS_FIELDS, acquire_draft, batches, draft_directory,
                                   ensure_source_mutable, hash_json, read_draft, write_table)
from scripts.public_sources import extract, roboflow_candidates, roboflow_layout

TAG = "rf_sunscreen_deteksi_v3"
CATALOG = ROOT / "configs/deteksi_sunscreen_products.csv"
FIELDS = ("class_id", "exported_label", "reference_label", "brand", "decision", "target", "evidence")


def label_key(value):
    """Ignore export punctuation and casing while requiring a full product name match."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(char for char in normalized if char.isalnum())


def propose_sunscreens(names, confirmed=None):
    confirmed = confirmed or {}
    if set(confirmed) - set(names.values()):
        raise ValueError("Manual confirmations must use exact labels from the cached export.")
    catalog = {}
    for item in table(CATALOG, ("reference_label", "brand", "decision", "reason")):
        key = label_key(item["reference_label"])
        if key in catalog:
            raise ValueError("Conflicting Deteksi product aliases.")
        catalog[key] = item
    rows = []
    for class_id, exported_label in sorted(names.items()):
        key = label_key(exported_label)
        reference = catalog.get(key) or {}
        decision, reason = reference.get("decision", "review"), reference.get("reason", "No exact product alias. Review the visible packaging.")
        brand = reference.get("brand", "")
        if "powder" in key:
            decision = "exclude"
            reason = "Loose or setting powder is outside the sunscreen class even with an SPF claim."
        if exported_label in confirmed:
            if decision != "review":
                raise ValueError(f"Only pending product labels can receive manual confirmation: {exported_label}")
            entry = confirmed[exported_label]
            if set(entry) != {"brand", "evidence"} or not all(isinstance(v, str) and v.strip() for v in entry.values()):
                raise ValueError("Manual confirmation requires a brand and recorded packaging or manufacturer evidence.")
            brand, reason = entry["brand"].strip(), entry["evidence"].strip()
            decision = "map"
        rows.append(dict(class_id=class_id, exported_label=exported_label, reference_label=reference.get("reference_label", ""),
                         brand=brand, decision=decision, target="sunscreen" if decision == "map" else "", evidence=reason))
    return rows


def report_names(report):
    names = report["exported_class_names"]
    if isinstance(names, list):
        return dict(enumerate(names))
    if isinstance(names, dict):
        return {int(key): value for key, value in names.items()}
    raise ValueError("The sunscreen screening report has no exported class names.")


def review_state(path, fields, key):
    if not path.is_file():
        return {}
    return {row[key]: row for row in table(path, fields)}


def retry_deteksi_sunscreen(work, *, confirmed=None, sample_size=9):
    work = work.resolve()
    ensure_source_mutable(work, TAG)
    diagnostic = work / "public_review/screening_diagnostics" / TAG / "screening.json"
    original = draft_directory(work, TAG, initial=True)
    meta, previous_records = read_draft(original)
    archive = work / "public_cache" / TAG / "export.zip"
    checksum = digest(archive)
    if (meta["provider"] != "roboflow" or meta["identity"] != "roboflow:deteksiskincare/skincare-detection"
            or str(meta["version"]) != "3" or meta["per_image"] != "no"
            or checksum != meta["evidence"].get("archive_sha256")):
        raise ValueError("Retry requires the original Deteksi Skincare v3 ZIP and its unchanged source metadata.")
    dataset = extract(archive, archive.parent / "yolo")
    _, names = roboflow_layout(dataset)
    report = json.loads(diagnostic.read_text(encoding="utf-8"))
    if report_names(report) != names:
        raise ValueError("The B2b report class IDs do not match the cached data.yaml. Rerun B2b on this intake.")
    proposals = propose_sunscreens(names, confirmed)
    mapping = {row["exported_label"]: row["target"] for row in proposals if row["target"]}
    brands = {row["exported_label"]: row["brand"].casefold() for row in proposals if row["target"]}
    review = work / "public_review"
    output = review / "deteksi_mapping_retry"
    write_table(output / "proposed_mapping.csv", FIELDS, proposals)
    # A revision key binds exact exported labels, approvals, archive and selection policy.
    revision = hash_json({"archive": checksum, "proposals": proposals, "cap": 35,
                          "max_per_session": 3, "strategy": "brand_then_product_v1"})
    revised = original / "revisions" / revision
    if (revised / "records.json").is_file():
        revision_meta, records = read_draft(revised)
        if revision_meta != meta or any(digest(inside(work, item["row"]["image"])) != item["sha256"]
                                       or digest(inside(work, item["row"]["label"])) != item["label_sha256"]
                                       for item in records):
            raise ValueError("Revised Deteksi draft differs from its saved evidence.")
    else:
        records = acquire_draft(work, TAG, meta, roboflow_candidates(dataset), mapping, limit=35, max_per_session=3,
                                balance_source_labels=True, label_brands=brands, revision=revision)

    before = review_state(review / "batches.csv", BATCH_FIELDS, "batch")
    before_rights = review_state(review / "draft_licenses.csv", RIGHTS_FIELDS, "source")
    pending = original / ".active_revision.pending"
    write_json(pending, {"revision": revision})
    pending.replace(original / "active_revision.json")
    summaries = batches(work, [TAG], sample_size)
    after = review_state(review / "batches.csv", BATCH_FIELDS, "batch")
    after_rights = review_state(review / "draft_licenses.csv", RIGHTS_FIELDS, "source")
    affected = [
        {"batch": tag, "previous": before.get(tag, {}).get("fingerprint"),
         "current": after.get(tag, {}).get("fingerprint"), "decision": after.get(tag, {}).get("decision")}
        for tag in sorted(before.keys() | after.keys())
        if before.get(tag, {}).get("fingerprint") != after.get(tag, {}).get("fingerprint")
    ]
    result = {
        "source": TAG, "archive_sha256": checksum, "draft_revision": revision,
        "prior_candidates": len(previous_records), "new_candidates": len(records), "candidate_cap": 35,
        "effective_mapping": mapping,
        "excluded_labels": [row["exported_label"] for row in proposals if row["decision"] == "exclude"],
        "pending_labels": [row["exported_label"] for row in proposals if row["decision"] == "review"],
        "candidate_brand_counts": dict(Counter(brand for item in records for brand in
                                     {brands[label] for label in item["source_labels"] if label in brands})),
        "affected_fingerprints": affected,
        "rights_decisions_changed": [tag for tag in before_rights
                                     if before_rights[tag] != after_rights.get(tag)],
        "review_sources": sorted({row["source"] for row in summaries}),
    }
    write_json(revised / "proposed_mapping.json", proposals)
    write_json(output / "retry_summary.json", result)
    return result
