"""Policies and provenance for the trusted Phase 2B public-dataset path."""

import re
import shutil
from copy import deepcopy

from scripts.common import read_yaml, write_csv
from scripts.completeness_review import MVP_CLASSES, held_serum_labels, saved_decisions
from scripts.phase2b_review import apply_reviews, read_table
from scripts.prepare_dataset import digest
from scripts.restore_datasets import dataset_manifest

TRUSTED_MODE = "trusted_public_dataset"
TRUSTED_BASIS = "accepted_public_source_annotations"
POLICY_BASIS = "trusted_public_label_policy"


def trusted_config(base, proposals, rows, mapping_edits, image_ledger, *,
                   evaluation_ledger=None, stratum_edits=(), original_records=()):
    """Resolve exact labels and preserve negative review findings without creating approvals."""
    held = held_serum_labels(proposals, mapping_edits)
    reviewed = apply_reviews(base, proposals, rows, mapping_edits)
    trusted = deepcopy(reviewed)
    trusted.update(review_mode=TRUSTED_MODE, sampling_review=False, source_coverage={},
                   mvp_classes=list(MVP_CLASSES), custom_mvp_only=True)
    trusted.pop("accepted_strata", None)
    trusted["mappings"] = {}
    for item in proposals:
        source, label, target = item["dataset"], item["original_class"], item["proposed_target"]
        prior = reviewed.get("mappings", {}).get(source, {}).get(label, {})
        relation = prior.get("decision")
        target = prior.get("target", target) if relation == "include" else target
        # The cosmetic serum hold remains an exclusion even if an earlier CSV approved it.
        if source == "cosmetic_products" and (label in held or target == "serum"):
            choice = dict(decision="exclude", mapping_basis=POLICY_BASIS,
                          reason="ambiguous_cosmetic_serum")
        elif relation == "exclude":
            choice = prior
        elif target not in MVP_CLASSES:
            choice = dict(decision="exclude", mapping_basis=POLICY_BASIS,
                          reason="outside_requested_classes")
        elif relation == "include":
            choice = prior
        else:
            choice = dict(decision="include", target=target, mapping_basis=POLICY_BASIS,
                          reason="established_exact_or_alias_label")
        trusted["mappings"].setdefault(source, {})[label] = choice

    saved, stale = saved_decisions(image_ledger, rows)
    def negative_decisions(path):
        # Carry forward negative findings tied to the same source image even when
        # the earlier decision was recorded against a remapped annotation export.
        return {(item["dataset"], item["image"], item.get("image_sha256")): item
                for item in read_table(path if path and path.is_file() else None)
                if item.get("decision") == "exclude" or item.get("annotation_error") == "yes"}

    image_negatives = negative_decisions(image_ledger)
    eval_negatives = negative_decisions(evaluation_ledger)
    rejected_strata = {(item["dataset"], item["class_name"]) for item in stratum_edits
                       if item.get("decision") == "reject"}
    current = trusted.get("image_review", {})
    trusted["image_review"] = {}
    trusted["verified_originals"] = {}
    originals = {(item["dataset"], item["image"], item.get("sha256")): item for item in original_records
                 if item.get("sha256") and str(item.get("evidence", "")).strip()}
    mapping = trusted["mappings"]
    for row in rows:
        source, image, sha = row["dataset"], row["image"], row["sha256"]
        key = source, image
        if original := originals.get((source, image, sha)):
            trusted["verified_originals"].setdefault(source, {})[image] = dict(
                sha256=sha, evidence=original["evidence"])
        prior = current.get(source, {}).get(image, {})
        visual = image_negatives.get((source, image, sha), saved.get(key, {}))
        evaluation = eval_negatives.get((source, image, sha), {})
        held_scene = source == "cosmetic_products" and any(
            label in held or mapping[source][label].get("reason") == "ambiguous_cosmetic_serum"
            for label, *_ in row["boxes"])
        rejected = any((source, mapping[source][label].get("target")) in rejected_strata
                       for label, *_ in row["boxes"])
        if prior.get("exclude") or visual.get("decision") == "exclude" or visual.get("annotation_error") == "yes"                 or evaluation or held_scene or rejected:
            reason = ("previous_image_exclusion" if prior.get("exclude") else
                      "confirmed_annotation_error" if visual.get("annotation_error") == "yes" else
                      "previous_visual_exclusion" if visual.get("decision") == "exclude" else
                      "previous_evaluation_exclusion" if evaluation else
                      "ambiguous_cosmetic_serum" if held_scene else "previous_stratum_rejection")
            trusted["image_review"].setdefault(source, {})[image] = dict(
                exclude=True, reason=reason,
                evidence=prior.get("evidence") or visual.get("evidence") or evaluation.get("evidence") or "")
    return trusted, stale


def collect_attribution(cleaned, ids, source_config, drive_config=None):
    """Read source metadata and local export documentation without guessing licenses."""
    records = {item["id"]: dict(item) for item in read_yaml(source_config)["sources"]}
    if drive_config and drive_config.is_file():
        for update in read_yaml(drive_config).get("sources", []):
            record = records.get(update["id"])
            if record is None or (update.get("url") and update["url"].rstrip("/") != record["url"].rstrip("/")):
                continue
            for key in ("version", "license", "license_evidence", "attribution", "version_evidence"):
                if update.get(key):
                    record[key] = update[key]
    report, documents = [], []
    for source in ids:
        spec = records[source]
        manifest = dataset_manifest(cleaned / source)
        export = read_yaml(manifest)
        provenance = export.get("roboflow") or {}
        if not isinstance(provenance, dict):
            provenance = {}
        # Explicit export/metadata declarations are evidence, not an assumed license.
        license_name = spec.get("license") or provenance.get("license") or export.get("license")
        evidence = spec.get("license_evidence") or (
            "Phase 1 metadata" if spec.get("license") else "Phase 2A data.yaml" if license_name else "")
        paths = [path for path in sorted(manifest.parent.iterdir()) if path.is_file()
                 and path.name.lower().startswith(("readme", "license", "notice", "attribution"))]
        for path in paths:
            documents.append((source, path, digest(path)))
            if not license_name:
                match = re.search(r"^\s*(?:dataset\s+)?license\s*:\s*(\S[^\r\n]*)",
                                  path.read_text(encoding="utf-8", errors="replace"), re.I | re.M)
                if match:
                    license_name, evidence = match[1].strip(), f"Phase 2A export {path.name}"
        report.append(dict(dataset=source, source_url=spec["url"],
                           workspace=provenance.get("workspace", ""),
                           project=provenance.get("project", ""),
                           version=provenance.get("version") or spec.get("version", ""),
                           license=license_name or "unknown",
                           license_evidence=evidence,
                           attribution=spec.get("attribution") or provenance.get("attribution", ""),
                           source_documents="|".join(path.name for path in paths)))
    return report, documents


def export_provenance(candidate, report, documents):
    write_csv(candidate / "source_attribution.csv", tuple(report[0]), report)
    for source, path, checksum in documents:
        destination = candidate / "source_docs" / source / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        if digest(destination) != checksum:
            raise ValueError(f"Source license or attribution file changed: {path.name}")
    (candidate / "annotation_quality_limitations.md").write_text(
        "# Trusted public dataset limitations\n\n"
        "The supplied public annotations passed structural checks. Inclusion does not certify "
        "semantic accuracy or annotation completeness. Non-target labels are filtered, and "
        "unlabeled targets or misleading labels can remain in both training and evaluation. "
        "Previous exclusions and confirmed errors are retained.\n\n"
        "Exact duplicates and related image groups are isolated across splits. Known augmentation "
        "derivatives are withheld from evaluation. An export filename may not reveal all "
        "augmentation lineage or shared capture sessions. Inspect the grouping and coverage reports "
        "before interpreting scores. Keep the independent boarding-house evaluation set separate.\n\n"
        "License names come from available source metadata or exports. Unknown means no license "
        "was established from those records. Check the source terms before redistributing the dataset.\n",
        encoding="utf-8")
