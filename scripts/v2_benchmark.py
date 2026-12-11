"""Build a V2 training expansion against an audited, reserved V1 benchmark."""

import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from scripts.common import ROOT, read_yaml, write_csv
from scripts.model_training import write_json
from scripts.prepare_v2 import (BASELINE, CONFIG, LICENSES, MANIFEST, NAMES, OUTPUT_FIELDS, PUBLIC_EXCLUSIONS_FILE,
                                REQUIRED_PUBLIC_EXCLUSION_IDS,
                                apply_public_exclusions, coverage_summary, deterministic_json, development_digest,
                                digest, group_rows, indexed, inside, load_baseline, load_new_rows, materialize,
                                public_exclusions, require_diagnostics, rights_register, select_unique, table)
from scripts.rights_quarantine import PINTEREST_QUARANTINE, quarantined_photos, require_clear_rights

BENCHMARK_POLICY = ROOT / "configs/phase8b_benchmark.yaml"
MODE = "v1_benchmark_comparison"
AUDIT = ("id", "v1_file", "v1_split", "source", "source_split", "image", "sha256", "label_sha256", "baseline_group",
         "group", "reasons", "lineage", "v1_lineage", "license", "license_url", "rights_scope", "rights_evidence",
         "decision", "excluded")
AUDIT_FILES = ("summary.json", "v1_benchmark_audit.csv", "exclusions.csv", "class_coverage.csv")


def assign_benchmark(rows, policy, hidden_hashes):
    """Keep benchmark split tags fixed and protect all original evaluation groups, including withheld rows."""
    for members in rows:
        benchmark_splits = {row["v1_split"] for row in members if row.get("v1_split") in {"val", "test"}}
        diagnostic = any(row["role"] == "diagnostic" for row in members)
        for row in members:
            split = row.get("v1_split")
            if row["sha256"] in hidden_hashes and row["role"] != "diagnostic":
                row["excluded"] = row["excluded"] or "pinterest_unverified_usage_rights"
            if split in {"val", "test"}:
                row["role"] = row["split"] = split
                reasons = []
                if len(benchmark_splits) > 1:
                    reasons.append("protected_group_spans_v1_validation_and_test")
                if diagnostic:
                    reasons.append("protected_group_overlaps_diagnostic")
                if row["lineage"] == "known_augmented":
                    reasons.append("benchmark_known_augmentation")
                if row["lineage"] == "unverified" and not policy["allow_historical_unverified_lineage"]:
                    reasons.append("benchmark_lineage_unverified")
                row["excluded"] = " | ".join(filter(None, [row["excluded"], *reasons]))
            elif row["role"] == "train":
                if benchmark_splits:
                    row["excluded"] = row["excluded"] or "overlaps_protected_v1_benchmark_group"
                elif diagnostic:
                    row["excluded"] = row["excluded"] or "overlaps_reserved_diagnostic"


def exclude_conflicting_labels(rows):
    by_hash = defaultdict(list)
    for row in rows:
        if row["role"] != "diagnostic":
            by_hash[row["sha256"]].append(row)
    for matches in by_hash.values():
        if len({tuple(sorted(row["boxes"])) for row in matches}) > 1:
            for row in matches:
                row["excluded"] = " | ".join(filter(None, [row["excluded"], "exact_duplicate_conflicting_labels"]))


def audit_exports(folder, rows, kept, config, rights, public_audit, policy, quarantine, out_of_scope):
    summary = coverage_summary(kept, config)
    summary.update(mode=MODE, scope="Historical V1 benchmark, separate from future independent external evaluation",
                   v1_manifest_images=dict(Counter(row["v1_split"] for row in rows if "v1_split" in row)),
                   evaluation_lineage={split: dict(Counter(row["lineage"] for row in kept if row["split"] == split))
                                       for split in ("val", "test")},
                   excluded=dict(Counter(row["excluded"] for row in rows if row["excluded"])),
                   outside_benchmark_scope=out_of_scope, pinterest_quarantined=len(quarantine),
                   public_training_exclusions=public_audit, policy=policy)
    write_json(folder / "summary.json", summary)
    evaluations = []
    for row in rows:
        if row.get("v1_split") not in {"val", "test"}:
            continue
        license_row = rights.get(row["source"], {})
        evaluations.append(dict(row, license=license_row.get("license", ""), license_url=license_row.get("license_url", ""),
                                rights_scope=license_row.get("scope", ""), rights_evidence=license_row.get("evidence", ""),
                                decision="excluded" if row["excluded"] else "eligible_historical_unverified_lineage"
                                if row["lineage"] == "unverified" else "eligible"))
    write_csv(folder / "v1_benchmark_audit.csv", AUDIT, [{key: row[key] for key in AUDIT} for row in evaluations])
    box_counts, image_counts = Counter(), Counter()
    for row in kept:
        box_counts.update((row["split"], box[0]) for box in row["boxes"])
        image_counts.update({(row["split"], box[0]) for box in row["boxes"]})
    write_csv(folder / "class_coverage.csv", ("split", "class", "images", "boxes", "groups"), [
        {"split": split, "class": name, "images": image_counts[split, cls], "boxes": box_counts[split, cls],
         "groups": summary["class_groups"][split][name]}
        for split in ("train", "val", "test") for cls, name in NAMES.items()
    ])
    fields = ("id", "source", "role", "sha256", "baseline_group", "group", "reasons", "excluded")
    write_csv(folder / "exclusions.csv", fields, [{key: (row[key] or "reserved_diagnostic") if key == "excluded" else row[key]
                                                   for key in fields} for row in rows
                                                  if row["excluded"] or row["role"] == "diagnostic"])
    return summary


def hashes(folder, names):
    return hashlib.sha256(deterministic_json({name: digest(folder / name) for name in names})).hexdigest()


def build_benchmark(approved, intake, output, *, policy=None, config=None, baseline_spec=None, review_path=None):
    """Audit and freeze a separate historical benchmark without opening the external test intake."""
    policy = read_yaml(BENCHMARK_POLICY) if policy is None else policy
    config = read_yaml(CONFIG) if config is None else config
    spec = read_yaml(BASELINE)["dataset"] if baseline_spec is None else baseline_spec
    if policy.get("mode") != MODE or type(policy.get("allow_historical_unverified_lineage")) is not bool:
        raise ValueError("State explicitly whether to retain historical unverified lineage under benchmark policy.")
    output = output.resolve()
    if output.exists() or any(output.is_relative_to(path.resolve()) or path.resolve().is_relative_to(output)
                              for path in (approved, intake)):
        raise ValueError("Choose a fresh output directory outside approved V1 and private intake.")
    rights = rights_register(intake / "licenses.csv")
    quarantine = quarantined_photos(intake / PINTEREST_QUARANTINE)
    hidden = {row["sha256"] for row in quarantine.values()}
    if len(hidden) < policy["expected_pinterest_hashes"]:
        raise ValueError("Register all Pinterest SHA-256 hashes in C1b before building this benchmark.")
    manifest = table(intake / "inputs.csv", MANIFEST)
    included = [row for row in manifest if row["role"] == "diagnostic" or row["annotation_review"].startswith("public_batch:")]
    new = load_new_rows(intake, included, rights)
    require_diagnostics(new, config)
    baseline = load_baseline(approved, rights, review_path, spec)
    rows = baseline + new
    exclusions = public_exclusions(intake / PUBLIC_EXCLUSIONS_FILE)
    public_audit = apply_public_exclusions(rows, exclusions)
    groups = group_rows(rows, config["near_threshold"])
    assign_benchmark(groups, policy, hidden)
    exclude_conflicting_labels(rows)
    kept = select_unique(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v2-benchmark-", dir=output.parent) as temporary:
        staged = Path(temporary) / "benchmark"
        development, holdout, reports = (staged / part for part in ("development", "benchmark_holdout", "reports"))
        for folder in (development, holdout, reports):
            folder.mkdir(parents=True)
        for folder, splits in ((development, {"train", "val"}), (holdout, {"test"})):
            selected = [row for row in kept if row["split"] in splits]
            materialize(folder, selected)
            write_csv(folder / "licenses.csv", LICENSES, [rights[source] for source in sorted({row["source"] for row in selected})])
        for reference in sorted({row["rights_ref"].partition("#")[0] for row in kept
                                 if row["annotation_review"].startswith("public_batch:")}):
            target = development / reference
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(inside(intake, reference), target)
        if exclusions:
            shutil.copyfile(intake / PUBLIC_EXCLUSIONS_FILE, development / PUBLIC_EXCLUSIONS_FILE)
        write_json(development / PINTEREST_QUARANTINE, list(quarantine.values()))
        (development / "data.yaml").write_text(yaml.safe_dump(dict(train="images/train", val="images/val", names=NAMES)))
        summary = audit_exports(reports, rows, kept, config, rights, public_audit, policy, quarantine,
                                dict(Counter(row["role"] for row in manifest if row not in included)))
        receipt = dict(mode=MODE, v1_approved_sha256=spec["sha256"], development_sha256=development_digest(development),
                       benchmark_holdout_sha256=hashes(holdout, ("dataset_manifest.csv", "licenses.csv")),
                       audit_sha256=hashes(reports, AUDIT_FILES),
                       benchmark_policy=policy, grouping_config=config, ready=summary["ready_for_experiment_review"])
        receipt["sha256"] = hashlib.sha256(deterministic_json(receipt)).hexdigest()
        write_json(staged / "benchmark.json", receipt)
        verify_benchmark(staged, receipt["sha256"], include_test=True)
        staged.rename(output)
    return receipt


def verify_benchmark(folder, expected, *, include_test=False, progress=None):
    receipt = json.loads((folder / "benchmark.json").read_text())
    actual = receipt.pop("sha256")
    if receipt["mode"] != MODE or actual != expected or hashlib.sha256(deterministic_json(receipt)).hexdigest() != actual:
        raise ValueError("Benchmark receipt does not match the pinned SHA-256.")
    dev, holdout, reports = (folder / part for part in ("development", "benchmark_holdout", "reports"))
    if progress:
        progress("Verifying frozen benchmark receipt, development manifest, rights and audit…")
    if development_digest(dev) != receipt["development_sha256"]:
        raise ValueError("Benchmark development data or its rights ledger changed.")
    if hashes(reports, AUDIT_FILES) != receipt["audit_sha256"]:
        raise ValueError("The benchmark audit changed.")
    if include_test and hashes(holdout, ("dataset_manifest.csv", "licenses.csv")) != receipt["benchmark_holdout_sha256"]:
        raise ValueError("The benchmark test manifest or rights ledger changed.")
    quarantine = quarantined_photos(dev / PINTEREST_QUARANTINE)
    excluded_hashes = {row["sha256"] for row in public_exclusions(dev / PUBLIC_EXCLUSIONS_FILE).values()}
    groups, exact = {}, set()
    for part, splits in [(dev, {"train", "val"}), *([(holdout, {"test"})] if include_test else [])]:
        rows = list(indexed(table(part / "dataset_manifest.csv", OUTPUT_FIELDS), "id").values())
        require_clear_rights(rows, quarantine)
        expected_files = set()
        for index, row in enumerate(rows, 1):
            split, filename = row["split"], row["file"]
            if (split not in splits or row["role"] != split or Path(filename).name != filename
                    or row["id"] in REQUIRED_PUBLIC_EXCLUSION_IDS or row["sha256"] in exact or row["sha256"] in excluded_hashes
                    or groups.setdefault(row["group"], split) != split):
                raise ValueError(f"Unexpected split, exclusion or duplicate in benchmark export: {row['id']}")
            exact.add(row["sha256"])
            for kind, name, checksum in (("images", filename, row["sha256"]),
                                        ("labels", Path(filename).with_suffix(".txt").name, row["label_sha256"])):
                relative = Path(kind) / split / name
                if digest(inside(part, relative.as_posix())) != checksum:
                    raise ValueError(f"Benchmark file changed: {relative}")
                expected_files.add(relative)
            if progress and (index % 250 == 0 or index == len(rows)):
                progress(f"Verified {index:,}/{len(rows):,} image and label pairs in {part.name}.")
        emitted = {path.relative_to(part) for kind in ("images", "labels") for path in (part / kind).rglob("*") if path.is_file()}
        if expected_files != emitted:
            raise ValueError("Benchmark export contains files outside its manifest.")
    return dict(receipt, sha256=actual)
