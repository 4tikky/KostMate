"""Risk-based review plans, stratified decisions, and an evaluation review seal."""

import hashlib
import json
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path


from scripts.common import read_yaml, write_csv
from scripts.completeness_review import MVP_CLASSES, annotation_digest, serum_held
from scripts.phase2b_review import read_table

STRATUM_FIELDS = ("dataset", "class_name", "decision", "evidence", "assessment_sha256")
EVALUATION_FIELDS = ("file", "sha256", "label_sha256", "decision", "evidence")
AMBIGUOUS_NAMES = ("serum", "dropper", "unknown", "other", "unlabeled")


def image_key(row):
    return row["dataset"], row["image"]


def risk_flags(row, targets, categories, held_labels=()):
    flags = []
    if serum_held(row, held_labels):
        flags.append("cosmetic_serum")
    if len({categories[name] for name in targets if name in categories}) > 1:
        flags.append("mixed_category")
    if any(any(token in label.casefold() for token in AMBIGUOUS_NAMES) for label, *_ in row["boxes"]):
        flags.append("ambiguous_label")
    if row.get("unmarked_name_collision"):
        flags.append("uncertain_lineage")
    return flags


def atomic_table(path, fields, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".review-", dir=path.parent) as temp:
        pending = Path(temp) / "review.csv"
        write_csv(pending, fields, records)
        pending.replace(path)


def sample_plan(rows, proposals, mappings, categories, decisions, seed=26, per_class=20, held_labels=(), scope=MVP_CLASSES, appearance_notes=()):
    """Build stable, group-diverse source/class samples and expand after adverse findings."""
    suggestions = {(r["dataset"], r["original_class"]): r["proposed_target"] for r in proposals}
    appearance = {image_key(row): (row.get("packaging_observed", ""), row.get("brand_observed", ""))
                  for row in appearance_notes if row.get("packaging_observed") or row.get("brand_observed")}
    strata = defaultdict(list)
    for row in rows:
        keys = [(row["dataset"], label) for label, *_ in row["boxes"]]
        terms = {(mappings[key][1] if mappings[key][0] == "include" else suggestions.get(key))
                 for key in keys if mappings[key][0] != "exclude"}
        flags = risk_flags(row, terms, categories, held_labels)
        if any(mappings[key][0] == "pending" for key in keys):
            flags.append("pending_semantics")
        for name in terms.intersection(categories, scope):
            strata[row["dataset"], name].append((row, bool(flags), tuple(flags)))
    source_counts = Counter(name for _, name in strata)
    plan, summaries = [], []
    for (source, name), members in sorted(strata.items()):
        rng = random.Random(f"{seed}:{source}:{name}")
        candidates = sorted(members, key=lambda item: image_key(item[0]))
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: item[0]["augmented"])
        representatives = {}
        for item in candidates:
            representatives.setdefault(item[0]["group"], item)
        pools = defaultdict(list)
        for item in representatives.values():
            row, high, _ = item
            areas = [w * h for _, _, _, w, h in row["boxes"]]
            size = "small" if min(areas) < .04 else "large" if max(areas) >= .25 else "medium"
            # Favor noted packaging/brands and varied silhouettes when the labels lack metadata.
            packaging, brand = appearance.get(image_key(row), ("", ""))
            silhouette = (row.get("dhash") or 0) >> 62 if not (packaging or brand) else 0
            pools[high, len(areas) > 1, size, packaging, brand, silhouette, row["augmented"]].append(item)
        ordered = []
        for augmented in (False, True):
            buckets = [pool for key, pool in sorted(pools.items()) if key[-1] == augmented]
            while any(buckets):
                for pool in buckets:
                    if pool:
                        ordered.append(pool.pop())
        desired = max(8, ceil(per_class / source_counts[name]))
        if any(high for _, high, _ in ordered):
            desired += 4
        chosen = ordered[:desired]
        while True:
            adverse = sum(decisions.get(image_key(row), {}).get("decision") in ("exclude", "defer")
                          or decisions.get(image_key(row), {}).get("annotation_error") == "yes"
                          for row, _, _ in chosen)
            expanded = ordered[:desired + min(12, 4 * adverse)]
            if len(expanded) <= len(chosen):
                break
            chosen = expanded
        counts = Counter()
        assessment = []
        for row, high, flags in chosen:
            key = image_key(row)
            decision = decisions.get(key, {})
            action = decision.get("decision", "pending")
            error = decision.get("annotation_error") == "yes"
            counts[action] += 1
            counts["errors"] += error
            counts["low_risk_sampled"] += not high
            counts["low_risk_reviewed"] += not high and action in ("approve", "exclude")
            counts["low_risk_approved"] += not high and action == "approve"
            counts["low_risk_errors"] += not high and error and action in ("approve", "exclude")
            plan.append(dict(dataset=source, class_name=name, image=key[1], group=row["group"],
                             risk="high" if high else "low", risk_flags="|".join(flags),
                             decision=action, annotation_error=error, augmented=row["augmented"]))
            assessment.append((key, row["sha256"], annotation_digest(row), action, error,
                               decision.get("evidence", ""), high))
        evaluated = counts["approve"] + counts["exclude"] + counts["defer"]
        low = counts["low_risk_reviewed"]
        # Bind acceptance to the exact eligible population, grouping, and observations.
        population = sorted((image_key(row), row["sha256"], annotation_digest(row), row["group"],
                             row["augmented"], high) for row, high, _ in members)
        fingerprint = hashlib.sha256(json.dumps([sorted(scope), assessment, population], sort_keys=True).encode()).hexdigest()
        summaries.append(dict(dataset=source, class_name=name, images=len(members),
                              groups=len(representatives), sampled=len(chosen), reviewed=evaluated,
                              pending=counts["pending"], deferred=counts["defer"], excluded=counts["exclude"],
                              errors=counts["errors"], error_rate=counts["errors"] / evaluated if evaluated else "",
                              low_risk_sampled=counts["low_risk_sampled"], low_risk_reviewed=low,
                              low_risk_approved=counts["low_risk_approved"],
                              low_risk_errors=counts["low_risk_errors"],
                              low_risk_error_rate=counts["low_risk_errors"] / low if low else "",
                              can_accept=counts["low_risk_approved"] > 0 and low == counts["low_risk_sampled"],
                              assessment_sha256=fingerprint))
    return plan, summaries


def accepted_strata(path, summaries):
    current = {(row["dataset"], row["class_name"]): row for row in summaries}
    accepted = defaultdict(dict)
    for item in read_table(path if path.is_file() else None):
        row = current.get((item["dataset"], item["class_name"]))
        if (row and row["can_accept"] and item["decision"] == "accept" and item["evidence"].strip()
                and row["assessment_sha256"] == item["assessment_sha256"]):
            accepted[item["dataset"]][item["class_name"]] = dict(
                evidence=item["evidence"], assessment_sha256=item["assessment_sha256"])
    return dict(accepted)


def show_strata(path, summaries):
    """Require an explicit, evidence-bound decision for selected source/class strata."""
    import ipywidgets as w
    from IPython.display import display

    available = {(row["dataset"], row["class_name"]): row for row in summaries}
    selection = w.SelectMultiple(options=[
        (f"{source} / {name} ({row['low_risk_reviewed']}/{row['low_risk_sampled']} low-risk reviewed)",
         (source, name)) for (source, name), row in available.items()
    ], description="Strata", rows=9, layout=w.Layout(width="850px"))
    evidence = w.Textarea(description="Evidence", placeholder="Findings, limitations, and why remaining risk is acceptable")
    accept, reject = w.Button(description="Accept for training"), w.Button(description="Reject")
    status = w.Label()

    def save(_, action):
        if not selection.value or not evidence.value.strip():
            status.value = "Select strata and enter the review evidence and remaining risk."
            return
        if action == "accept" and any(not available[key]["can_accept"] for key in selection.value):
            status.value = "Complete the low-risk sample and confirm at least one suitable example per accepted stratum."
            return
        entries = {(item["dataset"], item["class_name"]): item
                   for item in read_table(path if path.is_file() else None)}
        for key in selection.value:
            entries[key] = dict(dataset=key[0], class_name=key[1], decision=action, evidence=evidence.value.strip(),
                                assessment_sha256=available[key]["assessment_sha256"])
        atomic_table(path, STRATUM_FIELDS, entries.values())
        status.value = f"Saved {action} for {len(selection.value)} strata to Drive."

    accept.on_click(lambda button: save(button, "accept"))
    reject.on_click(lambda button: save(button, "reject"))
    display(w.VBox([selection, evidence, w.HBox([accept, reject]), status]))


def evaluation_rows(candidate, records):
    """Show the emitted labels, so approval follows the exact remapped annotations."""
    from scripts.validate_annotations import validate

    names = dict(enumerate(read_yaml(candidate / "data.yaml")["names"]))
    rows = []
    for item in records:
        split, name = item["split"], item["file"]
        label = candidate / "labels" / split / Path(name).with_suffix(".txt")
        boxes, problems = validate(label, names)
        if problems or not boxes:
            raise ValueError(f"Invalid candidate annotations: {name}")
        rows.append(dict(dataset=item["dataset"], image=item["source_image"], group=item["group"],
                         split=split, final_split=split, file=name, sha256=item["sha256"],
                         path=candidate / "images" / split / name, augmented=item["augmented"] == "True",
                         boxes=[(names[c], *coords) for c, *coords in boxes]))
    return rows


def verify_evaluation_seal(candidate):
    """Promotion refuses any evaluation member without a hash-bound individual review."""
    expected = {row["file"]: row for row in read_table(candidate / "dataset_manifest.csv")
                if row["split"] in ("val", "test")}
    receipt = candidate / "evaluation_reviews.csv"
    if not receipt.is_file():
        raise ValueError("Finish individual evaluation review and seal the candidate before promotion")
    seen = set()
    for row in read_table(receipt):
        name = row["file"]
        item = expected.get(name)
        if (not item or name in seen or row["decision"] != "approve" or not row["evidence"].strip()
                or item["inclusion_basis"] != "individually_verified_evaluation"
                or any(row[key] != item[key] for key in ("sha256", "label_sha256"))):
            raise ValueError("Evaluation review does not match the emitted candidate")
        seen.add(name)
    if seen != set(expected):
        raise ValueError("Every validation and test image needs an individual approval")


def seal_evaluation(candidate, output, ledger):
    """Make a separate candidate retaining only individually approved evaluation images."""
    from scripts.completeness_review import saved_decisions
    from scripts.prepare_dataset import MANIFEST, split_report, validate_yolo

    records = validate_yolo(candidate)
    evaluated = evaluation_rows(candidate, [row for row in records if row["split"] != "train"])
    classes = read_yaml(candidate / "data.yaml")["names"]
    reviewed, _ = saved_decisions(ledger, evaluated, approved_scope=classes)
    keep = {row["file"]: reviewed[image_key(row)] for row in evaluated
            if reviewed.get(image_key(row), {}).get("decision") == "approve"}
    retained = [dict(row) for row in records if row["split"] == "train" or row["file"] in keep]
    if output.exists() or output.resolve().is_relative_to(candidate.resolve()):
        raise ValueError("Choose a new sealed candidate directory")
    if {row["split"] for row in retained} != {"train", "val", "test"}:
        raise ValueError("Individually approve evaluation examples in both val and test before sealing")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=output.parent) as temp:
        folder = Path(temp) / "candidate"
        folder.mkdir()
        for name in ("data.yaml", "review_config.yaml"):
            shutil.copyfile(candidate / name, folder / name)
        receipts = []
        for row in retained:
            split, name = row["split"], row["file"]
            for relative in (Path("images") / split / name,
                             Path("labels") / split / Path(name).with_suffix(".txt")):
                (folder / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(candidate / relative, folder / relative)
            if name in keep:
                row["inclusion_basis"] = "individually_verified_evaluation"
                receipt = {key: row[key] for key in ("file", "sha256", "label_sha256")}
                receipts.append(dict(receipt, decision="approve", evidence=keep[name]["evidence"]))
        write_csv(folder / "dataset_manifest.csv", MANIFEST, retained)
        write_csv(folder / "evaluation_reviews.csv", EVALUATION_FIELDS, receipts)
        stats = evaluation_rows(folder, retained)
        for row in stats:
            row["mapped"] = row["boxes"]
        distribution = list(split_report(stats, "mvp"))
        write_csv(folder / "split_distribution.csv", tuple(distribution[0]), distribution)
        removed = [dict(file=row["file"], dataset=row["dataset"], image=row["image"],
                        split=row["split"], decision=reviewed.get(image_key(row), {}).get("decision", "pending"))
                   for row in evaluated if row["file"] not in keep]
        write_csv(folder / "withheld_evaluation.csv", ("file", "dataset", "image", "split", "decision"), removed)
        validate_yolo(folder)
        verify_evaluation_seal(folder)
        folder.rename(output)
    return output


def show_mapping(path, proposals, held_labels):
    """Batch confirmation of exact source labels with reviewer-supplied evidence."""
    import ipywidgets as w
    from IPython.display import display

    from scripts.phase2b_review import MAPPING_COLUMNS

    entries = {(p["dataset"], p["original_class"]): p for p in proposals}
    prior = {(r["dataset"], r["original_class"]): r for r in read_table(path if path.is_file() else None)}
    source = w.Dropdown(options=sorted({key[0] for key in entries}), description="Source")
    selection = w.SelectMultiple(description="Exact labels", rows=9, layout=w.Layout(width="900px"))
    note = w.Textarea(description="Evidence", placeholder="What you checked in the contact sheets")
    approve, exclude, defer = (w.Button(description=label) for label in ("Confirm", "Exclude unrelated", "Defer"))
    status = w.Label()

    def refresh(_=None):
        selection.options = [
            (f"{label} → {item['proposed_target'] or 'unrelated?'} · "
             f"{prior.get((dataset, label), {}).get('decision') or 'pending'} · {item['semantic_check']}",
             (dataset, label)) for (dataset, label), item in entries.items() if dataset == source.value
        ]

    def save(_, action):
        keys = tuple(selection.value)
        if not keys or (action != "defer" and not note.value.strip()):
            status.value = "Choose labels and enter evidence for approvals or exclusions."
            return
        if action != "defer" and any(source_name == "cosmetic_products" and label in held_labels
                                     for source_name, label in keys):
            status.value = "Ambiguous cosmetic serum must stay deferred."
            return
        if action == "approve" and any(not entries[key]["proposed_target"] for key in keys):
            status.value = "Use Exclude unrelated for unrelated labels, or defer them."
            return
        for key in keys:
            prior[key] = dict(entries[key], decision=action, approved_target="",
                              evidence=note.value.strip() if action != "defer" else "")
        atomic_table(path, MAPPING_COLUMNS, prior.values())
        status.value = f"Saved {len(keys)} mapping decisions to Drive."
        refresh()

    for button, action in ((approve, "approve"), (exclude, "reject"), (defer, "defer")):
        button.on_click(lambda button, action=action: save(button, action))
    source.observe(refresh, names="value")
    refresh()
    display(w.VBox([source, selection, note, w.HBox([approve, exclude, defer]), status]))
