"""Per-image MVP completeness review and persistent Colab decisions."""

import csv
import hashlib
import io
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from scripts.common import write_csv
from scripts.phase2b_review import COVERAGE_COLUMNS, contact_sheet, read_table

MVP_CLASSES = ("apple", "banana", "egg", "milk", "rice", "bread", "sunscreen",
               "moisturizer", "serum", "lipstick", "shampoo", "toothbrush")
FIELDS = (*COVERAGE_COLUMNS, "image_sha256", "annotation_sha256", "annotation_error")


def annotation_digest(row):
    payload = json.dumps(sorted(row["boxes"]), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def held_serum_labels(proposals, mapping_edits):
    """Hold serum-related cosmetic-source labels for a separate semantic review."""
    overrides = {(row["dataset"], row["original_class"]) for row in mapping_edits
                 if row.get("approved_target", "").strip().casefold() == "serum"}
    return {row["original_class"] for row in proposals if row["dataset"] == "cosmetic_products"
            and (re.search(r"serum", row["original_class"], re.I)
                 or row["proposed_target"] == "serum"
                 or (row["dataset"], row["original_class"]) in overrides)}


def serum_held(row, held_labels):
    return row["dataset"] == "cosmetic_products" and any(
        label in held_labels or re.search(r"serum", label, re.I) for label, *_ in row["boxes"])


def save_decision(ledger, row, decision, evidence="", *, held_labels=(), annotation_error=False, approved_scope=MVP_CLASSES):
    """Persist an explicit decision for one displayed image, preserving other entries."""
    if decision not in ("approve", "exclude", "defer"):
        raise ValueError("Choose approve, exclude, or defer.")
    if decision == "approve" and serum_held(row, held_labels):
        raise ValueError("Ambiguous cosmetic serum remains deferred.")
    key = row["dataset"], row["image"]
    records = {(item["dataset"], item["image"]): item for item in read_table(ledger if ledger.is_file() else None)}
    records[key] = dict(dataset=key[0], image=key[1], decision=decision,
                        classes="|".join(approved_scope) if decision == "approve" else "",
                        evidence=evidence.strip() or {
                            "approve": "Reviewer confirmed all MVP classes are labeled or absent in this image.",
                            "exclude": "Reviewer excluded this image in visual completeness review.",
                            "defer": "",
                        }[decision], image_sha256=row["sha256"], annotation_sha256=annotation_digest(row),
                        annotation_error="yes" if annotation_error else "")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".review-", dir=ledger.parent) as temp:
        pending = Path(temp) / "decisions.csv"
        write_csv(pending, FIELDS, [records[key] for key in sorted(records)])
        pending.replace(ledger)


def saved_decisions(ledger, rows, held_labels=(), *, approved_scope=()):
    """Read only decisions tied to the current image and original annotations."""
    by_image = {(row["dataset"], row["image"]): row for row in rows}
    valid, stale = {}, []
    for item in read_table(ledger if ledger.is_file() else None):
        key = item["dataset"], item["image"]
        row = by_image.get(key)
        if (row is None or item.get("image_sha256") != row["sha256"]
                or item.get("annotation_sha256") != annotation_digest(row)
                or (item["decision"] == "approve"
                    and not set(approved_scope) <= set(item.get("classes", "").split("|")))):
            stale.append(key)
        elif item["decision"] == "approve" and serum_held(row, held_labels):
            valid[key] = dict(item, decision="defer", classes="", evidence="")
        else:
            valid[key] = item
    return valid, stale


def review_queue(rows, proposals, template, index, source="", target="", *, held_labels=(), mapping_edits=()):
    """Prioritize the existing sample sheets, then let reviewers inspect the remaining images."""
    key = lambda row: (row["dataset"], row["image"])
    priority = {key(record) for record in [*template, *index] if record.get("image")}
    suggestions = {(item["dataset"], item["original_class"]): item["proposed_target"] for item in proposals}
    for item in mapping_edits:
        label = item["dataset"], item["original_class"]
        decision = item.get("decision", "").strip().casefold()
        if decision == "approve" and item.get("approved_target", "").strip():
            suggestions[label] = item["approved_target"].strip()
        elif decision == "reject":
            suggestions.pop(label, None)
    relevant = []
    for row in rows:
        proposed = {suggestions.get((row["dataset"], label)) for label, *_ in row["boxes"]}
        if source and row["dataset"] != source:
            continue
        if target and target not in proposed:
            continue
        if proposed.intersection(MVP_CLASSES) or serum_held(row, held_labels):
            relevant.append(row)
    ranked = sorted(relevant, key=lambda row: (row["augmented"], key(row) not in priority, key(row)))
    seen, representative, remaining = set(), [], []
    for row in ranked:
        if row["group"] in seen:
            remaining.append(row)
        else:
            seen.add(row["group"])
            representative.append(row)
    return representative + remaining


def show_review(rows, proposals, template, index, ledger, mapping_edits=(), *, plan=None,
                instructions_text="Approve only after checking all retained MVP classes are correctly labeled or absent.",
                approved_scope=MVP_CLASSES):
    """Render a batch browser with explicit decisions for each visible image."""
    import ipywidgets as widgets
    from IPython.display import display

    held = held_serum_labels(proposals, mapping_edits)
    source = widgets.Dropdown(options=[("", ""), *[(name, name) for name in sorted({r["dataset"] for r in rows})]],
                              description="Source")
    target = widgets.Dropdown(options=[("All MVP", ""), *((name, name) for name in MVP_CLASSES)], description="Class")
    state = widgets.Dropdown(options=["Unreviewed", "Deferred", "All"], description="Show")
    size = widgets.Dropdown(options=[4, 6, 8], value=4, description="Batch")
    previous, following, refresh = (widgets.Button(description=label)
                                    for label in ("Previous", "Next", "Refresh queue"))
    details = widgets.Label()
    status = widgets.Label()
    cards = widgets.VBox()
    page = 0
    saved_on_page = False

    def render(reset=False):
        nonlocal page, saved_on_page
        saved_on_page = False
        if reset:
            page = 0
        decisions, stale = saved_decisions(ledger, rows, held, approved_scope=approved_scope)
        queue = review_queue(rows, proposals, template, index, source.value, target.value,
                             held_labels=held, mapping_edits=mapping_edits)
        if plan is not None:
            planned = {(item["dataset"], item["image"]) for item in plan
                       if not target.value or item["class_name"] == target.value}
            queue = [r for r in queue if (r["dataset"], r["image"]) in planned]
        counts = Counter(decisions.get((r["dataset"], r["image"]), {}).get("decision", "pending")
                         for r in queue)
        if state.value == "Unreviewed":
            queue = [r for r in queue if (r["dataset"], r["image"]) not in decisions]
        elif state.value == "Deferred":
            queue = [r for r in queue if decisions.get((r["dataset"], r["image"]), {}).get("decision") == "defer"
                     or serum_held(r, held)]
        pages = max(1, (len(queue) + size.value - 1) // size.value)
        page = max(0, min(page, pages - 1))
        previous.disabled, following.disabled = page == 0, page + 1 >= pages
        details.value = (f"{len(queue)} matching · batch {page + 1}/{pages} · {counts['approve']} approved · "
                         f"{counts['exclude']} excluded · {counts['defer']} deferred · {len(stale)} stale")
        content = []
        for row in queue[page * size.value:(page + 1) * size.value]:
            buffer = io.BytesIO()
            contact_sheet([row], buffer, f"{row['dataset']} / {row['image']}", columns=1, tile_width=500,
                          tile_height=326)
            current = decisions.get((row["dataset"], row["image"]), {})
            note = widgets.Text(description="Note", value=current.get("evidence", ""))
            locked = serum_held(row, held)
            summary = widgets.Label(value="Ambiguous cosmetic serum · deferred" if locked else
                                    f"Saved: {current.get('decision', 'unreviewed')}")
            error = widgets.Checkbox(description="Annotation error found",
                                     value=current.get("annotation_error") == "yes")
            buttons = []
            for action in ("approve", "exclude", "defer"):
                button = widgets.Button(description=action.title(), disabled=locked and action == "approve")

                def record(_button, action=action, row=row, note=note, summary=summary, error=error):
                    nonlocal saved_on_page
                    try:
                        if action == "approve" and error.value:
                            raise ValueError("Exclude or defer an image with a known annotation error.")
                        save_decision(ledger, row, action, note.value, held_labels=held,
                                      annotation_error=error.value, approved_scope=approved_scope)
                    except (OSError, ValueError) as error:
                        status.value = f"Save failed: {error}"
                    else:
                        saved_on_page = True
                        summary.value = f"Saved: {action}"
                        status.value = f"Saved to Drive: {row['image']} · {action}"

                button.on_click(record)
                buttons.append(button)
            content.append(widgets.VBox([widgets.Image(value=buffer.getvalue(), format="png"),
                                         summary, note, error, widgets.HBox(buttons)]))
        cards.children = tuple(content)

    def advance(offset):
        nonlocal page
        if not (offset > 0 and saved_on_page and state.value in ("Unreviewed", "Deferred")):
            page += offset
        render()

    previous.on_click(lambda _: advance(-1))
    following.on_click(lambda _: advance(1))
    refresh.on_click(lambda _: render(True))
    for control in (source, target, state, size):
        control.observe(lambda _: render(True), names="value")
    instructions = widgets.Label(instructions_text)
    display(widgets.VBox([instructions, widgets.HBox([source, target, state, size]), details,
                          widgets.HBox([previous, following, refresh]), status, cards]))
    render()


def coverage_report(run, inventory_counts, minimum=3, *, label="reviewed"):
    """Report observed independent groups, including requested classes absent from the split."""
    with (run / "split_distribution.csv").open(newline="", encoding="utf-8") as stream:
        by_split = {(row["class_name"], row["split"]): int(row["groups"])
                    for row in csv.DictReader(stream) if row["variant"] == "mvp" and row["class_name"]}
    report = []
    for name in MVP_CLASSES:
        train, val, test = [by_split.get((name, split), 0) for split in ("train", "val", "test")]
        insufficient = [split for split, value in (("val", val), ("test", test)) if value < minimum]
        report.append(dict(class_name=name, proposed_non_augmented_groups=inventory_counts.get(name, 0),
                           **{f"{label}_train_groups": train, f"{label}_val_groups": val,
                              f"{label}_test_groups": test, f"{label}_groups": train + val + test},
                           minimum_groups_per_eval_split=minimum, insufficient_splits="|".join(insufficient)))
    write_csv(run / "mvp_coverage.csv", tuple(report[0]), report)
    return report


def load_video_assignments(path, rows):
    """Load a reviewed source-video CSV without requiring YAML or regex editing."""
    valid = {row["image"] for row in rows if row["dataset"] == "skincare_detection"}
    recorded = {}
    for row in read_table(path):
        image = row.get("image", "")
        video = row.get("source_video", "").strip()
        if not video:
            continue
        if image not in valid or image in recorded:
            raise ValueError(f"Unknown or duplicate skincare image in video decisions: {image}")
        recorded[image] = video
    return {"skincare_detection": recorded} if recorded else {}


def inventory_groups(rows, proposals, held_labels=()):
    """Count actual group assignments for the proposed 12-class inventory."""
    names = {(item["dataset"], item["original_class"]): item["proposed_target"] for item in proposals}
    groups = {name: set() for name in MVP_CLASSES}
    non_augmented = {name: set() for name in MVP_CLASSES}
    for row in rows:
        if serum_held(row, held_labels):
            continue
        for label, *_ in row["boxes"]:
            name = names.get((row["dataset"], label))
            if name in groups:
                groups[name].add(row["group"])
                if not row["augmented"]:
                    non_augmented[name].add(row["group"])
    return [dict(class_name=name, groups=len(groups[name]), non_augmented_groups=len(non_augmented[name]))
            for name in MVP_CLASSES]
