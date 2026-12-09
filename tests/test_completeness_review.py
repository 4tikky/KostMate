import csv
import tempfile
import unittest
from pathlib import Path

from scripts.completeness_review import (
    MVP_CLASSES, coverage_report, held_serum_labels, inventory_groups, review_queue,
    save_decision, saved_decisions,
)
from scripts.preparation_groups import assign_groups


def sample(dataset, stem, split="train", label="serum"):
    name = f"{split}/images/{stem}.jpg"
    return dict(dataset=dataset, image=name, path=Path(name), split=split,
                sha256=name, dhash=None, mirror=None, boxes=[(label, .5, .5, .2, .2)])


class CompletenessTest(unittest.TestCase):
    def test_only_explicit_current_decisions_are_reused_and_cosmetic_serum_is_held(self):
        skincare = sample("skincare_detection", "video_17_frame_001")
        other = sample("skincare_detection", "video_17_frame_002", split="val")
        cosmetic = sample("cosmetic_products", "dropper1", label="Face serum")
        rows = [skincare, other, cosmetic]
        proposals = [
            dict(dataset="skincare_detection", original_class="serum", proposed_target="serum"),
            dict(dataset="cosmetic_products", original_class="Face serum", proposed_target="serum"),
        ]
        assign_groups(rows, {})
        held = held_serum_labels(proposals, [])
        self.assertEqual(skincare["group"], other["group"])
        self.assertEqual(inventory_groups(rows, proposals, held)[MVP_CLASSES.index("serum")]["groups"], 1)
        self.assertEqual(len(review_queue(rows, proposals, [other], [], held_labels=held)), 3)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "drive" / "decisions.csv"
            self.assertEqual(saved_decisions(ledger, rows, held), ({}, []))
            save_decision(ledger, skincare, "approve", held_labels=held)
            save_decision(ledger, cosmetic, "defer", held_labels=held)
            with self.assertRaisesRegex(ValueError, "serum"):
                save_decision(ledger, cosmetic, "approve", held_labels=held)
            saved, stale = saved_decisions(ledger, rows, held)
            self.assertFalse(stale)
            self.assertEqual(len(saved), 2)
            self.assertNotIn((other["dataset"], other["image"]), saved)
            self.assertEqual(saved[(skincare["dataset"], skincare["image"])]["classes"].split("|"), list(MVP_CLASSES))
            skincare["boxes"] = [("serum", .5, .5, .3, .3)]
            saved, stale = saved_decisions(ledger, rows, held)
            self.assertEqual(len(saved), 1)
            self.assertEqual(stale, [(skincare["dataset"], skincare["image"])])

    def test_video_assignments_and_missing_or_thin_coverage_are_reported(self):
        rows = [sample("skincare_detection", "capture001"), sample("skincare_detection", "capture007", "val"),
                sample("skincare_detection", "video_18_002", "val")]
        assign_groups(rows, {"video_assignments": {"skincare_detection": {
            rows[0]["image"]: "source-alpha", rows[1]["image"]: "source-alpha",
        }}})
        self.assertEqual(rows[0]["group"], rows[1]["group"])
        self.assertNotEqual(rows[1]["group"], rows[2]["group"])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with (run / "split_distribution.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["class_name", "split", "groups", "variant"])
                writer.writerow(["serum", "val", 2, "mvp"])
                writer.writerow(["serum", "test", 3, "mvp"])
            reports = {row["class_name"]: row for row in coverage_report(run, {"serum": 6})}
            self.assertEqual(reports["serum"]["insufficient_splits"], "val")
            self.assertEqual(reports["apple"]["insufficient_splits"], "val|test")
