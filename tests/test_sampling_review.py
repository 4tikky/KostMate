import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.completeness_review import save_decision
from scripts.phase2b_review import read_table
from scripts.prepare_dataset import approval_digest, digest, promote, select, validate_yolo, write_candidate
from scripts.sampling_review import (
    STRATUM_FIELDS, accepted_strata, atomic_table, evaluation_rows, sample_plan, seal_evaluation,
)


def fixture(i, source="demo"):
    return dict(dataset=source, image=f"train/images/photo{i}.png", sha256=f"hash{i}", split="train",
                group=f"group{i}", augmented=False, boxes=[("Apple", .5, .5, .25, .25)])


class SamplingReviewTest(unittest.TestCase):
    def test_sampling_is_reproducible_expands_and_requires_explicit_current_acceptance(self):
        rows = [fixture(i) for i in range(36)]
        props = [dict(dataset="demo", original_class="Apple", proposed_target="apple")]
        mappings = {("demo", "Apple"): ("include", "apple")}
        categories = {"apple": "food"}
        initial, _ = sample_plan(rows, props, mappings, categories, {})
        self.assertEqual(len(initial), 20)
        self.assertEqual(len({row["group"] for row in initial}), 20)
        self.assertEqual(initial, sample_plan(list(reversed(rows)), props, mappings, categories, {})[0])
        problems = {("demo", initial[0]["image"]): dict(decision="exclude", annotation_error="yes")}
        expanded, summary = sample_plan(rows, props, mappings, categories, problems)
        self.assertEqual(len(expanded), 24)
        self.assertEqual(summary[0]["errors"], 1)
        self.assertFalse(summary[0]["can_accept"])
        for row in expanded:
            problems.setdefault(("demo", row["image"]), dict(decision="approve"))
        _, summary = sample_plan(rows, props, mappings, categories, problems)
        self.assertTrue(summary[0]["can_accept"])
        with tempfile.TemporaryDirectory() as temp:
            ledger = Path(temp) / "strata.csv"
            self.assertEqual(accepted_strata(ledger, summary), {})
            atomic_table(ledger, STRATUM_FIELDS, [dict(
                dataset="demo", class_name="apple", decision="accept", evidence="reviewed fixture risk",
                assessment_sha256=summary[0]["assessment_sha256"])])
            self.assertIn("apple", accepted_strata(ledger, summary)["demo"])
            rows[0]["group"] = "regrouped"
            _, changed = sample_plan(rows, props, mappings, categories, problems)
            self.assertEqual(accepted_strata(ledger, changed), {})

    def test_sampling_only_admits_low_risk_rows_with_accepted_strata(self):
        first, second, third = [fixture(i) for i in range(3)]
        second["boxes"].append(("Sunscreen", .7, .7, .2, .2))
        config = dict(candidates={"food": ["apple"], "beauty": ["sunscreen"]}, sampling_review=True,
                      accepted_strata={"demo": {name: dict(evidence="fixture only", assessment_sha256="fixture")
                                               for name in ("apple", "sunscreen")}},
                      image_review={"demo": {third["image"]: {"classes": []}}})
        mapping = {("demo", "Apple"): ("include", "apple"), ("demo", "Sunscreen"): ("include", "sunscreen")}
        selected, excluded = select([first, second, third], mapping, {"apple", "sunscreen"}, config)
        self.assertEqual([row["image"] for row in selected], [first["image"]])
        self.assertEqual(selected[0]["inclusion_basis"], "sampling_based_acceptance")
        self.assertEqual(len(excluded), 2)

    def test_promotion_requires_evaluation_seal_and_only_keeps_individually_reviewed_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root / "candidate"
            previews = root / "previews"
            previews.mkdir()
            rows = []
            for i in range(20):
                row = fixture(i)
                photo = root / f"photo{i}.png"
                Image.new("RGB", (30, 20), (i * 10, 30, 40)).save(photo)
                row.update(path=photo, sha256=digest(photo), mapped=[("apple", .5, .5, .25, .25)],
                           inclusion_basis="sampling_based_acceptance", train_only=i == 19)
                rows.append(row)
            _, records = write_candidate(candidate, rows, 26, "mvp", previews, [])
            (candidate / "review_config.yaml").write_text("sampling_review: true\n")
            self.assertEqual(next(r["split"] for r in records if r["group"] == "group19"), "train")
            with self.assertRaisesRegex(ValueError, "seal"):
                approval_digest(candidate)
            ledger = root / "eval.csv"
            sealed = root / "sealed"
            eval_rows = evaluation_rows(candidate, [r for r in records if r["split"] != "train"])
            with self.assertRaisesRegex(ValueError, "both val and test"):
                seal_evaluation(candidate, sealed, ledger)
            for split in ("val", "test"):
                row = next(r for r in eval_rows if r["split"] == split)
                save_decision(ledger, row, "approve", approved_scope=("apple",))
            seal_evaluation(candidate, sealed, ledger)
            kept = validate_yolo(sealed)
            self.assertEqual(sum(r["split"] != "train" for r in kept), 2)
            self.assertTrue(all(r["inclusion_basis"] == "individually_verified_evaluation"
                                for r in kept if r["split"] != "train"))
            self.assertTrue(read_table(sealed / "withheld_evaluation.csv"))
            token = approval_digest(sealed)
            promote(sealed, root / "final", token)
            receipt = sealed / "evaluation_reviews.csv"
            receipt.write_text(receipt.read_text().replace("approve", "defer"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                approval_digest(sealed)
