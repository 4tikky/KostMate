import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.completeness_review import MVP_CLASSES, save_decision
from scripts.phase2b_review import propose_mappings
from scripts.prepare_dataset import approval_digest, digest, mapping_catalog, promote, select, write_candidate
from scripts.trusted_public import collect_attribution, export_provenance, trusted_config


def fixture(source, i, label):
    return dict(dataset=source, image=f"train/images/image{i}.png", sha256=f"hash{i}",
                group=f"group{i}", split="train", augmented=False, boxes=[(label, .5, .5, .2, .2)])


class TrustedDatasetTest(unittest.TestCase):
    def test_trusted_maps_aliases_preserves_findings_and_holds_cosmetic_serum(self):
        rows = [fixture("food", 1, "eggs"), fixture("food", 2, "eggs"),
                fixture("skincare_detection", 3, "Serum"), fixture("cosmetic_products", 4, "Face Serum"),
                fixture("food", 5, "fork")]
        catalogs = {"food": {0: "eggs", 1: "fork"}, "skincare_detection": {0: "Serum"},
                    "cosmetic_products": {0: "Face Serum"}}
        base = dict(candidates={"food": {name: 0 for name in MVP_CLASSES}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proposals = propose_mappings(catalogs, base, {"aliases": {"eggs": "egg"}}, root)
            ledger = root / "review.csv"
            save_decision(ledger, rows[1], "defer", annotation_error=True)
            reviewed, _ = trusted_config(base, proposals, rows, [], ledger)
            mappings, mapping_report = mapping_catalog(catalogs, reviewed, set(MVP_CLASSES))
            selected, excluded = select(rows, mappings, set(MVP_CLASSES), reviewed)
            self.assertEqual([row["mapped"][0][0] for row in selected], ["egg", "serum"])
            self.assertTrue(all(row["inclusion_basis"] == "accepted_public_source_annotations"
                                for row in selected))
            self.assertEqual(excluded["food", rows[1]["image"]], "confirmed_annotation_error")
            self.assertEqual(excluded["cosmetic_products", rows[3]["image"]], "ambiguous_cosmetic_serum")
            self.assertTrue(all(not row["evidence"] for row in mapping_report))

    def test_trusted_digest_has_provenance_and_allows_promotion_without_manual_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "raw/food"
            (source / "train/images").mkdir(parents=True)
            (source / "data.yaml").write_text("names: [Apple]\n")
            (source / "README.dataset.txt").write_text("License: CC BY 4.0\n")
            config = root / "sources.yaml"
            config.write_text("sources: [{id: food, url: 'https://example.org/food'}]\n")
            report, docs = collect_attribution(root / "raw", ["food"], config)
            self.assertEqual(report[0]["license"], "CC BY 4.0")
            candidate, preview = root / "candidate", root / "preview"
            preview.mkdir()
            rows = []
            for i in range(20):
                row = fixture("food", i, "Apple")
                photo = source / "train/images" / f"image{i}.png"
                Image.new("RGB", (30, 20), (i * 10, 50, 90)).save(photo)
                row.update(path=photo, sha256=digest(photo), mapped=[("apple", .5, .5, .2, .2)],
                           inclusion_basis="accepted_public_source_annotations")
                rows.append(row)
            _, manifest = write_candidate(candidate, rows, 26, "mvp", preview, [])
            self.assertEqual({row["split"] for row in manifest}, {"train", "val", "test"})
            (candidate / "review_config.yaml").write_text(
                "review_mode: trusted_public_dataset\ncustom_mvp_only: true\nmvp_classes: [apple]\n")
            export_provenance(candidate, report, docs)
            token = approval_digest(candidate)
            (candidate / "source_docs/food/README.dataset.txt").write_text("Changed\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                promote(candidate, root / "final", token)
            promote(candidate, root / "final", approval_digest(candidate))
            self.assertFalse((root / "final/evaluation_reviews.csv").exists())
