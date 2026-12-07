import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.phase2b_review import apply_reviews, make_review_materials, propose_mappings, provisional_stats
from scripts.preparation_groups import assign_groups
from scripts.prepare_dataset import PreparationCache, mapping_catalog, select


class Phase2bReviewTest(unittest.TestCase):
    def test_proposals_generate_statistics_without_approval_or_candidate_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            photo = folder / "photo.png"
            Image.new("RGB", (30, 20)).save(photo)
            records = [
                dict(dataset="demo", image=f"train/images/photo{i}.png", path=photo,
                     boxes=[("eggs", .5, .5, .5, .5), ("fork", .3, .4, .2, .2)],
                     sha256=f"hash{i}", split="train", dhash=None, mirror=None)
                for i in range(4)
            ]
            base = dict(candidates={"food": {"egg": 4, "cooking_oil": 2}},
                        mappings={}, source_coverage={}, image_review={}, seed=26,
                        moderate_group_cap=2, min_mvp_groups=2, min_mvp_eval_groups=2)
            policy = dict(aliases={"eggs": "egg", "oil": "cooking_oil"},
                          ambiguous_targets=["cooking_oil"])
            groups, _ = assign_groups(records, base)
            proposals = propose_mappings({"demo": {0: "eggs", 1: "fork", 2: "Oil"}},
                                         base, policy, folder)
            self.assertEqual([(row["original_class"], row["proposed_action"], row["proposed_target"])
                              for row in proposals],
                             [("eggs", "include", "egg"), ("fork", "exclude", ""),
                              ("Oil", "include", "cooking_oil")])
            self.assertTrue(all(not row["decision"] and not row["evidence"] for row in proposals))
            comparisons, _, shortlist = provisional_stats(records, proposals, base, policy, folder)
            self.assertEqual(shortlist, ["egg"])
            self.assertEqual([row["images"] for row in comparisons], [4, 2, 2])
            self.assertFalse((folder / "candidates").exists())
            self.assertFalse((folder / "data.yaml").exists())
            index = make_review_materials(records, groups, proposals, folder)
            self.assertTrue(index)
            self.assertTrue(all(not row["packaging_observed"] for row in index))
            with (folder / "completeness_review.csv").open(newline="") as stream:
                self.assertTrue(all(not row["decision"] for row in csv.DictReader(stream)))

            entries = [
                dict(dataset="demo", original_class="eggs", decision="approve", evidence="fixture"),
                dict(dataset="demo", original_class="fork", decision="reject", evidence="fixture"),
            ]
            with self.assertRaisesRegex(ValueError, "evidence"):
                apply_reviews(base, proposals, records, [dict(entries[0], evidence="")])
            reviewed = apply_reviews(base, proposals, records, entries, [
                dict(dataset="demo", image="", decision="approve", classes="egg", evidence="fixture"),
                dict(dataset="demo", image=records[0]["image"], decision="defer"),
            ])
            mappings, _ = mapping_catalog({"demo": {0: "eggs", 1: "fork", 2: "Oil"}}, reviewed,
                                          {"egg", "cooking_oil"})
            selected, excluded = select(records, mappings, {"egg"}, reviewed)
            self.assertEqual(len(selected), 3)
            self.assertEqual(excluded["demo", records[0]["image"]], "target_coverage_pending")
            self.assertEqual(base["mappings"], {})

    def test_plain_stem_collisions_do_not_force_a_group(self):
        paths = ("train/images/a/plain.png", "val/images/a/plain.jpg",
                 "train/images/b/plain_jpg.rf.aa.png", "val/images/b/plain_aug1_jpg.rf.bb.png")
        rows = [dict(dataset="demo", image=path, path=Path(path), sha256=f"hash{i}",
                     split=path.split("/")[0], dhash=None, mirror=None)
                for i, path in enumerate(paths)]
        groups, _ = assign_groups(rows, {})
        self.assertEqual(len(groups), 3)
        self.assertTrue(rows[0]["unmarked_name_collision"])
        self.assertNotEqual(rows[0]["group"], rows[1]["group"])
        self.assertEqual(rows[2]["group"], rows[3]["group"])
        self.assertTrue(rows[3]["augmented"])

    def test_cache_reuses_inventory_on_review_edits_and_invalidates_changed_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "demo"
            for folder in ("images", "labels"):
                (source / "train" / folder).mkdir(parents=True)
            (source / "data.yaml").write_text("names: [eggs]\n")
            Image.new("RGB", (16, 16)).save(source / "train/images/sample.png")
            label = source / "train/labels/sample.txt"
            label.write_text("0 .5 .5 .2 .2\n")
            cache = PreparationCache()
            import scripts.prepare_dataset as preparation

            with patch.object(preparation, "inventory", wraps=preparation.inventory) as scan:
                first = cache.load(root, ["demo"], {})
                second = cache.load(root, ["demo"], {"mappings": {"demo": {}}})
                self.assertIs(first[0], second[0])
                self.assertEqual(scan.call_count, 1)
                cache.load(root, ["demo"], {"near_threshold": 3})
                self.assertEqual(scan.call_count, 1)
                label.write_text("0 0.5 0.5 0.3 0.3\n")
                changed, *_ = cache.load(root, ["demo"], {"near_threshold": 3})
                self.assertEqual(scan.call_count, 2)
                self.assertEqual(changed[0]["boxes"][0][-1], .3)
