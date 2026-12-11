"""Regression coverage for the Deteksi-only cached mapping revision."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image

from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.prepare_v2 import MANIFEST, table
from scripts.public_review import (BATCH_FIELDS, RIGHTS_FIELDS, acquire_draft, batches, draft_directory, read_draft,
                                   set_decisions, write_table)
from scripts.public_sources import extract, roboflow_candidates
from scripts.sunscreen_mapping import TAG, propose_sunscreens, retry_deteksi_sunscreen

NAMES = {
    0: "Skintific All Day Light Sunscreen Mist",
    1: "Wardah-UV-Shield-Active-Protection-Serum-SPF-50-PA",
    2: "Skin-Aqua-UV-Moisture-Milk",
    3: "Somethinc-Holyshield-Loose-Powder-SPF39",
    4: "NIVEA-Sun-Face-Serum-Oil-Control",
    5: "Mystery SPF Cream",
}


class SunscreenMappingTest(unittest.TestCase):
    def test_product_proposals_cover_every_label_without_keyword_admissions(self):
        rows = propose_sunscreens(NAMES)
        self.assertEqual([item["class_id"] for item in rows], list(NAMES))
        self.assertEqual([item["decision"] for item in rows], ["map", "map", "map", "exclude", "review", "review"])
        self.assertEqual({item["target"] for item in rows if item["target"]}, {"sunscreen"})
        example = {"brand": "NIVEA", "evidence": "Fixture verifies the primary sunscreen purpose"}
        confirmed = propose_sunscreens(NAMES, {NAMES[4]: example})
        self.assertEqual(confirmed[4]["target"], "sunscreen")
        with self.assertRaisesRegex(ValueError, "Only pending"):
            propose_sunscreens(NAMES, {NAMES[3]: example})
        with self.assertRaisesRegex(ValueError, "recorded packaging"):
            propose_sunscreens(NAMES, {NAMES[4]: {"brand": "NIVEA", "evidence": ""}})
        for label in ("Azarine-Hydrasoothe-Sunscreen-Gel-SPF45-PA", "Fac etology",
                      "Emina Sun Battle SPF 45 PA+++", "Somethinc Holyshield Glow Sunscreen Stick SPF 50 PA",
                      "Madame Gie Protect Me Spray Sunscreen Spray SPF 50 PA"):
            actual = propose_sunscreens({0: label})[0]
            self.assertEqual(actual["decision"], "review" if label == "Fac etology" else "map")

    @staticmethod
    def photo(path, seed):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGB", (64, 48), random.Random(seed).randbytes(64 * 48 * 3)).save(path)

    def test_retry_caps_candidates_reopens_target_review_and_preserves_unrelated_records(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            cache = work / "public_cache" / TAG
            cache.mkdir(parents=True)
            archive = cache / "export.zip"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("data.yaml", yaml.safe_dump({"names": NAMES}))
                for i in range(43):
                    source = work / "fixture.jpg"
                    self.photo(source, 210 + i)
                    cls = 0 if i < 2 else 1 if i < 39 else 2 if i == 39 else i - 37
                    zipped.write(source, f"train/images/photo-{i}.jpg")
                    zipped.writestr(f"train/labels/photo-{i}.txt", f"{cls} .5 .5 .4 .4\n")
            original_bytes = archive.read_bytes()
            extract(archive, cache / "yolo")
            meta = dict(provider="roboflow", identity="roboflow:deteksiskincare/skincare-detection",
                        owner="Fixture", version="3", license="CC BY 4.0", license_url="https://example.test/license",
                        attribution="fixture", per_image="no", evidence={"archive_sha256": digest(archive)})
            acquire_draft(work, TAG, meta, roboflow_candidates(cache / "yolo"), {NAMES[0]: "sunscreen"})
            other = work / "unchanged.jpg"
            self.photo(other, 810)
            acquire_draft(work, "unrelated", meta, [
                dict(id="sample", original="sample", session="sample", path=other, boxes=[("apple", .5, .5, .3, .3)],
                     lineage="unverified", flags=[])
            ], {"apple": "apple"})
            batches(work, [TAG, "unrelated"])
            set_decisions(work, batches_by_id={f"{TAG}--sunscreen": dict(decision="accept", notes="old sample"),
                                               "unrelated--apple": dict(decision="accept", notes="old apple sample")},
                          rights_by_id={tag: dict(decision="accept", scope="private_training", evidence="fixture rights")
                                        for tag in (TAG, "unrelated")},
                          reviewer="Fixture", reviewed_on="2026-12-11")
            previous_rights = (work / "public_review/draft_licenses.csv").read_bytes()
            before = {row["batch"]: row for row in table(work / "public_review/batches.csv", BATCH_FIELDS)}
            initial = draft_directory(work, TAG)
            protected = {p: p.read_bytes() for p in (initial / "records.json", initial / "source.json",
                         work / "public_drafts/unrelated/records.json", archive)}
            intake = work / "inputs.csv"
            row = {key: "" for key in MANIFEST}
            row.update(id="unchanged", source="unrelated", annotation_review="public_batch:fixture")
            write_table(intake, MANIFEST, [row])
            before_intake = intake.read_bytes()
            diagnostic = work / "public_review/screening_diagnostics" / TAG / "screening.json"
            diagnostic.parent.mkdir(parents=True)
            write_json(diagnostic, {"exported_class_names": ["wrong"]})
            with self.assertRaisesRegex(ValueError, "class IDs do not match"):
                retry_deteksi_sunscreen(work)
            self.assertEqual(draft_directory(work, TAG), initial)
            write_json(diagnostic, {"exported_class_names": list(NAMES.values())})
            result = retry_deteksi_sunscreen(work)
            self.assertEqual(result["prior_candidates"], 2)
            self.assertEqual(result["new_candidates"], 35)
            self.assertEqual(result["candidate_brand_counts"]["skin aqua"], 1)
            self.assertEqual(result["excluded_labels"], [NAMES[3]])
            self.assertEqual(result["pending_labels"], [NAMES[4], NAMES[5]])
            self.assertEqual([item["batch"] for item in result["affected_fingerprints"]], [f"{TAG}--sunscreen"])
            self.assertEqual(result["rights_decisions_changed"], [])
            self.assertEqual(intake.read_bytes(), before_intake)
            self.assertEqual(archive.read_bytes(), original_bytes)
            self.assertTrue(all(p.read_bytes() == data for p, data in protected.items()))
            after = {row["batch"]: row for row in table(work / "public_review/batches.csv", BATCH_FIELDS)}
            self.assertEqual(after["unrelated--apple"], before["unrelated--apple"])
            self.assertEqual(after[f"{TAG}--sunscreen"]["decision"], "pending")
            old_and_new_rights = (work / "public_review/draft_licenses.csv").read_bytes()
            self.assertEqual(set(old_and_new_rights.splitlines()), set(previous_rights.splitlines()))
            self.assertEqual({row["decision"] for row in table(work / "public_review/draft_licenses.csv", RIGHTS_FIELDS)},
                             {"accept"})
            revised = draft_directory(work, TAG)
            self.assertNotEqual(revised, initial)
            self.assertEqual(len(read_draft(revised)[1]), 35)
            self.assertEqual(len(json.loads((revised / "proposed_mapping.json").read_text())), len(NAMES))
            self.assertEqual(retry_deteksi_sunscreen(work)["affected_fingerprints"], [])


if __name__ == "__main__":
    unittest.main()
