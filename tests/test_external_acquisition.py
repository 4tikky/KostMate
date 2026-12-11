import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

from PIL import Image

from scripts.custom_annotation import AnnotationProject
from scripts.external_acquisition import (COMMONS_API, OPENVERSE_API, QUERIES, CatalogUnavailable, InvalidOriginal, PhotoSources,
                                          acquire_external, commons_record, package_selection, publisher_link,
                                          reject_candidates, screen_duplicates)
from scripts.external_provenance import license_from_url
from scripts.external_search import metadata_issue
from scripts.external_semantics import interpret
from scripts.prepare_v2 import CLASSES, MANIFEST, digest, image_info, table


def cat_page(identifier, name, author, path):
    return {"pageid": identifier, "title": "File:" + name,
            "imageinfo": [dict(descriptionurl=f"https://commons.wikimedia.org/wiki/File:{name}",
                               url=f"https://upload.wikimedia.org/wikipedia/commons/a/aa/{name}", mime="image/png",
                               size=path.stat().st_size, sha1=hashlib.sha1(path.read_bytes()).hexdigest(),
                               extmetadata={"Artist": {"value": f"<a>{author}</a>"},
                                            "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/4.0/"}})]}


class ExternalAcquisitionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.original = self.base / "photo.png"
        Image.frombytes("RGB", (256, 256), random.Random(21).randbytes(256 * 256 * 3)).save(self.original)
        self.page = cat_page(123, "egg.png", "Fixture Creator", self.original)

    def test_openverse_discovery_checks_licensed_commons_original(self):
        client = PhotoSources(contact="https://example.test")
        hit = {"foreign_landing_url": "https://commons.wikimedia.org/wiki/File:egg.png",
               "url": "https://elsewhere.example/thumbnail.png", "license": "wrong indexed license"}
        with patch.object(client, "json", side_effect=[{"results": [hit]}, {"query": {"pages": [self.page]}}]) as api:
            result = client.from_openverse(client.openverse("egg", 2)[0])
        self.assertEqual(api.call_args_list[0].args[0], OPENVERSE_API)
        self.assertEqual(api.call_args_list[1].args[0], COMMONS_API)
        self.assertEqual(result["license"], "CC-BY-4.0")
        self.assertEqual(result["original_url"], self.page["imageinfo"][0]["url"])
        self.assertIn("Fixture Creator", result["attribution"])
        self.assertTrue(set(CLASSES) <= set(QUERIES))
        self.assertEqual(license_from_url("http://creativecommons.org/publicdomain/zero/1.0/")[0], "CC0-1.0")
        self.assertEqual(license_from_url("https://creativecommons.org/publicdomain/mark/1.0/")[0], "PDM-1.0")
        with self.assertRaisesRegex(ValueError, "License must"):
            license_from_url("https://creativecommons.org/licenses/by-nc/4.0/")
        restricted = self.page["imageinfo"][0]["extmetadata"]
        restricted["Restrictions"] = {"value": "Restrictions requiring a separate review"}
        with self.assertRaisesRegex(ValueError, "restrictions"):
            commons_record(self.page)

    def test_flickr_lookup_uses_publisher_license_and_original_size(self):
        client = PhotoSources(contact="https://example.test", flickr_key="fixture-only")
        photo = dict(media="photo", visibility={"ispublic": 1}, license="fixture-license",
                     urls={"url": [{"type": "photopage", "_content": "https://www.flickr.com/photos/a/321/"}]},
                     owner={"realname": "Fixture Creator"}, title={"_content": "Housing photo"})
        sizes = {"size": [{"label": "Large", "source": "https://live.staticflickr.com/1/small.png"},
                          {"label": "Original", "source": "https://live.staticflickr.com/1/original.png"}]}
        licenses = {"license": [{"id": "fixture-license", "url": "https://creativecommons.org/licenses/by/2.0/"}]}
        with patch.object(client, "flickr", side_effect=[{"photo": photo}, {"licenses": licenses}, {"sizes": sizes}]):
            record = client.from_openverse({"foreign_landing_url": "https://www.flickr.com/photos/a/321/"})
        self.assertEqual(record["source_id"], "flickr:321")
        self.assertTrue(record["original_url"].endswith("/original.png"))
        self.assertEqual(record["license"], "CC-BY-2.0")

    def test_download_contact_sheet_selection_and_editor_preserve_original(self):
        folder = self.base / "catalog"
        sources = PhotoSources(contact="https://example.test")
        hit = {"foreign_landing_url": self.page["imageinfo"][0]["descriptionurl"]}
        with patch("scripts.external_acquisition.reference_rows", return_value=[]), \
                patch.object(sources, "wikimedia_page", return_value=([self.page], None)), \
                patch.object(sources, "category_page", return_value=([], None)), \
                patch.object(sources, "openverse_page", return_value=([hit], None)), \
                patch.object(sources, "commons", return_value=[self.page]), \
                patch.object(sources, "download", side_effect=lambda record, out: out.write_bytes(self.original.read_bytes())) as download:
            summary = acquire_external(folder, self.base, self.base, sources, queries={"egg": "egg"}, pool="test")
            acquire_external(folder, self.base, self.base, sources, queries={"egg": "egg"}, pool="test")
        self.assertEqual(download.call_count, 1)
        self.assertEqual(summary["eligible_query_hits"], {"egg": 1})
        self.assertTrue((folder / "contact_sheets" / summary["contact_sheets"][0]).is_file())
        output = self.base / "picks"
        package_selection(folder, output, {"test": ["commons:123"]}, reviewer="Fixture rights reviewer",
                          reviewed_on="2026-12-11")
        package = output / "external_test" / "selection.json"
        project = AnnotationProject(self.base / "annotations", "test")
        self.assertEqual(project.import_external(package), (1, 0, []))
        self.assertEqual(project.import_external(package), (0, 1, []))
        with self.assertRaisesRegex(ValueError, "manual only"):
            project.update(0, boxes=[], assisted=True)
        with self.assertRaisesRegex(ValueError, "review every photo"):
            project.export(self.base)
        project.review(0, "Fixture annotator", reviewed_on="2026-12-11", confirmed=True)
        label_export = project.export(self.base)
        row, = table(label_export / "intake.csv", MANIFEST)
        self.assertEqual(row["source"], "external_photos")
        self.assertEqual(row["lineage"], "external_original")
        self.assertEqual((self.base / row["image"]).read_bytes(), self.original.read_bytes())
        receipt, = (label_export / "reviews").glob("*.json")
        proof = json.loads(receipt.read_text())
        self.assertEqual(proof["method"], "manual")
        self.assertEqual(proof["external_provenance"]["sha256"], digest(self.original))

    def test_targeted_metadata_filters_actual_reported_confusions(self):
        for cls, title in [("lipstick", "Antique dressing table"), ("milk", "Milk metal flask"),
                           ("rice", "Rice sanitation workers"), ("serum", "Empty dropper bottle for face serum"),
                           ("shampoo", "Hotel bathroom with shampoo signage"),
                           ("negative_packaging", "A building in the city")]:
            with self.subTest(target=cls):
                self.assertTrue(metadata_issue(cls, {"title": title}))
        self.assertEqual(metadata_issue("serum", {"title": "Vitamin C face serum bottle"}), "")
        self.assertEqual(metadata_issue("toothbrush", {"title": "1aab-d8.png", "publisher_categories": ["Toothbrushes"]}), "")
        self.assertTrue(all(len(QUERIES[cls]) >= 3 for cls in CLASSES))

    def test_google_publisher_links_are_verified_without_requesting_google(self):
        publisher = self.page["imageinfo"][0]["descriptionurl"]
        redirect = "https://www.google.com/imgres?" + urlencode({"imgrefurl": publisher, "imgurl": "https://evil.example/a.jpg"})
        client = PhotoSources(contact="https://example.test")
        with patch.object(client, "json", return_value={"query": {"pages": [self.page]}}) as request:
            verified = client.from_publisher(redirect)
        self.assertEqual(verified["source_id"], "commons:123")
        self.assertEqual(verified["source_url"], publisher)
        request.assert_called_once()
        self.assertEqual(request.call_args.args[0], COMMONS_API)
        for bad in ("https://encrypted-tbn0.gstatic.com/image.jpeg", "https://www.google.com/imgres?imgurl=https://example.com/a.jpg",
                    "https://commons.wikimedia.org@evil.example/wiki/File:test.jpg", "https://publisher.example/product-image"):
            with self.subTest(link=bad), self.assertRaises(ValueError):
                publisher_link(bad)

    def test_commons_and_flickr_use_catalog_pagination(self):
        client = PhotoSources(contact="https://example.test", flickr_key="fixture")
        with patch.object(client, "json", return_value={"query": {"pages": [self.page]},
                                                       "continue": {"gcmcontinue": "file|22", "continue": "||"}}) as api:
            _, cursor = client.category_page("Chicken eggs", 12, None)
            client.category_page("Chicken eggs", 12, cursor)
        self.assertEqual(api.call_args.args[1]["gcmcontinue"], "file|22")
        self.assertEqual(api.call_args.args[1]["gcmtype"], "file")
        with patch.object(client, "json", side_effect=[{"next": "ignored", "results": []}, {"results": []}]) as api:
            _, next_page = client.openverse_page("egg carton", 4, None)
            client.openverse_page("egg carton", 4, next_page)
        self.assertEqual(api.call_args.args[1]["page"], 2)
        client.flickr_licenses = {"4": ("CC-BY-2.0", "https://creativecommons.org/licenses/by/2.0/")}
        with patch.object(client, "flickr", return_value={"photos": {"photo": [{"id": "1"}], "pages": 2}}) as api:
            hits, cursor = client.flickr_page("egg carton", 4, None)
        self.assertEqual((hits, cursor), ([{"id": "1"}], 2))
        self.assertEqual(api.call_args.args[0], "flickr.photos.search")
        self.assertEqual(api.call_args.kwargs["safe_search"], 1)
        self.assertEqual(api.call_args.kwargs["license"], "4")

    def test_budget_pagination_manual_input_and_saved_rejection(self):
        folder = self.base / "budget"
        sources = PhotoSources(contact="https://example.test")
        irrelevant = cat_page(22, "hotel bathroom.png", "Fixture Creator", self.original)
        good = cat_page(24, "hair shampoo bottle.png", "Fixture Creator", self.original)

        def find(_, limit, cursor):
            self.assertEqual(limit, 4)
            return ([irrelevant], "next") if not cursor else ([good], "unused")

        manual = {"egg": [self.page["imageinfo"][0]["descriptionurl"]]}
        with patch("scripts.external_acquisition.reference_rows", return_value=[]), \
                patch.object(sources, "wikimedia_page", side_effect=find) as search, \
                patch.object(sources, "category_page", return_value=([], None)), \
                patch.object(sources, "openverse_page", return_value=([], None)), \
                patch.object(sources, "commons", return_value=[self.page]), \
                patch.object(sources, "download", side_effect=lambda record, out: out.write_bytes(self.original.read_bytes())) as download:
            report = acquire_external(folder, self.base, self.base, sources, queries={"shampoo": ["shampoo bottle"]},
                                      per_query=4, max_pages=3, candidate_budget=1, manual_urls=manual)
            self.assertEqual(search.call_count, 2)
            self.assertEqual(report["downloaded_this_run"], 2)
            self.assertEqual(report["issues_by_stage"]["metadata_relevance"], 1)
            self.assertEqual(report["excluded_by_reason"], {"duplicate_external_candidate": 1})
            self.assertEqual(reject_candidates(folder, {"commons:24": "irrelevant"}, reviewer="fixture",
                                               reviewed_on="2026-12-11"), 1)
            after = acquire_external(folder, self.base, self.base, sources, queries={}, manual_urls=manual)
        self.assertEqual(download.call_count, 2)
        self.assertEqual(after["class_coverage"]["egg"]["gap_to_15_eligible"], 14)
        self.assertEqual(after["excluded_by_reason"], {"reviewer_rejected": 1})
        with self.assertRaisesRegex(ValueError, "each eligible candidate"):
            package_selection(folder, self.base / "rejected", {"train": ["commons:24"]},
                              reviewer="fixture", reviewed_on="2026-12-11")

    def test_invalid_original_and_rights_failures_are_reported_separately(self):
        folder = self.base / "failures"
        sources = PhotoSources(contact="https://example.test")
        rejected_rights = cat_page(13, "egg box.png", "Fixture Creator", self.original)
        rejected_rights["imageinfo"][0]["extmetadata"]["LicenseUrl"]["value"] = "https://creativecommons.org/licenses/by-nc/4.0/"
        with patch("scripts.external_acquisition.reference_rows", return_value=[]), \
                patch.object(sources, "wikimedia_page", return_value=([rejected_rights, self.page], None)), \
                patch.object(sources, "category_page", return_value=([], None)), \
                patch.object(sources, "openverse_page", return_value=([], None)), \
                patch.object(sources, "download", side_effect=InvalidOriginal("Invalid payload")) as download:
            for _ in range(2):
                report = acquire_external(folder, self.base, self.base, sources, queries={"egg": ["egg carton"]})
        self.assertEqual(download.call_count, 1)
        self.assertEqual(report["downloaded"], 0)
        self.assertEqual(report["publisher_rights_or_metadata_failures"], 1)
        self.assertEqual(report["issues_by_stage"]["original"], 1)

    def test_rate_limited_catalog_is_deferred_without_stopping_other_sources(self):
        folder = self.base / "limited"
        sources = PhotoSources(contact="https://example.test")
        with patch("scripts.external_acquisition.reference_rows", return_value=[]), \
                patch.object(sources, "wikimedia_page", return_value=([self.page], None)), \
                patch.object(sources, "category_page", return_value=([], None)), \
                patch.object(sources, "openverse_page", side_effect=CatalogUnavailable("HTTP 429")) as limited, \
                patch.object(sources, "download", side_effect=lambda record, out: out.write_bytes(self.original.read_bytes())):
            report = acquire_external(folder, self.base, self.base, sources, queries={"egg": ["egg"], "milk": ["milk"]})
        self.assertEqual(limited.call_count, 1)
        self.assertEqual(report["deferred_catalogs"], ["openverse"])
        self.assertEqual(report["eligible_query_hits"], {"egg": 1})

    def test_semantic_rank_is_cached_and_development_cannot_supply_test(self):
        class FixtureScorer:
            identity = "fixture-model"

            def score(self, name, paths):
                return [interpret({"target": .12, "inappropriate_content": .28, "empty_container": .60}) for _ in paths]

        folder = self.base / "development"
        sources = PhotoSources(contact="https://example.test")
        scorer = FixtureScorer()
        with patch("scripts.external_acquisition.reference_rows", return_value=[]), \
                patch.object(sources, "commons", return_value=[self.page]), \
                patch.object(sources, "download", side_effect=lambda record, out: out.write_bytes(self.original.read_bytes())), \
                patch.object(scorer, "score", wraps=scorer.score) as score:
            for _ in range(2):
                report = acquire_external(folder, self.base, self.base, sources, queries={}, scorer=scorer,
                                          manual_urls={"egg": [self.page["imageinfo"][0]["descriptionurl"]]})
        self.assertEqual(score.call_count, 1)
        self.assertEqual(report["semantic"]["flagged_proposals"], 1)
        self.assertEqual(report["eligible"], 1)
        self.assertEqual(report["class_coverage"]["egg"]["positively_ranked"], 0)
        self.assertIn("empty_container;inappropriate_content", (folder / "semantic_relevance.csv").read_text())
        with self.assertRaisesRegex(ValueError, "manual-only test pool"):
            package_selection(folder, self.base / "leak", {"test": ["commons:123"]}, reviewer="fixture",
                              reviewed_on="2026-12-11")
        with self.assertRaisesRegex(ValueError, "without a semantic model"):
            acquire_external(self.base / "independent", self.base, self.base, sources, pool="test", scorer=scorer)

    def test_screen_exact_and_near_against_protected_sets(self):
        mirror_file = self.base / "mirror.png"
        with Image.open(self.original) as image:
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(mirror_file)
        exact, dhash, mirror, _ = image_info(self.original)
        references = [dict(id="v1-apple", role="train", source="baseline", sha256=exact, dhash=dhash, mirror=mirror),
                      dict(id="public-apple", role="train", source="public", sha256=exact, dhash=dhash, mirror=mirror),
                      dict(id="phase8a-apple", role="diagnostic", source="phase8a", sha256=exact, dhash=dhash, mirror=mirror)]
        candidates = [dict(source_id="commons:1", sha256=exact, dhash=dhash, mirror=mirror, eligible=True)]
        flip_exact, flip_hash, flip_mirror, _ = image_info(mirror_file)
        candidates.append(dict(source_id="commons:2", sha256=flip_exact, dhash=flip_hash, mirror=flip_mirror, eligible=True))
        matches = screen_duplicates(candidates, references, 5)
        self.assertTrue(all(not item["eligible"] for item in candidates))
        self.assertTrue(all(item["match"] == "exact+near" for item in matches))
        self.assertTrue(all(set(item["reference_ids"].split(";")) == {row["id"] for row in references} for item in matches))


if __name__ == "__main__":
    unittest.main()
