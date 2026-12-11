import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.custom_annotation import AnnotationProject
from scripts.external_acquisition import (COMMONS_API, OPENVERSE_API, QUERIES, PhotoSources, acquire_external,
                                          commons_record, package_selection, screen_duplicates)
from scripts.external_provenance import license_from_url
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
                patch.object(sources, "wikimedia", return_value=[self.page]), \
                patch.object(sources, "openverse", return_value=[hit]), \
                patch.object(sources, "commons", return_value=[self.page]), \
                patch.object(sources, "download", side_effect=lambda record, out: out.write_bytes(self.original.read_bytes())) as download:
            summary = acquire_external(folder, self.base, self.base, sources, queries={"egg": "egg"})
            acquire_external(folder, self.base, self.base, sources, queries={"egg": "egg"})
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
