"""Shared source and license validation for downloaded external photographs."""

import hashlib
import re
import unicodedata
from datetime import date
from urllib.parse import urlsplit

EXTERNAL_SOURCE = "external_photos"
EXTERNAL_LINEAGE = "external_original"
PHOTO_LINEAGES = {"original", EXTERNAL_LINEAGE}


def license_from_url(value):
    url = urlsplit(value)
    path = url.path.lower().strip("/").removesuffix("/deed.en").removesuffix("/legalcode")
    if url.scheme not in {"http", "https"} or url.netloc.lower() not in {"creativecommons.org", "www.creativecommons.org"}:
        raise ValueError("Expected a Creative Commons license URL.")
    compatible = {"publicdomain/zero/1.0": "CC0-1.0", "publicdomain/mark/1.0": "PDM-1.0"}
    by = re.fullmatch(r"licenses/by/(1\.0|2\.0|2\.5|3\.0|4\.0)", path)
    license_id = f"CC-BY-{by[1]}" if by else compatible.get(path)
    if not license_id:
        raise ValueError("License must be CC0, Public Domain Mark or unported CC BY.")
    return license_id, f"https://creativecommons.org/{path}/"


def provenance_groups(record):
    creator = unicodedata.normalize("NFKC", record["creator"]).casefold()
    creator = re.sub(r"\W+", "", creator)
    if not creator:
        raise ValueError("A named creator or uploader with author credit is required.")
    groups = [record["source_id"], "creator:" + hashlib.sha256(creator.encode()).hexdigest()]
    series = record.get("source_series", "").strip().casefold()
    if series:
        groups.append("series:" + series)
    return tuple(groups)


def check_provenance(record, sha256, *, reviewed=True):
    required = ("source_id", "original_url", "source_url", "creator", "title", "license", "license_url",
                "attribution", "metadata_on", "sha256")
    if not isinstance(record, dict) or any(not isinstance(record.get(key), str) or not record[key].strip() for key in required):
        raise ValueError("Complete the per-image source, creator, license and byte provenance.")
    provider, _, identifier = record["source_id"].partition(":")
    source = urlsplit(record["source_url"])
    original = urlsplit(record["original_url"])
    hosts_ok = ((provider == "commons" and source.netloc == "commons.wikimedia.org"
                 and original.netloc == "upload.wikimedia.org" and original.path.startswith("/wikipedia/commons/")
                 and not original.path.startswith("/wikipedia/commons/thumb/"))
                or (provider == "flickr" and source.netloc in {"www.flickr.com", "flickr.com"}
                    and original.netloc == "live.staticflickr.com"))
    if (not hosts_ok or not re.fullmatch(r"[0-9]+", identifier) or source.scheme != "https"
            or original.scheme != "https" or not re.fullmatch(r"[a-f0-9]{64}", sha256)
            or record["sha256"] != sha256 or license_from_url(record["license_url"])[0] != record["license"]):
        raise ValueError("The external photo source, license or image SHA-256 does not match its evidence.")
    date.fromisoformat(record["metadata_on"])
    if reviewed:
        if record.get("rights_decision") != "confirmed" or not record.get("rights_reviewer", "").strip():
            raise ValueError("Confirm the original photo and its image-level rights before annotation.")
        date.fromisoformat(record["rights_reviewed_on"])
    return provenance_groups(record)
