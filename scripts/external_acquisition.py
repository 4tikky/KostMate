"""Discover, screen, and package external photographs prior to individual annotation."""

import hashlib
import html
import json
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import requests
from PIL import Image, ImageDraw

from scripts.common import read_yaml, write_csv
from scripts.custom_annotation import CUSTOM_ROLES, upright_rgb
from scripts.detect_duplicates import duplicate_groups
from scripts.external_provenance import EXTERNAL_SOURCE, check_provenance, license_from_url
from scripts.model_training import write_json
from scripts.prepare_v2 import (BASELINE, CONFIG, PUBLIC_EXCLUSIONS_FILE, apply_public_exclusions, digest, group_rows,
                                image_info, inside, load_baseline, load_new, public_exclusions, rights_register)

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
FLICKR_API = "https://www.flickr.com/services/rest/"
IMAGE_SUFFIXES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
TARGETS = dict(train=36, val=24, test=60)
QUERIES = {
    "apple": "apples kitchen table fresh fruit", "banana": "bananas fruit kitchen counter",
    "bread": "bread sliced kitchen table loaf", "egg": "eggs raw carton kitchen counter",
    "lipstick": "lipstick tubes makeup dressing table", "milk": "milk carton bottle kitchen counter",
    "moisturizer": "moisturizer moisturiser face cream jar skincare", "rice": "rice uncooked dry bag kitchen",
    "serum": "serum face skincare dropper bottle", "shampoo": "shampoo bottles bathroom shelf",
    "sunscreen": "sunscreen lotion bottle toiletries", "toothbrush": "toothbrushes bathroom cup sink",
    "multiple_instances": "apples bananas eggs groceries kitchen table",
    "mixed_pantry_bathroom": "groceries toiletries on table household shopping haul",
    "mixed_beauty_essentials": "toiletries skincare travel flat lay toothbrush shampoo",
    "negative_packaging": "conditioner deodorant body wash toiletries bathroom shelf",
    "negative_food": "pears oranges kitchen counter juice cartons",
}
MAX_BYTES = 32 * 1024 * 1024
PROVENANCE_FIELDS = ("source_id", "creator", "title", "license", "license_url", "source_url", "original_url",
                     "attribution", "metadata_on", "discovered_by", "queries", "sha256")
METADATA_FIELDS = (*PROVENANCE_FIELDS, "file", "eligible", "reason")


def plain(value):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value or "")).split())


def authorized_host(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc not in {"commons.wikimedia.org", "upload.wikimedia.org",
                                                         "api.openverse.org", "www.flickr.com", "live.staticflickr.com"}:
        raise ValueError("Only known HTTPS source and media hosts are supported.")
    return parsed.netloc


class PhotoSources:
    def __init__(self, *, contact, openverse_token="", flickr_key=""):
        if not contact.strip() or any(char in contact for char in "\r\n"):
            raise ValueError("Provide a contact email or project URL for the catalog User-Agent.")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": f"KostMatePhotoResearch/1.0 ({contact})"})
        self.token, self.flickr_key = openverse_token, flickr_key
        self.flickr_licenses = None
        self.metadata_cache = {}

    def json(self, url, params):
        host = authorized_host(url)
        headers = {"Authorization": "Bearer " + self.token} if url == OPENVERSE_API and self.token else {}
        for attempt in range(2):
            try:
                with self.session.get(url, params=params, headers=headers, timeout=(8, 35), allow_redirects=False) as reply:
                    if reply.status_code == 429 and not attempt:
                        try:
                            wait = float(reply.headers.get("Retry-After", "10"))
                        except ValueError:
                            wait = 10
                        if 0 < wait <= 30:
                            time.sleep(wait)
                            continue
                    if reply.status_code != 200:
                        raise ValueError(f"{host}: HTTP {reply.status_code}")
                    data = reply.json()
            except requests.RequestException as error:
                raise ValueError(f"{host}: {type(error).__name__}") from None
            break
        if data.get("error") or data.get("stat") == "fail":
            raise ValueError(f"{host}: catalog API error")
        return data

    def commons(self, **query):
        payload = self.json(COMMONS_API, dict(action="query", format="json", formatversion=2, prop="imageinfo",
                                             iiprop="url|mime|size|sha1|extmetadata", **query))
        return payload.get("query", {}).get("pages", [])

    def wikimedia(self, query, limit):
        # Require a product anchor and use the remaining terms to vary context.
        anchor, *rest = query.split()
        context = " OR ".join(rest[:5])
        text = f"{anchor} ({context})" if context else anchor
        return self.commons(generator="search", gsrnamespace=6, gsrlimit=limit, gsrsearch=f"{text} filetype:bitmap")

    def openverse(self, query, limit):
        payload = self.json(OPENVERSE_API, dict(q=query, page_size=limit, license="cc0,pdm,by", category="photograph",
                                              mature="false"))
        return payload.get("results", [])

    def from_openverse(self, result):
        landing = result.get("foreign_landing_url") or ""
        url = urlsplit(landing)
        host, path = url.hostname, unquote(url.path)
        if url.scheme != "https":
            raise ValueError("Openverse did not provide an HTTPS publisher page.")
        if host == "commons.wikimedia.org" and path.startswith("/wiki/File:"):
            title = path.removeprefix("/wiki/")
            key = ("commons", title)
            if key not in self.metadata_cache:
                pages = self.commons(titles=title, redirects=1)
                if len(pages) != 1:
                    raise ValueError("Openverse Commons file could not be resolved.")
                self.metadata_cache[key] = commons_record(pages[0])
            record = self.metadata_cache[key]
        elif host in {"flickr.com", "www.flickr.com"} and (match := re.match(r"/photos/[^/]+/(\d+)(?:/|$)", path)):
            key = ("flickr", match[1])
            if key not in self.metadata_cache:
                self.metadata_cache[key] = self.flickr_record(match[1])
            record = self.metadata_cache[key]
        else:
            raise ValueError("Openverse publisher does not have a supported rights verifier.")
        return record

    def flickr(self, method, **params):
        if not self.flickr_key:
            raise ValueError("Flickr rights verification needs the optional Flickr API key.")
        return self.json(FLICKR_API, dict(method=method, api_key=self.flickr_key, format="json", nojsoncallback=1, **params))

    def flickr_record(self, photo_id):
        photo = self.flickr("flickr.photos.getInfo", photo_id=photo_id)["photo"]
        if str(photo.get("media")) != "photo" or not photo.get("visibility", {}).get("ispublic"):
            raise ValueError("Flickr record is not a public photo.")
        if self.flickr_licenses is None:
            licenses = self.flickr("flickr.photos.licenses.getInfo")["licenses"]["license"]
            self.flickr_licenses = {str(item["id"]): item.get("url", "") for item in licenses}
        license_id, license_url = license_from_url(self.flickr_licenses.get(str(photo["license"]), ""))
        sizes = self.flickr("flickr.photos.getSizes", photo_id=photo_id)["sizes"]["size"]
        original = next((size for size in sizes if size.get("label") == "Original"), None)
        source = next((item["_content"] for item in photo["urls"]["url"] if item["type"] == "photopage"), "")
        if not original or not source:
            raise ValueError("Flickr did not expose both an original download and a photo page.")
        source = source.replace("http://", "https://", 1) if source.startswith("http://") else source
        owner = photo["owner"]
        url = original["source"]
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(
            urlsplit(url).path.rsplit(".", 1)[-1].lower())
        return photo_record(f"flickr:{photo_id}", source, url, owner.get("realname") or owner.get("username"),
                            photo.get("title", {}).get("_content") or f"Flickr {photo_id}", license_id, license_url, mime)

    def download(self, record, output):
        url = record["original_url"]
        media_host = authorized_host(url)
        if media_host not in {"upload.wikimedia.org", "live.staticflickr.com"}:
            raise ValueError("Original URL is outside the supported media hosts.")
        with tempfile.TemporaryDirectory(prefix=".photo-", dir=output.parent) as temp:
            pending = Path(temp) / output.name
            try:
                for _ in range(4):
                    with self.session.get(url, stream=True, headers={"Accept-Encoding": "identity"},
                                          timeout=(8, 45), allow_redirects=False) as reply:
                        if reply.is_redirect:
                            url = urljoin(url, reply.headers["Location"])
                            if authorized_host(url) != media_host:
                                raise ValueError("Media redirect changed the publisher host.")
                            continue
                        mime = reply.headers.get("Content-Type", "").split(";", 1)[0].lower()
                        if reply.status_code != 200 or mime != record["mime"]:
                            raise ValueError(f"Original download did not return the expected image (HTTP {reply.status_code}).")
                        if int(reply.headers.get("Content-Length", "0")) > MAX_BYTES:
                            raise ValueError("Original photo exceeds the download limit.")
                        count = 0
                        with pending.open("wb") as stream:
                            for block in reply.iter_content(64 * 1024):
                                count += len(block)
                                if count > MAX_BYTES:
                                    raise ValueError("Original photo exceeds the download limit.")
                                stream.write(block)
                        break
                else:
                    raise ValueError("Too many original download redirects.")
            except requests.RequestException as error:
                raise ValueError(f"{media_host}: {type(error).__name__} during original download") from None
            check_original(pending, record)
            pending.replace(output)


def photo_record(source_id, source_url, original_url, creator, title, license_id, license_url, mime, **extra):
    if mime not in IMAGE_SUFFIXES or not plain(creator) or not plain(title):
        raise ValueError("Publisher record must identify an author and a supported original raster image.")
    creator = plain(creator)
    if creator.casefold() in {"unknown", "anonymous", "not known", "uncredited"}:
        raise ValueError("Publisher did not identify the creator.")
    title = plain(title)
    record = dict(source_id=source_id, source_url=source_url, original_url=original_url,
                  creator=creator, title=title, license=license_id, license_url=license_url, mime=mime,
                  attribution=f"{title} by {creator} | {source_url} | {license_id} ({license_url})",
                  metadata_on=date.today().isoformat(), **extra)
    check_provenance(dict(record, sha256="0" * 64), "0" * 64, reviewed=False)
    return record


def commons_record(page):
    if "pageid" not in page or not page.get("imageinfo"):
        raise ValueError("Commons original file metadata are missing.")
    info = page["imageinfo"][0]
    extra = info.get("extmetadata", {})
    license_id, license_url = license_from_url(extra.get("LicenseUrl", {}).get("value", ""))
    if plain(extra.get("Restrictions", {}).get("value")) or extra.get("NonFree", {}).get("value") == "true":
        raise ValueError("Commons reports image restrictions needing separate review.")
    if not info.get("sha1"):
        raise ValueError("Commons original is missing its publisher checksum.")
    record = photo_record(f"commons:{page['pageid']}", info["descriptionurl"], info["url"],
                          extra.get("Artist", {}).get("value"), page["title"].removeprefix("File:"),
                          license_id, license_url, info.get("mime"), publisher_sha1=info["sha1"],
                          publisher_size=info.get("size"))
    credit = plain(extra.get("Credit", {}).get("value"))
    if credit:
        record["attribution"] += f" | Credit: {credit}"
    return record


def check_original(path, record):
    if path.stat().st_size > MAX_BYTES or record.get("publisher_size") not in {None, path.stat().st_size}:
        raise ValueError("Original file size differs from the publisher record or exceeds the limit.")
    checksum = record.get("publisher_sha1")
    if checksum:
        try:
            expected = int(checksum, 16 if len(checksum) == 40 else 36)
        except ValueError:
            raise ValueError("Invalid Commons source checksum.") from None
        with path.open("rb") as stream:
            if int(hashlib.file_digest(stream, "sha1").hexdigest(), 16) != expected:
                raise ValueError("Original bytes differ from the Commons source checksum.")
    with Image.open(path) as image:
        mime = Image.MIME.get(image.format)
        if mime != record["mime"] or min(image.size) < 240 or image.width * image.height > 40_000_000:
            raise ValueError("Original photo has unsupported dimensions or format.")
        image.verify()
    return image_info(path)


def reference_rows(approved, intake):
    rights = rights_register(intake / "licenses.csv")
    config = read_yaml(CONFIG)
    baseline = load_baseline(approved, rights, None, read_yaml(BASELINE)["dataset"])
    staged = load_new(intake, intake / "inputs.csv", rights)
    if len({row["sha256"] for row in staged if row["role"] == "diagnostic"}) < config["expected_diagnostic_images"]:
        raise ValueError("Stage all eight unique diagnostics before screening external acquisitions.")
    rows = baseline + staged
    apply_public_exclusions(rows, public_exclusions(intake / PUBLIC_EXCLUSIONS_FILE))
    return rows


def screen_duplicates(records, references, threshold):
    known = {row["id"]: row for row in references}
    candidates = {"ext:" + row["source_id"]: row for row in records}
    material = [dict(row, image=key, split=row.get("role", "candidate"), dataset=row.get("source", EXTERNAL_SOURCE))
                for key, row in (known | candidates).items()]
    duplicates = defaultdict(list)
    for match in duplicate_groups(material, threshold):
        duplicates[match["group_id"]].append(match)
    audit = []
    for group in duplicates.values():
        choices = sorted((item for item in group if item["image"] in candidates), key=lambda item: item["image"])
        existing = sorted(item["image"] for item in group if item["image"] in known)
        if not choices:
            continue
        representative = "" if existing else choices[0]["image"]
        for item in choices:
            if item["image"] != representative:
                candidates[item["image"]]["eligible"] = False
                candidates[item["image"]]["reason"] = "overlaps_reference" if existing else "duplicate_external_candidate"
            audit.append(dict(source_id=candidates[item["image"]]["source_id"], match=item["match_types"],
                              reference_ids=";".join(existing), representative=representative.removeprefix("ext:")))
    return audit


def contact_sheets(folder, records):
    folder.mkdir(exist_ok=True)
    good = [row for row in records if row["eligible"]]
    paths = []
    for offset in range(0, len(good), 15):
        grid = Image.new("RGB", (1020, 910), "white")
        draw = ImageDraw.Draw(grid)
        for position, row in enumerate(good[offset:offset + 15]):
            left, top = position % 3 * 340, position // 3 * 182
            photo = upright_rgb(folder.parent / row["file"])
            photo.thumbnail((320, 132), Image.Resampling.LANCZOS)
            grid.paste(photo, (left + (340 - photo.width) // 2, top + 2))
            draw.text((left + 8, top + 138), f"{row['source_id']} | {row['license']}", fill="black")
            draw.text((left + 8, top + 154), ", ".join(row["queries"])[:48], fill="black")
        path = folder / f"sheet-{offset // 15 + 1:03d}.jpg"
        grid.save(path, quality=90)
        paths.append(path.name)
    return paths


def acquire_external(folder, intake, approved, sources, *, per_query=8, queries=None):
    """Reuse downloaded originals and rescreen them against all V1 and current intake bytes."""
    if not 1 <= per_query <= 20:
        raise ValueError("Choose 1–20 source results per query.")
    queries = QUERIES if queries is None else queries
    references = reference_rows(approved, intake)
    threshold = read_yaml(CONFIG)["near_threshold"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    catalog_path = folder / "catalog.json"
    previous = json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else []
    catalog = {row["source_id"]: row for row in previous}
    rejects = Counter()
    providers = (("wikimedia", sources.wikimedia, commons_record), ("openverse", sources.openverse, sources.from_openverse))
    for name, query in queries.items():
        for provider, search, convert in providers:
            try:
                hits = search(query, per_query)
            except (KeyError, OSError, ValueError) as error:
                rejects[name, provider, str(error)] += 1
                continue
            for hit in hits:
                try:
                    row = convert(hit)
                    source_id = row["source_id"]
                    old = catalog.get(source_id, {})
                    suffix = IMAGE_SUFFIXES[row["mime"]]
                    identity = hashlib.sha256(row["original_url"].encode()).hexdigest()[:16]
                    path = folder / "images" / (source_id.replace(":", "-") + "-" + identity + suffix)
                    if not path.exists():
                        sources.download(row, path)
                    exact, dhash, mirror, _ = check_original(path, row)
                    if old.get("file") == path.relative_to(folder).as_posix() and old.get("sha256") != exact:
                        raise ValueError("Cached original does not match its prior SHA-256.")
                    row.update(queries=sorted({name, *old.get("queries", [])}),
                               discovered_by=sorted({provider, *old.get("discovered_by", [])}),
                               file=path.relative_to(folder).as_posix(), sha256=exact, dhash=dhash, mirror=mirror)
                    catalog[source_id] = row
                except (KeyError, TypeError, OSError, ValueError, Image.DecompressionBombError) as error:
                    rejects[name, provider, str(error)] += 1

    records = []
    for row in catalog.values():
        try:
            actual, _, _, _ = check_original(folder / row["file"], row)
            check_provenance(row, actual, reviewed=False)
        except (KeyError, TypeError, OSError, ValueError, Image.DecompressionBombError) as error:
            rejects["cached", row.get("source_id", "unknown"), str(error)] += 1
            row.update(eligible=False, reason="invalid_cached_original")
            continue
        row.update(eligible=True, reason="pending_visual_and_rights_review")
        records.append(row)
    audit = screen_duplicates(records, references, threshold)
    write_json(catalog_path, list(catalog.values()))
    write_csv(folder / "candidates.csv", METADATA_FIELDS, [
        {key: ";".join(row[key]) if key in {"discovered_by", "queries"} else row[key] for key in METADATA_FIELDS}
        for row in catalog.values()
    ])
    write_csv(folder / "overlaps.csv", ("source_id", "match", "reference_ids", "representative"), audit)
    write_csv(folder / "screening_issues.csv", ("query", "catalog", "reason", "count"), [
        dict(query=query, catalog=provider, reason=reason, count=count)
        for (query, provider, reason), count in sorted(rejects.items())
    ])
    sheets = contact_sheets(folder / "contact_sheets", records)
    summary = dict(downloaded=len(catalog), eligible=sum(row["eligible"] for row in records),
                   eligible_query_hits=dict(Counter(name for row in records if row["eligible"] for name in row["queries"])),
                   reference_images=len(references), collection_targets=TARGETS,
                   warning="Query matches are candidates. Class presence, photo authenticity and rights need individual review.",
                   contact_sheets=sheets)
    write_json(folder / "summary.json", summary)
    return summary


def package_selection(folder, output, decisions, *, reviewer, reviewed_on, groups=None):
    """Accept explicit photo IDs after visual and publisher-page review and create private role packages."""
    if not reviewer.strip():
        raise ValueError("Identify the visual and rights reviewer.")
    checked_on = date.fromisoformat(reviewed_on).isoformat()
    if not decisions or set(decisions) - set(CUSTOM_ROLES):
        raise ValueError("Assign selected source IDs to train, val or test.")
    groups = groups or {}
    catalog = {row["source_id"]: row for row in json.loads((folder / "catalog.json").read_text(encoding="utf-8"))}
    selected, packages = [], defaultdict(list)
    assigned = set()
    for role, identifiers in decisions.items():
        for identifier in identifiers:
            candidate = catalog.get(identifier, {})
            if identifier in assigned or not candidate.get("eligible"):
                raise ValueError(f"Select each eligible candidate at most once: {identifier}")
            assigned.add(identifier)
            override = groups.get(identifier, {})
            if set(override) - {"capture_session", "product_groups", "source_series"}:
                raise ValueError(f"Unknown group field for {identifier}")
            record = {key: candidate[key] for key in (*PROVENANCE_FIELDS, "mime")}
            record.update(rights_reviewer=reviewer.strip(), rights_reviewed_on=checked_on,
                          rights_decision="confirmed", source_series=override.get("source_series", "").strip())
            if candidate.get("publisher_sha1"):
                record["publisher_sha1"] = candidate["publisher_sha1"]
            original = inside(folder, candidate["file"])
            exact, dhash, mirror, _ = check_original(original, candidate)
            sources = check_provenance(record, exact)
            session = override.get("capture_session", "").strip() or "external:" + sources[1]
            products = override.get("product_groups", "").strip()
            packages[role].append((original, dict(provenance=record, capture_session=session, product_groups=products)))
            selected.append(dict(id=identifier, role=role, source_lineage=sources, capture_session=session,
                                 original_id=identifier, product_groups=products, baseline_group="",
                                 source=EXTERNAL_SOURCE, dataset=EXTERNAL_SOURCE, split=role,
                                 sha256=exact, dhash=dhash, mirror=mirror))
    if not selected or set(groups) - assigned:
        raise ValueError("Select photos and supply group metadata only for selected IDs.")
    for cluster in group_rows(selected, read_yaml(CONFIG)["near_threshold"]):
        if len({row["role"] for row in cluster}) > 1:
            raise ValueError("Selection crosses roles within a leakage group: " + ", ".join(row["id"] for row in cluster))
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".external-selection-", dir=output.parent) as temporary:
        staging = Path(temporary) / "selection"
        for role, photos in packages.items():
            package = staging / f"external_{role}"
            (package / "images").mkdir(parents=True)
            rows = []
            for original, row in photos:
                file = package / "images" / original.name
                shutil.copyfile(original, file)
                check_provenance(row["provenance"], digest(file))
                rows.append(dict(row, file=file.relative_to(package).as_posix()))
            write_json(package / "selection.json", dict(schema=1, role=role, photos=rows))
        staging.rename(output)
    return {role: len(photos) for role, photos in packages.items()}
