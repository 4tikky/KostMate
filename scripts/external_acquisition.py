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
from itertools import chain
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

import requests
from PIL import Image, ImageDraw

from scripts.common import read_yaml, write_csv
from scripts.custom_annotation import CUSTOM_ROLES, upright_rgb
from scripts.detect_duplicates import duplicate_groups
from scripts.external_provenance import EXTERNAL_SOURCE, check_provenance, license_from_url
from scripts.external_search import QUERIES, SEARCH, metadata_issue
from scripts.external_semantics import rank_candidates
from scripts.model_training import write_json
from scripts.prepare_v2 import (BASELINE, CONFIG, PUBLIC_EXCLUSIONS_FILE, apply_public_exclusions, digest, group_rows,
                                CLASSES, image_info, inside, load_baseline, load_new, public_exclusions, rights_register)
from scripts.rights_quarantine import PINTEREST_QUARANTINE, quarantined_photos

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
FLICKR_API = "https://www.flickr.com/services/rest/"
IMAGE_SUFFIXES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
TARGETS = dict(train=36, val=24, test=60)
DEVELOPMENT_MINIMUM = 15
MAX_BYTES = 32 * 1024 * 1024
PROVENANCE_FIELDS = ("source_id", "creator", "title", "license", "license_url", "source_url", "original_url",
                     "attribution", "metadata_on", "discovered_by", "queries", "sha256")
METADATA_FIELDS = (*PROVENANCE_FIELDS, "file", "eligible", "reason", "rights_status", "description", "publisher_categories")


class InvalidOriginal(ValueError):
    """An original that failed deterministic content or integrity checks."""


class CatalogUnavailable(ValueError):
    """A provider declined more requests during this acquisition run."""


def plain(value):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value or "")).split())


def authorized_host(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc not in {"commons.wikimedia.org", "upload.wikimedia.org",
                                                         "api.openverse.org", "www.flickr.com", "live.staticflickr.com"}:
        raise ValueError("Only known HTTPS source and media hosts are supported.")
    return parsed.netloc


def publisher_link(value):
    url = urlsplit(value)
    if (url.scheme == "https" and url.netloc in {"www.google.com", "images.google.com", "google.com"}
            and url.path in {"/imgres", "/url"}):
        params = parse_qs(url.query)
        value = (params.get("imgrefurl") or params.get("url") or params.get("q") or [""])[0]
        url = urlsplit(value)
    if url.scheme != "https" or url.username or url.password:
        raise ValueError("Provide the image's original HTTPS publisher page.")
    path = unquote(url.path)
    if url.netloc == "commons.wikimedia.org":
        title = path.removeprefix("/wiki/") if path.startswith("/wiki/") else parse_qs(url.query).get("title", [""])[0]
        if title.startswith("File:"):
            return "commons", title.replace("_", " ")
    if url.netloc in {"www.flickr.com", "flickr.com"}:
        match = re.match(r"/photos/[^/]+/(\d+)(?:/|$)", path)
        if match:
            return "flickr", match[1]
    raise ValueError("Only Wikimedia Commons file pages and Flickr photo pages can be verified. Google is a discovery link.")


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
                        error_type = CatalogUnavailable if reply.status_code in {403, 429} else ValueError
                        raise error_type(f"{host}: HTTP {reply.status_code}")
                    data = reply.json()
            except requests.exceptions.ProxyError:
                raise CatalogUnavailable(f"{host}: proxy connection rejected") from None
            except requests.RequestException as error:
                raise ValueError(f"{host}: {type(error).__name__}") from None
            break
        if data.get("error") or data.get("stat") == "fail":
            raise ValueError(f"{host}: catalog API error")
        return data

    def commons_page(self, **query):
        payload = self.json(COMMONS_API, dict(action="query", format="json", formatversion=2, prop="imageinfo|categories",
                                             cllimit=20, iiprop="url|mime|size|sha1|extmetadata", **query))
        cursor = payload.get("continue", {})
        next_page = {key: cursor[key] for key in ("continue", "gsroffset", "gcmcontinue") if key in cursor}
        if set(next_page) <= {"continue"}:
            next_page = None
        return payload.get("query", {}).get("pages", []), next_page

    def commons(self, **query):
        return self.commons_page(**query)[0]

    def wikimedia_page(self, query, limit, cursor):
        return self.commons_page(generator="search", gsrnamespace=6, gsrlimit=limit,
                                  gsrsearch=f"{query} filetype:bitmap", **(cursor or {}))

    def category_page(self, category, limit, cursor):
        return self.commons_page(generator="categorymembers", gcmtitle=f"Category:{category}",
                                  gcmnamespace=6, gcmtype="file", gcmlimit=limit, **(cursor or {}))

    def openverse(self, query, limit):
        return self.openverse_page(query, limit, None)[0]

    def openverse_page(self, query, limit, cursor):
        page = cursor or 1
        payload = self.json(OPENVERSE_API, dict(q=query, page_size=limit, page=page, license="cc0,pdm,by",
                                              category="photograph", mature="false"))
        more = payload.get("next") or page < (payload.get("page_count") or 0)
        return payload.get("results", []), page + 1 if more else None

    def from_openverse(self, result):
        return self.from_publisher(result.get("foreign_landing_url") or "")

    def from_publisher(self, url):
        provider, identifier = publisher_link(url)
        key = (provider, identifier)
        if key not in self.metadata_cache:
            if provider == "commons":
                pages = self.commons(titles=identifier, redirects=1)
                if len(pages) != 1:
                    raise ValueError("Commons file could not be resolved.")
                self.metadata_cache[key] = commons_record(pages[0])
            else:
                self.metadata_cache[key] = self.flickr_record(identifier)
        return self.metadata_cache[key]

    def flickr(self, method, **params):
        if not self.flickr_key:
            raise ValueError("Flickr rights verification needs the optional Flickr API key.")
        return self.json(FLICKR_API, dict(method=method, api_key=self.flickr_key, format="json", nojsoncallback=1, **params))

    def flickr_license_map(self):
        if self.flickr_licenses is None:
            licenses = self.flickr("flickr.photos.licenses.getInfo")["licenses"]["license"]
            self.flickr_licenses = {}
            for item in licenses:
                try:
                    self.flickr_licenses[str(item["id"])] = license_from_url(item.get("url", ""))
                except ValueError:
                    continue
        return self.flickr_licenses

    def flickr_page(self, query, limit, cursor):
        licenses = self.flickr_license_map()
        if not licenses:
            raise ValueError("Flickr returned no supported license IDs.")
        page = cursor or 1
        result = self.flickr("flickr.photos.search", text=query, media="photos", content_type=1, safe_search=1,
                             sort="relevance", license=",".join(sorted(licenses)), per_page=limit, page=page)["photos"]
        return result["photo"], page + 1 if page < int(result["pages"]) else None

    def from_flickr(self, hit):
        key = ("flickr", str(hit["id"]))
        if key not in self.metadata_cache:
            self.metadata_cache[key] = self.flickr_record(key[1])
        return self.metadata_cache[key]

    def flickr_record(self, photo_id):
        photo = self.flickr("flickr.photos.getInfo", photo_id=photo_id)["photo"]
        if str(photo.get("media")) != "photo" or not photo.get("visibility", {}).get("ispublic"):
            raise ValueError("Flickr record is not a public photo.")
        license_data = self.flickr_license_map().get(str(photo["license"]))
        if not license_data:
            raise ValueError("Flickr photo did not have a supported publisher license.")
        license_id, license_url = license_data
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
                            photo.get("title", {}).get("_content") or f"Flickr {photo_id}", license_id, license_url, mime,
                            description=plain(photo.get("description", {}).get("_content")),
                            publisher_categories=[plain(tag.get("_content")) for tag in photo.get("tags", {}).get("tag", [])])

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
                        if reply.status_code != 200:
                            raise ValueError(f"Original download failed (HTTP {reply.status_code}).")
                        if mime != record["mime"]:
                            raise InvalidOriginal("Publisher returned a different media type than its original metadata.")
                        if int(reply.headers.get("Content-Length", "0")) > MAX_BYTES:
                            raise InvalidOriginal("Original photo exceeds the download limit.")
                        count = 0
                        with pending.open("wb") as stream:
                            for block in reply.iter_content(64 * 1024):
                                count += len(block)
                                if count > MAX_BYTES:
                                    raise InvalidOriginal("Original photo exceeds the download limit.")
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
                          publisher_size=info.get("size"), description=plain(extra.get("ImageDescription", {}).get("value")),
                          publisher_categories=[plain(item["title"].removeprefix("Category:")) for item in page.get("categories", [])])
    credit = plain(extra.get("Credit", {}).get("value"))
    if credit:
        record["attribution"] += f" | Credit: {credit}"
    return record


def check_original(path, record):
    if path.stat().st_size > MAX_BYTES or record.get("publisher_size") not in {None, path.stat().st_size}:
        raise InvalidOriginal("Original file size differs from the publisher record or exceeds the limit.")
    checksum = record.get("publisher_sha1")
    if checksum:
        try:
            expected = int(checksum, 16 if len(checksum) == 40 else 36)
        except ValueError:
            raise InvalidOriginal("Invalid Commons source checksum.") from None
        with path.open("rb") as stream:
            if int(hashlib.file_digest(stream, "sha1").hexdigest(), 16) != expected:
                raise InvalidOriginal("Original bytes differ from the Commons source checksum.")
    try:
        with Image.open(path) as image:
            mime = Image.MIME.get(image.format)
            if (mime != record["mime"] or min(image.size) < 240 or image.width * image.height > 40_000_000
                    or getattr(image, "n_frames", 1) != 1):
                raise InvalidOriginal("Original photo has unsupported dimensions or format.")
            image.verify()
        return image_info(path)
    except (OSError, Image.DecompressionBombError) as error:
        raise InvalidOriginal("The original did not decode as a supported image.") from error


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


def pool_kind(folder, requested=None):
    marker = folder / "pool.json"
    if marker.exists():
        current = json.loads(marker.read_text(encoding="utf-8"))["kind"]
        if current not in {"development", "test"} or requested not in {None, current}:
            raise ValueError("Use a separate acquisition run for independent test and development.")
        return current
    if requested not in {"development", "test"}:
        raise ValueError("Run C1 to initialize the acquisition pool before selection.")
    if requested == "test" and folder.exists() and any(folder.iterdir()):
        raise ValueError("Independent test requires a new private acquisition folder.")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(marker, {"kind": requested})
    return requested


def read_json_or(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def reject_candidates(folder, decisions, *, reviewer, reviewed_on):
    """Keep visual rejection decisions across reruns without deleting downloaded originals."""
    pool_kind(folder)
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("Identify the reviewer of rejected photos.")
    reviewed_on = date.fromisoformat(reviewed_on).isoformat()
    catalog = {item["source_id"] for item in read_json_or(folder / "catalog.json", [])}
    path = folder / "rejected_candidates.json"
    before = read_json_or(path, {})
    if any(key not in catalog or not reason.strip() for key, reason in decisions.items()):
        raise ValueError("Use known source IDs and give a reason for each rejection.")
    for key, reason in decisions.items():
        before.setdefault(key, dict(reason=reason.strip(), reviewer=reviewer, reviewed_on=reviewed_on))
    write_json(path, before)
    return len(before)


def contact_sheets(folder, records):
    folder.mkdir(exist_ok=True)
    index = {}
    for name in SEARCH:
        good = [row for row in records if row["eligible"] and name in row["queries"]]
        good.sort(key=lambda row: (-row.get("semantic", {}).get(name, {}).get("margin", -2), row["source_id"]))
        if not good:
            continue
        paths = []
        for offset in range(0, len(good), 15):
            grid = Image.new("RGB", (1020, 940), "white")
            draw = ImageDraw.Draw(grid)
            draw.text((10, 8), name.replace("_", " "), fill="black")
            for position, row in enumerate(good[offset:offset + 15]):
                left, top = position % 3 * 340, position // 3 * 183 + 22
                result = row.get("semantic", {}).get(name, {})
                flags = result.get("flags", [])
                if any("inappropriate_content" in score["flags"] for score in row.get("semantic", {}).values()):
                    draw.text((left + 8, top + 40), "Preview hidden for content review", fill="black")
                else:
                    photo = upright_rgb(folder.parent / row["file"])
                    photo.thumbnail((320, 128), Image.Resampling.LANCZOS)
                    grid.paste(photo, (left + (340 - photo.width) // 2, top + 2))
                draw.text((left + 8, top + 131), f"{row['source_id']} | {row['license']}", fill="black")
                draw.text((left + 8, top + 147), "Publisher rights checked · human review pending", fill="black")
                score = f"CLIP {result['target_score']:.2f} / margin {result['margin']:+.2f}" if result else "Semantic score unavailable"
                draw.text((left + 8, top + 163), (score + (" | " + flags[0] if flags else ""))[:57], fill="black")
            path = folder / f"{name}-{offset // 15 + 1:03d}.jpg"
            grid.save(path, quality=90)
            paths.append(path.name)
        index[name] = paths
    # Delete only obsolete generated sheets from this acquisition folder.
    active = {name for paths in index.values() for name in paths}
    for path in folder.glob("*.jpg"):
        if re.fullmatch(r"(?:sheet|" + "|".join(SEARCH) + r")-\d{3}\.jpg", path.name) and path.name not in active:
            path.unlink()
    return index


def search_candidates(sources, name, variants, per_query, max_pages, issues, unavailable, room):
    routes = [("wikimedia", sources.wikimedia_page, commons_record),
              ("openverse", sources.openverse_page, sources.from_openverse)]
    if sources.flickr_key:
        routes.append(("flickr", sources.flickr_page, sources.from_flickr))
    jobs = [(provider, query, fetch, resolve, None) for query in variants for provider, fetch, resolve in routes]
    jobs.extend(("wikimedia_category", category, sources.category_page, commons_record, None) for category in SEARCH[name][1])
    for _ in range(max_pages):
        following = []
        for provider, query, fetch, resolve, cursor in jobs:
            if not room():
                return
            backend = "wikimedia" if provider == "wikimedia_category" else provider
            if backend in unavailable:
                continue
            try:
                hits, next_cursor = fetch(query, per_query, cursor)
            except (KeyError, OSError, TypeError, ValueError) as error:
                issues[(name, provider, "discovery", str(error))] += 1
                if isinstance(error, CatalogUnavailable):
                    unavailable.add(backend)
                continue
            for hit in hits:
                if not room():
                    return
                yield provider, query, resolve, hit
            if next_cursor is not None and next_cursor != cursor:
                following.append((provider, query, fetch, resolve, next_cursor))
        jobs = following
        if not jobs:
            break


def get_candidate(folder, row, previous, sources):
    suffix = IMAGE_SUFFIXES[row["mime"]]
    identity = hashlib.sha256(row["original_url"].encode()).hexdigest()[:16]
    path = folder / "images" / (row["source_id"].replace(":", "-") + "-" + identity + suffix)
    new_file = not path.exists()
    if new_file:
        sources.download(row, path)
    exact, dhash, mirror, _ = check_original(path, row)
    relative = path.relative_to(folder).as_posix()
    if previous.get("file") == relative and previous.get("sha256") != exact:
        raise InvalidOriginal("Cached original does not match its prior SHA-256.")
    row.update(file=relative, sha256=exact, dhash=dhash, mirror=mirror)
    return new_file


def acquire_external(folder, intake, approved, sources, *, per_query=8, queries=None, max_pages=2,
                     candidate_budget=24, manual_urls=None, pool="development", scorer=None):
    """Collect metadata-supported proposals within per-class budgets and screen against protected inputs."""
    if not 1 <= per_query <= 20 or not 1 <= max_pages <= 10:
        raise ValueError("Choose 1–20 hits per page and 1–10 pages per search.")
    if pool == "test" and scorer is not None:
        raise ValueError("Independent test discovery requires manual-only selection without a semantic model.")
    queries = QUERIES if queries is None else queries
    manual_urls = manual_urls or {}
    buckets = list(dict.fromkeys([*queries, *manual_urls]))
    overrides = candidate_budget if isinstance(candidate_budget, dict) else dict.fromkeys(buckets, candidate_budget)
    budgets = {name: overrides.get(name, 24) for name in buckets}
    if ((set(buckets) | set(overrides)) - SEARCH.keys()
            or any(type(value) is not int or value < 1 for value in budgets.values())):
        raise ValueError("Set a positive candidate budget for valid search classes or scene groups.")
    references = reference_rows(approved, intake)
    threshold = read_yaml(CONFIG)["near_threshold"]
    pool_kind(folder, pool)
    (folder / "images").mkdir(exist_ok=True)
    catalog_path = folder / "catalog.json"
    catalog = {row["source_id"]: row for row in read_json_or(catalog_path, [])}
    rejected = read_json_or(folder / "rejected_candidates.json", {})
    originals_path = folder / "rejected_originals.json"
    invalid_originals = read_json_or(originals_path, {})
    rights_unavailable = set(read_json_or(folder / "publisher_rechecks_needed.json", []))
    issues = Counter()
    transfers = Counter()
    unavailable = set()
    for name in buckets:
        variants = queries.get(name, ())
        if isinstance(variants, str):
            variants = [variants]
        matches = {row["source_id"] for row in catalog.values() if row["source_id"] not in rejected
                   and row["source_id"] not in rights_unavailable
                   and name in row["queries"] and row.get("eligible")
                   and not metadata_issue(name, row, manual=name in row.get("manual_queries", []))}
        supplied = (("manual_publisher", "user_selected_publisher_page", sources.from_publisher, url)
                    for url in manual_urls.get(name, ()))
        discovered = (search_candidates(sources, name, variants, per_query, max_pages, issues, unavailable,
                                        lambda: len(matches) < budgets[name]) if variants else ())
        seen = set()
        for provider, phrase, resolve, hit in chain(supplied, discovered):
            manual = provider == "manual_publisher"
            if not manual and len(matches) >= budgets[name]:
                break
            try:
                row = dict(resolve(hit))
            except (KeyError, TypeError, OSError, ValueError) as error:
                issues[name, provider, "publisher_rights_or_metadata", str(error)] += 1
                if provider in {"wikimedia", "wikimedia_category"} and hit.get("pageid"):
                    rights_unavailable.add(f"commons:{hit['pageid']}")
                continue
            source_id = row["source_id"]
            rights_unavailable.discard(source_id)
            if source_id in rejected:
                issues[name, provider, "reviewer_exclusion", "Previously rejected source ID"] += 1
                continue
            issue = metadata_issue(name, row, manual=manual)
            if issue:
                issues[name, provider, "metadata_relevance", issue] += 1
                continue
            previous = catalog.get(source_id, {})
            seen_key = (source_id, provider, row["original_url"])
            if seen_key in seen:
                continue
            seen.add(seen_key)
            if row["original_url"] in invalid_originals:
                issues[name, provider, "original", invalid_originals[row["original_url"]]] += 1
                continue
            try:
                new_file = get_candidate(folder, row, previous, sources)
            except (KeyError, TypeError, OSError, ValueError, Image.DecompressionBombError) as error:
                issues[name, provider, "original", str(error)] += 1
                if isinstance(error, InvalidOriginal):
                    invalid_originals[row["original_url"]] = str(error)
                continue
            transfers["downloaded_this_run" if new_file else "verified_cache_hits"] += 1
            row.update(queries=sorted({name, *previous.get("queries", [])}),
                       manual_queries=sorted(({name} if manual else set()) | set(previous.get("manual_queries", []))),
                       query_evidence={**previous.get("query_evidence", {}), name: phrase},
                       discovered_by=sorted({provider, *previous.get("discovered_by", [])}))
            catalog[source_id] = row
            matches.add(source_id)
    records = []
    for row in catalog.values():
        row.pop("semantic", None)
        row.setdefault("description", "")
        row.setdefault("publisher_categories", [])
        row["rights_status"] = "publisher_checked_human_pending"
        if row["source_id"] in rejected:
            row.update(eligible=False, reason="reviewer_rejected")
            continue
        if row["source_id"] in rights_unavailable:
            row.update(eligible=False, reason="publisher_recheck_needed", rights_status="publisher_recheck_needed")
            continue
        if row["original_url"] in invalid_originals:
            row.update(eligible=False, reason="invalid_original")
            continue
        try:
            actual, _, _, _ = check_original(inside(folder, row["file"]), row)
            check_provenance(row, actual, reviewed=False)
        except (KeyError, TypeError, OSError, ValueError, Image.DecompressionBombError) as error:
            issues["cached", row["source_id"], "original", str(error)] += 1
            row.update(eligible=False, reason="invalid_cached_original")
            continue
        row.setdefault("discovery_targets", [])
        row["discovery_targets"] = sorted(set(row["discovery_targets"]) | set(row["queries"]))
        row["queries"] = [name for name in row["discovery_targets"] if name in SEARCH
                          and not metadata_issue(name, row, manual=name in row.get("manual_queries", []))]
        if not row["queries"]:
            row.update(eligible=False, reason="publisher_metadata_lacks_object_evidence")
            continue
        row.update(eligible=True, reason="pending_visual_and_rights_review")
        records.append(row)
    audit = screen_duplicates(records, references, threshold)
    write_json(originals_path, invalid_originals)
    write_json(folder / "publisher_rechecks_needed.json", sorted(rights_unavailable))
    write_json(catalog_path, list(catalog.values()))
    if scorer is not None:
        rank_candidates(folder, records, scorer)
        write_json(catalog_path, list(catalog.values()))
    return write_acquisition_reports(folder, catalog, audit, issues, transfers, len(references), pool, scorer, unavailable)


def write_acquisition_reports(folder, catalog, audit, issues, transfers, reference_count, pool, scorer, unavailable):
    catalog = list(catalog.values())
    write_csv(folder / "candidates.csv", METADATA_FIELDS, [
        {key: ";".join(row.get(key, [])) if key in {"discovered_by", "queries", "publisher_categories"} else row.get(key, "")
         for key in METADATA_FIELDS} for row in catalog
    ])
    write_csv(folder / "overlaps.csv", ("source_id", "match", "reference_ids", "representative"), audit)
    write_csv(folder / "screening_issues.csv", ("query", "catalog", "stage", "reason", "count"), [
        dict(query=query, catalog=provider, stage=stage, reason=reason, count=count)
        for (query, provider, stage, reason), count in sorted(issues.items())
    ])
    scores = [dict(score, source_id=row["source_id"], target=name, flags=";".join(score["flags"]))
              for row in catalog for name, score in row.get("semantic", {}).items()]
    write_csv(folder / "semantic_relevance.csv", ("source_id", "target", "target_score", "strongest_alternative",
                                                   "alternative_score", "margin", "flags"), scores)
    eligible = [row for row in catalog if row.get("eligible")]
    counts = Counter(name for row in eligible for name in row["queries"])
    ranked = Counter(row["target"] for row in scores if row["margin"] > 0 and not row["flags"])
    states = Counter(row.get("reason", "") for row in catalog if not row.get("eligible"))
    coverage = {name: {"eligible_proposals": counts[name], "positively_ranked": ranked[name] if scorer else None,
                       "gap_to_15_eligible": max(0, DEVELOPMENT_MINIMUM - counts[name]) if pool == "development" else None,
                       "gap_to_15_positively_ranked": (max(0, DEVELOPMENT_MINIMUM - ranked[name])
                                                       if pool == "development" and scorer else None)}
                for name in CLASSES}
    write_csv(folder / "class_coverage.csv", ("class", *next(iter(coverage.values()))), [
        {"class": name, **stats} for name, stats in coverage.items()
    ])
    sheets = contact_sheets(folder / "contact_sheets", catalog)
    issue_stages = Counter()
    for (_, _, stage, _), count in issues.items():
        issue_stages[stage] += count
    summary = dict(pool=pool, downloaded=len(catalog), downloaded_this_run=transfers["downloaded_this_run"],
                   downloaded_by_publisher=dict(Counter(row["source_id"].split(":", 1)[0] for row in catalog)),
                   verified_cache_hits=transfers["verified_cache_hits"], eligible=len(eligible),
                   reference_images=reference_count, collection_targets=TARGETS,
                   class_coverage=coverage, eligible_query_hits=dict(counts),
                   issues_by_stage=dict(issue_stages),
                   deferred_catalogs=sorted(unavailable),
                   publisher_rights_or_metadata_failures=issue_stages["publisher_rights_or_metadata"],
                   excluded_by_reason=dict(states), duplicate_matches=dict(Counter(row["match"] for row in audit)),
                   semantic=dict(model=scorer.identity if scorer else None, scored_proposals=len(scores),
                                 flagged_proposals=sum(bool(row["flags"]) for row in scores)),
                   warning="Photo and rights review is required. Query matches and semantic scores are not annotation evidence.",
                   sheets_by_class=sheets, contact_sheets=[path for entries in sheets.values() for path in entries])
    write_json(folder / "summary.json", summary)
    return summary


def saved_development_shortlist(folder, selection):
    """Recover train/val choices and lineage from an existing verified-source package."""
    from scripts.external_drive_import import IMPORT_DIR

    pool_kind(folder, "development")
    catalog = {row["source_id"]: row for row in read_json_or(folder / "catalog.json", [])}
    rejected = read_json_or(folder / "rejected_candidates.json", {})
    quarantine = quarantined_photos(folder / IMPORT_DIR / PINTEREST_QUARANTINE)
    forbidden = {row["sha256"] for row in quarantine.values()}
    decisions, groups = {}, {}
    checked = []
    for role in ("train", "val"):
        target = selection / f"external_{role}" / "selection.json"
        if not target.exists():
            continue
        package = read_json_or(target, {})
        if package.get("schema") != 1 or package.get("role") != role:
            raise ValueError(f"Invalid saved {role} selection: {target}")
        decisions[role] = []
        for photo in package["photos"]:
            record = photo["provenance"]
            identifier = record["source_id"]
            candidate = catalog.get(identifier, {})
            if (not candidate.get("eligible") or identifier in rejected or identifier in groups
                    or record["sha256"] in forbidden or candidate.get("sha256") != record["sha256"]):
                raise ValueError(f"Saved selection needs review against the current eligible catalog: {identifier}")
            exact, dhash, mirror, _ = check_original(inside(target.parent, photo["file"]), candidate)
            lineage_groups = check_provenance(record, exact)
            decisions[role].append(identifier)
            groups[identifier] = dict(capture_session=photo["capture_session"], product_groups=photo["product_groups"],
                                      source_series=record.get("source_series", ""))
            checked.append(dict(id=identifier, role=role, split=role, dataset=EXTERNAL_SOURCE,
                                sha256=exact, dhash=dhash, mirror=mirror, baseline_group="", original_id=identifier,
                                source_lineage=lineage_groups, capture_session=photo["capture_session"],
                                product_groups=photo["product_groups"]))
    if not groups:
        raise ValueError("Choose a folder containing an existing C2 development selection.")
    for cluster in group_rows(checked, read_yaml(CONFIG)["near_threshold"]):
        if len({row["role"] for row in cluster}) > 1:
            raise ValueError("Saved selection crosses roles within a leakage group: " + ", ".join(row["id"] for row in cluster))
    return decisions, groups


def package_selection(folder, output, decisions, *, reviewer, reviewed_on, groups=None, include_drive=True):
    """Accept explicit photo IDs after visual and publisher-page review and create private role packages."""
    from scripts.external_drive_import import IMPORT_DIR, eligible_drive_candidates

    if not reviewer.strip():
        raise ValueError("Identify the visual and rights reviewer.")
    checked_on = date.fromisoformat(reviewed_on).isoformat()
    if not decisions or set(decisions) - set(CUSTOM_ROLES):
        raise ValueError("Assign selected source IDs to train, val or test.")
    mode = pool_kind(folder)
    selected_roles = {role for role, identifiers in decisions.items() if identifiers}
    if (mode == "test" and selected_roles != {"test"}) or (mode == "development" and "test" in selected_roles):
        raise ValueError("Independent test photos must come from a separate manual-only test pool.")
    groups = groups or {}
    rejected = read_json_or(folder / "rejected_candidates.json", {})
    catalog = {row["source_id"]: row for row in read_json_or(folder / "catalog.json", [])}
    quarantine = quarantined_photos(folder / IMPORT_DIR / PINTEREST_QUARANTINE)
    forbidden = {row["sha256"] for row in quarantine.values()}
    if mode == "development" and include_drive:
        catalog.update(eligible_drive_candidates(folder))
    selected, packages = [], defaultdict(list)
    assigned, publisher_ids = set(), set()
    for role, identifiers in decisions.items():
        for identifier in identifiers:
            candidate = catalog.get(identifier, {})
            if identifier in assigned or identifier in rejected or not candidate.get("eligible"):
                raise ValueError(f"Select each eligible candidate at most once: {identifier}")
            if candidate["sha256"] in forbidden:
                raise ValueError(f"Photo is quarantined for unverified usage rights: {identifier}")
            if role == "test" and candidate.get("semantic"):
                raise ValueError(f"Independent test photo was model-ranked: {identifier}")
            if candidate["source_id"] in publisher_ids:
                raise ValueError(f"Choose only one entry per publisher photo: {candidate['source_id']}")
            assigned.add(identifier)
            publisher_ids.add(candidate["source_id"])
            override = groups.get(identifier, {})
            if set(override) - {"capture_session", "product_groups", "source_series"}:
                raise ValueError(f"Unknown group field for {identifier}")
            record = {key: candidate[key] for key in (*PROVENANCE_FIELDS, "mime")}
            record.update(description=candidate.get("description", ""),
                          publisher_categories=candidate.get("publisher_categories", []))
            if "drive_review" in candidate:
                record["drive_review"] = candidate["drive_review"]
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
