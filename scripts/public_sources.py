"""Discover public detection releases and cache approved downloads without logging credentials."""

import base64
import csv
import json
import re
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

from scripts.clean_annotations import checked_classes, split_pairs
from scripts.common import SPLITS, SUFFIXES, read_yaml
from scripts.download_datasets import api
from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.restore_datasets import validate_archive

COCO_ARCHIVE = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
OPEN_IMAGES = {
    "classes.csv": "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv",
    "boxes.csv": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "images.csv": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
}
OI_NAMES = {"Apple": "apple", "Egg (Food)": "egg", "Milk": "milk", "Lipstick": "lipstick",
            "Toothbrush": "toothbrush", "Bread": "bread", "Banana": "banana"}
COCO_NAMES = {name: name for name in ("apple", "banana", "toothbrush")}


def https(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("An HTTPS source without embedded credentials is required.")
    return parsed.hostname


def request(url, headers=None, params=None, *, stream=False):
    host = https(url)
    try:
        # HTTPS redirects only. Check each location before following it.
        for _ in range(6):
            reply = requests.get(url, stream=stream, params=params, headers=headers, timeout=(12, 90),
                                 allow_redirects=False)
            if not reply.is_redirect:
                return reply
            from urllib.parse import urljoin
            redirect = urljoin(reply.url, reply.headers["Location"])
            reply.close()
            https(redirect)
            if params:
                raise ValueError("An unexpected metadata API redirect was rejected.")
            url = redirect
    except requests.RequestException as error:
        tunnel = re.search(r"Tunnel connection failed: (\d{3})", str(error)) if isinstance(error, requests.exceptions.ProxyError) else None
        detail = f" (CONNECT HTTP {tunnel[1]})" if tunnel else ""
        raise ValueError(f"{host}: {type(error).__name__}{detail}") from None
    raise ValueError(f"{host}: too many redirects")


def download(url, output, identity, checksum=None):
    """Resume a partial file with a strong ETag; validate local completed copies by SHA-256."""
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    state_path = output.with_name(output.name + ".transfer.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if output.exists():
        actual = digest(output)
        if (state.get("identity") != identity or state.get("sha256") != actual or checksum and actual != checksum):
            raise ValueError(f"Cached file has no matching receipt or checksum: {output.name}")
        return output

    def header_state():
        offset = partial.stat().st_size if partial.exists() and state.get("identity") == identity else 0
        etag = state.get("etag")
        if offset and etag and not etag.startswith("W/"):
            return offset, {"Accept-Encoding": "identity", "Range": f"bytes={offset}-", "If-Range": etag}
        return 0, {"Accept-Encoding": "identity"}

    offset, headers = header_state()
    reply = request(url, headers, stream=True)
    if offset and reply.status_code == 416:
        reply.close()
        offset = 0
        reply = request(url, {"Accept-Encoding": "identity"}, stream=True)
    with reply:
        status, etag = reply.status_code, reply.headers.get("ETag")
        if status == 206 and offset:
            interval = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", reply.headers.get("Content-Range", ""))
            if not interval or int(interval[1]) != offset or etag != state.get("etag"):
                raise ValueError("The resumed response did not match the cached partial file.")
            total = int(interval[3])
            mode = "ab"
        elif status == 200:
            mode = "wb"
            total = int(reply.headers["Content-Length"]) if "Content-Length" in reply.headers else None
        else:
            raise ValueError(f"{https(url)}: HTTP {status}")
        # Invalidate old bytes before recording identity for a restarted transfer.
        with partial.open(mode) as stream:
            write_json(state_path, {"identity": identity, "etag": etag})
            try:
                for block in reply.iter_content(chunk_size=1024 * 1024):
                    stream.write(block)
            except requests.RequestException as error:
                raise ValueError(f"{https(url)}: interrupted download ({type(error).__name__})") from None
    if total is not None and partial.stat().st_size != total:
        raise ValueError(f"Partial download retained for {output.name}")
    actual = digest(partial)
    if checksum and actual != checksum:
        partial.unlink()
        raise ValueError(f"Downloaded SHA-256 mismatch: {output.name}")
    partial.rename(output)
    write_json(state_path, {"identity": identity, "sha256": actual})
    return output


def extract(archive, output):
    seal = output / ".archive-sha256"
    expected = digest(archive)
    if output.exists():
        if not seal.is_file() or seal.read_text().strip() != expected:
            raise ValueError(f"Existing extraction does not match its archive: {output.name}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=output.parent) as temporary:
        stage = Path(temporary)
        with ZipFile(archive) as bundle:
            validate_archive(bundle, stage)
            bundle.extractall(stage)
        (stage / seal.name).write_text(expected + "\n")
        stage.rename(output)
    return output


def universe_data(html):
    script = re.search(r'<script[^>]+id="__SSR_DATA__"[^>]*>(.*?)</script>', html, re.S)
    token = script and re.search(r'atob\("([\w+/=]+)', script[1])
    if not token:
        raise ValueError("Universe listing metadata is unavailable on this page.")
    value = token[1]
    return json.loads(base64.b64decode(value + "=" * (-len(value) % 4)))


def search_universe(query, limit=10):
    with request("https://universe.roboflow.com/search", params={"q": query}) as reply:
        if reply.status_code != 200:
            raise ValueError(f"Universe search for {query}: HTTP {reply.status_code}")
        cards = universe_data(reply.text).get("projectCardsData")
    if not isinstance(cards, dict):
        raise ValueError("Universe search results changed format.")
    return [{"project": f"{row['workspace']['url']}/{row['url']}", "owner": row["workspace"]["name"],
             "classes_preview": row.get("classes", ""), "project_images": row.get("images")}
            for row in cards.values() if any(chip.get("id") == "object-detection" for chip in row.get("chips", ()))
            and (row.get("workspace") or {}).get("url") and row.get("url")][:limit]


def roboflow_metadata(project, key, version=None):
    if not re.fullmatch(r"[\w-]+/[\w-]+", project):
        raise ValueError("Select a Universe workspace/project slug.")
    url = "https://universe.roboflow.com/" + project
    result = {"url": url, "project": project, "versions": [], "license": "", "owner": project.split("/")[0]}
    # Public project pages give discovery evidence even if the API key cannot see an external project.
    try:
        with request(url) as reply:
            if reply.status_code != 200:
                raise ValueError(f"Universe project page: HTTP {reply.status_code}")
            data = universe_data(reply.text)
        sidebar = data.get("projectSidebar") or {}
        card = sidebar.get("project") or {}
        result.update(owner=(sidebar.get("workspace") or {}).get("name") or result["owner"],
                      license=card.get("license") or "", license_url=card.get("licenseLink") or "",
                      versions=sorted({v for v in card.get("versions", []) if type(v) is int}),
                      type=card.get("type"), images=card.get("images"), classes=card.get("classes"))
    except ValueError as error:
        result["page_status"] = str(error)
    if key:
        try:
            payload = api(project, key)
            card = payload.get("project", {})
            result.update({"versions": sorted({int(str(v.get("id")).rsplit("/", 1)[-1])
                                               for v in payload.get("versions", []) if isinstance(v, dict)
                                               and str(v.get("id")).rsplit("/", 1)[-1].isdecimal()}),
                           "images": card.get("images"), "classes": card.get("classes"),
                           "type": card.get("type"), "license": card.get("license") or result["license"]})
            if version is not None:
                if type(version) is not int or version < 1 or version not in result["versions"]:
                    raise ValueError("Selected version was not verified by the project API.")
                detail = api(f"{project}/{version}", key).get("version", {})
                if not detail:
                    raise ValueError("Roboflow version metadata unavailable.")
                result["version"] = version
                result["release"] = {name: detail.get(name) for name in ("images", "splits", "augmentation", "preprocessing")
                                     if name in detail}
        except ValueError as error:
            if version is not None:
                raise
            result["api_status"] = str(error)
    elif version is not None:
        raise ValueError("A Roboflow API key is required to verify a selected release.")
    return result


def roboflow_archive(metadata, key, storage):
    project, version = metadata["project"], metadata["version"]
    output = storage / "export.zip"
    identity = f"roboflow:{project}:{version}:yolov8"
    if output.exists():
        # Completed cache is checked independently of short-lived signed URLs.
        return download(metadata["url"], output, identity)
    for _ in range(12):
        reply = api(f"{project}/{version}/yolov8", key)
        link = reply.get("export", {}).get("link")
        if link:
            return download(link, output, identity)
        if reply.get("ready") is not False:
            break
        time.sleep(5)
    raise ValueError("Roboflow YOLO export was unavailable.")


def box_xyxy(left, top, right, bottom):
    values = tuple(float(v) for v in (left, top, right, bottom))
    from math import isfinite
    if not all(isfinite(v) for v in values):
        raise ValueError("Non-finite box coordinate.")
    left, top, right, bottom = values
    if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
        raise ValueError("Box coordinates are outside their normalized image or degenerate.")
    return ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)


def roboflow_layout(folder):
    manifests = list(folder.rglob("data.yaml"))
    if len(manifests) != 1:
        raise ValueError("Roboflow ZIP must have one YOLO data.yaml.")
    manifest = manifests[0]
    return manifest.parent, checked_classes(read_yaml(manifest), manifest)


def roboflow_candidates(folder):
    from scripts.preparation_groups import lineage
    from scripts.validate_annotations import inspect_labels

    root, names = roboflow_layout(folder)
    pairs = [pair for _, _, items, _ in split_pairs(root) for pair in items]
    # A second common YOLO layout uses images/<split> and labels/<split>.
    for split in SPLITS:
        images = root / "images" / split
        labels = root / "labels" / split
        pairs.extend((path, labels / path.relative_to(images).with_suffix(".txt"))
                     for path in sorted(images.rglob("*"))
                     if path.is_file() and path.suffix.lower() in SUFFIXES)
    for path, label in pairs:
        relative = path.relative_to(folder).as_posix()
        keys, augmented, family, _ = lineage({"path": path, "image": relative, "dataset": ""}, {})
        original = family[-1]
        session = str(keys[0][1][-1]) if keys else original
        records, issues, _ = inspect_labels(label, names, allow_polygons=True)
        yield dict(id=relative, original=original, session=session, path=path,
                   lineage="known_augmented" if augmented else "unverified",
                   boxes=[(names[row.box[0]], *row.box[1:]) for row in records],
                   flags=["invalid_or_empty_annotation"] if issues else [], label_issues=issues)


def coco_candidates(instances, approved_licenses, split="val2017"):
    if split not in {"train2017", "val2017"}:
        raise ValueError("Choose the official COCO train2017 or val2017 split.")
    document = json.loads(instances.read_text(encoding="utf-8"))
    categories = {row["id"]: row["name"] for row in document["categories"] if row["name"] in COCO_NAMES}
    licenses = {row["id"]: row for row in document["licenses"]}
    if not approved_licenses or set(approved_licenses) - set(licenses):
        raise ValueError("Enter reviewed COCO image license IDs from the official metadata.")
    images = {row["id"]: row for row in document["images"] if row["license"] in approved_licenses}
    grouped = defaultdict(list)
    for ann in document["annotations"]:
        if ann["image_id"] in images and ann["category_id"] in categories:
            grouped[ann["image_id"]].append(ann)
    for identifier, items in grouped.items():
        photo = images[identifier]
        width, height = photo["width"], photo["height"]
        boxes, flags = [], set()
        for row in items:
            name = categories[row["category_id"]]
            if row.get("iscrowd"):
                if name in COCO_NAMES:
                    flags.add("target_crowd")
                continue
            x, y, w, h = row["bbox"]
            try:
                box = box_xyxy(max(0, x) / width, max(0, y) / height,
                               min(width, x + w) / width, min(height, y + h) / height)
            except (ValueError, ZeroDivisionError):
                if name in COCO_NAMES:
                    flags.add("invalid_target_box")
                continue
            boxes.append((name, *box))
        name = f"{identifier:012d}.jpg"
        license_row = licenses[photo["license"]]
        yield dict(id=str(identifier), original=str(identifier), session=str(identifier), lineage="unverified", boxes=boxes,
                   url=f"https://images.cocodataset.org/{split}/" + name, flags=sorted(flags), extension=".jpg",
                   rights={"license": license_row["name"], "license_url": license_row["url"],
                           "attribution_url": photo.get("flickr_url", "")}, dimensions=(width, height))


def open_images_candidates(directory, approved_licenses):
    with (directory / "classes.csv").open(newline="", encoding="utf-8-sig") as stream:
        names = dict(csv.reader(stream))
    grouped, flags = defaultdict(list), defaultdict(set)
    with (directory / "boxes.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = names.get(row["LabelName"], "")
            if name not in OI_NAMES:
                continue
            key = row["ImageID"]
            if row["IsGroupOf"] == "1" or row.get("IsDepiction") == "1":
                flags[key].add("target_group_or_depiction")
                continue
            try:
                coords = box_xyxy(row["XMin"], row["YMin"], row["XMax"], row["YMax"])
            except ValueError:
                flags[key].add("invalid_target_box")
                continue
            grouped[key].append((name, *coords))
    if not approved_licenses:
        raise ValueError("Enter approved Open Images per-photo license URLs.")
    compare = lambda value: value.replace("http://", "https://", 1).rstrip("/")
    approved = {compare(value) for value in approved_licenses}
    with (directory / "images.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            identifier = row["ImageID"]
            if identifier not in grouped or compare(row["License"]) not in approved:
                continue
            # Boxes and image orientation can disagree on manually rotated entries.
            mark = set(flags[identifier])
            if row.get("Rotation", "").strip() not in {"", "0", "0.0"}:
                mark.add("rotation_review")
            if not re.fullmatch(r"[0-9a-f]{16}", identifier):
                raise ValueError("Invalid Open Images ID.")
            yield dict(id=identifier, original=identifier, session=identifier, lineage="unverified",
                       boxes=grouped[identifier], flags=sorted(mark), extension=".jpg",
                       url=f"https://open-images-dataset.s3.amazonaws.com/validation/{identifier}.jpg",
                       rights={"license_url": row["License"], "attribution": row.get("Author", ""),
                               "attribution_url": row.get("OriginalLandingURL", "")})
