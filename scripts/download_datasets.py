"""Inspect Roboflow metadata and acquire explicitly reviewed YOLO exports."""
import argparse
import os
import re
import shutil
import stat
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

from scripts.common import RAW, SOURCES, read_yaml

REVIEW = ("version", "license", "attribution", "version_evidence", "license_evidence")


def extract_zip(archive, destination):
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            path = (destination / member.filename).resolve()
            if not path.is_relative_to(destination.resolve()) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Unsafe archive path")
        zipped.extractall(destination)


def fetch(url, params=None, stream=False):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username:
        raise ValueError("Expected an HTTPS endpoint without user info")
    try:
        response = requests.get(url, params=params, timeout=(15, 120), stream=stream,
                                allow_redirects=params is None)
    except requests.RequestException as error:
        description = type(error).__name__
        if isinstance(error, requests.exceptions.ProxyError):
            match = re.search(r"Tunnel connection failed: (\d{3})", str(error))
            if match:
                description += f" (CONNECT HTTP {match.group(1)})"
        raise ValueError(f"{parsed.hostname}: {description}") from None
    if response.status_code not in (200, 202):
        response.close()
        raise ValueError(f"{parsed.hostname}: HTTP {response.status_code}")
    return response


def api(path, key):
    with fetch(f"https://api.roboflow.com/{path}", {"api_key": key}) as response:
        try:
            return response.json()
        except requests.exceptions.JSONDecodeError:
            raise ValueError("Roboflow returned invalid JSON") from None


def reviewed(source):
    return (type(source.get("version")) is int and source["version"] > 0
            and all(source.get(field) for field in REVIEW))


def acquire(source, root, key, metadata_only):
    destination = root / source["id"]
    if destination.exists() and not metadata_only:
        print(f'{source["id"]}: existing local files preserved')
        return
    path = urlsplit(source["url"]).path.strip("/")
    if not re.fullmatch(r"[\w-]+/[\w-]+", path):
        raise ValueError("Unexpected Universe project path")
    project = api(path, key)
    versions = project.get("versions", [])
    ids = {str(row.get("id", "")).rsplit("/", 1)[-1] for row in versions if isinstance(row, dict)}
    print(f'{source["id"]}: project API accessible. Numeric version IDs: '
          f'{", ".join(sorted(value for value in ids if value.isdecimal())) or "not listed"}')
    if metadata_only:
        return
    if not reviewed(source):
        raise ValueError("Version, license, attribution and evidence need source review")
    version = str(source["version"])
    if ids and version not in ids:
        raise ValueError("Selected version absent from project metadata")
    detail = api(f"{path}/{version}", key)
    if not detail.get("version"):
        raise ValueError("Version metadata unavailable")
    for _ in range(12):
        result = api(f"{path}/{version}/yolov8", key)
        link = result.get("export", {}).get("link")
        if link:
            break
        if result.get("ready") is not False:
            raise ValueError("Roboflow export link unavailable")
        time.sleep(5)
    else:
        raise ValueError("Roboflow export still preparing after 60 seconds")
    with tempfile.TemporaryDirectory(dir=root, prefix=".export-") as temp:
        temp = Path(temp)
        archive = temp / "export.zip"
        with fetch(link, stream=True) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response.raw, stream)
        extracted = temp / "dataset"
        extracted.mkdir()
        extract_zip(archive, extracted)
        if not list(extracted.rglob("data.yaml")):
            raise ValueError("YOLO export has no data.yaml")
        extracted.rename(destination)
    print(f'{source["id"]}: acquired version {version} as YOLO bounding boxes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        parser.exit(2, "Set ROBOFLOW_API_KEY securely before using the API.\n")
    args.raw.mkdir(parents=True, exist_ok=True)
    failed = False
    for source in read_yaml(args.sources)["sources"]:
        try:
            acquire(source, args.raw, key, args.metadata_only)
        except (ValueError, OSError) as error:
            print(f'{source["id"]}: {error}')
            failed = True
        except Exception as error:
            # Some transport errors include the signed URL in their message.
            print(f'{source["id"]}: {type(error).__name__}')
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
