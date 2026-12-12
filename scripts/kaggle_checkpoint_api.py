"""Isolated worker for Kaggle's supported Dataset API. Outputs small, sanitized JSON only."""

import contextlib
import io
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile, is_zipfile


def status_label(value):
    label = str(value or "").casefold()
    return label if re.fullmatch(r"[a-z][a-z0-9_-]{0,25}", label) else "unknown"


def read_exact(api, reference, name, folder):
    """Accept the requested file or Kaggle's single-file transport wrapper."""
    relative = PurePosixPath(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or "\\" in name:
        return {"error": "invalid_relative_filename"}
    target = folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    before = set(target.parent.iterdir())
    api.dataset_download_file(reference, name, path=str(folder), force=True, quiet=True, unzip=False)
    wrapped = target.with_name(target.name + ".zip")
    if target.is_file():
        return {"ok": True, "transport": "direct"}
    assumed_wrapper = wrapped.is_file()
    if not assumed_wrapper:
        # The SDK names files from the signed response URL, which can differ from the requested name.
        downloaded = [path for path in set(target.parent.iterdir()) - before if path.is_file() and not path.is_symlink()]
        if len(downloaded) != 1:
            return {"error": "unexpected_download_filename"}
        wrapped = downloaded[0]
        if not is_zipfile(wrapped):
            wrapped.rename(target)
            return {"ok": True, "transport": "renamed"}
    with ZipFile(wrapped) as archive:
        entries = archive.infolist()
        if (len(entries) == 1 and Path(entries[0].filename).name == target.name
                and 0 < entries[0].file_size <= 270 * 1024 * 1024):
            with archive.open(entries[0]) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
        elif assumed_wrapper:
            return {"error": "invalid_single_file_wrapper"}
    if target.exists():
        wrapped.unlink()
        return {"ok": True, "transport": "wrapped"}
    wrapped.rename(target)
    return {"ok": True, "transport": "renamed"}


def call(operation, dataset, args):
    from kaggle import api
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    owner, slug = dataset.split("/")
    request = ApiGetDatasetRequest()
    request.owner_slug, request.dataset_slug = owner, slug
    with api.build_kaggle_client() as client:
        details = client.datasets.dataset_api_client.get_dataset(request)
    if details.is_private is not True or details.current_version_number < 1:
        return {"error": "existing_private_dataset_required"}
    if operation in {"state", "diagnose"}:
        versions = []
        for version in details.versions:
            match = re.fullmatch(r"KostMate persistent checkpoint (recovery-(v2n_finetuned|v2s_comparison)-e\d{3}-[a-f0-9]{32})",
                                 version.version_notes)
            item = {"version": version.version_number, "status": status_label(version.status)}
            if match:
                item.update(artifact=match[1], model=match[2])
            versions.append(item)
        result = {"version": details.current_version_number, "recovery_versions": versions}
        if operation == "diagnose":
            try:
                result["dataset_status"] = status_label(api.dataset_status(dataset))
            except Exception as error:
                result["dataset_status_error"] = error_code(error)
        return result
    if operation == "list":
        listing = api.dataset_list_files(f"{dataset}/{int(args[0])}", page_size=20)
        if listing.error_message or listing.next_page_token:
            return {"error": "file_listing_incomplete"}
        return {"files": [item.name for item in listing.files]}
    if operation == "download":
        return read_exact(api, f"{dataset}/{int(args[0])}", args[1], Path(args[2]))
    if operation == "upload":
        response = api.dataset_create_version(args[0], args[1], quiet=True, convert_to_csv=False,
                                              delete_old_versions=False)
        if response is None:
            return {"error": "no_upload_acknowledgement"}
        if response.status.lower() != "ok" or response.invalid_tags:
            return {"error": "upload_rejected", "status": status_label(response.status)}
        query = parse_qs(urlsplit(response.url).query)
        hint = query.get("datasetVersionNumber", [""])[0]
        if re.fullmatch(r"\d{1,9}", hint):
            return {"ok": True, "version": int(hint)}
        return {"ok": True}
    raise ValueError("Unknown checkpoint action.")


def error_code(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    return {"kind": type(error).__name__, "http_status": status if isinstance(status, int) else None}


if __name__ == "__main__":
    # The SDK may emit authentication guidance, HTTP response details or signed URLs.
    logging.disable(logging.CRITICAL)
    if not os.environ.get("KAGGLE_API_TOKEN"):
        result = {"error": "The Kaggle access token is missing."}
    else:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                result = call(sys.argv[1], sys.argv[2], sys.argv[3:])
            except (Exception, SystemExit) as error:
                result = {"error": "sdk_request_failed", **error_code(error)}
    print(json.dumps(result))
