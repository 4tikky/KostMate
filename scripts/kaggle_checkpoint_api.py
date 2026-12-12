"""Isolated worker for Kaggle's supported Dataset API. Outputs small, sanitized JSON only."""

import contextlib
import io
import json
import logging
import os
import re
import sys


def call(operation, dataset, args):
    from kaggle import api
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    owner, slug = dataset.split("/")
    request = ApiGetDatasetRequest()
    request.owner_slug, request.dataset_slug = owner, slug
    with api.build_kaggle_client() as client:
        details = client.datasets.dataset_api_client.get_dataset(request)
    if details.is_private is not True or details.current_version_number < 1:
        return {"error": "Expected an existing private Dataset."}
    if operation == "state":
        versions = []
        for version in details.versions:
            match = re.fullmatch(r"KostMate persistent checkpoint recovery-(v2n_finetuned|v2s_comparison)-e\d{3}-[a-f0-9]{32}",
                                 version.version_notes)
            if match:
                versions.append({"version": version.version_number, "model": match[1]})
        return {"version": details.current_version_number, "recovery_versions": versions}
    if operation == "list":
        listing = api.dataset_list_files(f"{dataset}/{int(args[0])}", page_size=20)
        if listing.error_message or listing.next_page_token:
            return {"error": "Could not list the dedicated checkpoint version."}
        return {"files": [item.name for item in listing.files]}
    if operation == "download":
        api.dataset_download_file(f"{dataset}/{int(args[0])}", args[1], path=args[2], force=True, quiet=True, unzip=True)
        return {"ok": True}
    if operation == "upload":
        response = api.dataset_create_version(args[0], args[1], quiet=True, convert_to_csv=False,
                                              delete_old_versions=False)
        if response is None or response.status.lower() != "ok" or response.invalid_tags:
            return {"error": "Kaggle did not confirm the version submission."}
        return {"ok": True}
    raise ValueError("Unknown checkpoint action.")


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
                status = getattr(getattr(error, "response", None), "status_code", None)
                result = {"error": f"Kaggle API {type(error).__name__}" + (f" (HTTP {status})" if isinstance(status, int) else "")}
    print(json.dumps(result))
