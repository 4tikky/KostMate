"""Run the source adapters and stage reviewed custom test and diagnostic bundles."""

import re
from pathlib import Path

from scripts.prepare_dataset import digest
from scripts.prepare_v2 import LICENSES, MANIFEST, box_scene, checked_boxes, image_info, rights_register, table
from scripts.public_review import acquire_draft, keyed, merge, write_table
from scripts.public_sources import (COCO_ARCHIVE, COCO_NAMES, OPEN_IMAGES, OI_NAMES, coco_candidates, download, extract,
                                    open_images_candidates, roboflow_archive, roboflow_candidates, roboflow_metadata)

CC_BY = "https://creativecommons.org/licenses/by/4.0/"
COCO_TERMS = "https://cocodataset.org/#termsofuse"
OI_TERMS = "https://storage.googleapis.com/openimages/web/download_v7.html"


def acquire_public(work, source, key=None):
    """Explicit opt-in for one release. Source/image rights still need independent signoff."""
    work = work.resolve()
    tag = source["id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", tag):
        raise ValueError("Source IDs must use lower-case ASCII, digits, underscores or hyphens.")
    cache = work / "public_cache" / tag
    provider = source["provider"]
    if provider == "roboflow":
        details = roboflow_metadata(source["project"], key, source["version"])
        if details.get("type") != "object-detection" or details.get("license") != source["expected_license"]:
            raise ValueError("Roboflow task or license differs from the reviewed selection.")
        if not source.get("license_url"):
            raise ValueError("Record the reviewed terms URL when selecting a Roboflow version.")
        declared = details.get("license_url", "").rstrip("/")
        if declared and declared != source["license_url"].rstrip("/"):
            raise ValueError("Roboflow published terms URL differs from the reviewed selection.")
        if details["release"].get("augmentation") and not source.get("allow_augmented_release"):
            raise ValueError("Selected version has published augmentation settings. Choose a non-augmented release.")
        if source.get("local_archive"):
            archive = Path(source["local_archive"])
            if not source.get("archive_sha256") or digest(archive) != source["archive_sha256"]:
                raise ValueError("The manually supplied Roboflow archive does not match its recorded SHA-256.")
        else:
            archive = roboflow_archive(details, key, cache)
        dataset = extract(archive, cache / "yolo")
        metadata = dict(identity="roboflow:" + details["project"], owner=details["owner"], version=str(details["version"]), license=details["license"],
                        license_url=source["license_url"], per_image=source.get("per_image", "no"),
                        attribution=details["url"], evidence={**details, "archive_sha256": digest(archive)})
        if metadata["per_image"] != "no":
            raise ValueError("A Roboflow export lacks automated per-photo terms. Review those outside this adapter.")
        candidates, mapping = roboflow_candidates(dataset), source["mapping"]
    elif provider == "coco":
        original = source.get("local_instances")
        archive = None
        if not original:
            archive = download(COCO_ARCHIVE, cache / "annotations.zip", "coco:2017:instances")
            original = extract(archive, cache / "metadata") / "annotations/instances_val2017.json"
        instances = Path(original)
        if instances.name != "instances_val2017.json":
            raise ValueError("Use the COCO 2017 validation instances release for this adapter.")
        candidates, mapping = coco_candidates(instances, source["license_ids"]), COCO_NAMES
        metadata = dict(identity="coco", owner="COCO Consortium and photographers", version="2017 validation",
                        license="COCO annotations and per-image licenses", license_url=COCO_TERMS,
                        attribution=COCO_TERMS, per_image="yes",
                        evidence=dict(instances_sha256=digest(instances), reviewed_license_ids=source["license_ids"],
                                      archive_sha256=digest(archive) if archive else None))
    elif provider == "open_images":
        original = Path(source["local_metadata"]) if source.get("local_metadata") else cache
        if not source.get("local_metadata"):
            for filename, url in OPEN_IMAGES.items():
                download(url, cache / filename, "open-images:validation:" + filename)
        candidates = open_images_candidates(original, source["license_urls"])
        mapping = OI_NAMES
        metadata = dict(identity="open_images", owner="Open Images and credited photographers", version="V7 box task / published validation files",
                        license="Open Images annotations and per-image licenses", license_url=OI_TERMS,
                        attribution=OI_TERMS, per_image="yes",
                        evidence=dict(files={name: digest(original / name) for name in OPEN_IMAGES},
                                      reviewed_license_urls=source["license_urls"]))
    else:
        raise ValueError(f"Unrecognized dataset provider: {provider}")
    return len(acquire_draft(work, tag, {"provider": provider, **metadata}, candidates,
                             mapping, limit=source.get("limit", 60), consider=source.get("consider")))


def stage_custom(work, role, reviewer_receipt="", *, approve_all_test_annotations=False):
    """Use session__filename stems and optional YOLO sidecars saved under intake."""
    if role not in {"test", "diagnostic"}:
        raise ValueError("This helper stages only independent test and diagnostic files.")
    base = work / ("custom_test" if role == "test" else "phase8a_diagnostic")
    images = base / "images"
    if not images.is_dir():
        raise FileNotFoundError(f"Stage image originals under {images}")
    metadata = base / "session_products.csv"
    product_groups = {row["session"]: row["product_groups"] for row in table(metadata, ("session", "product_groups"))} if metadata.is_file() else {}
    rows = []
    for image in sorted(path for path in images.rglob("*") if path.is_file()
                        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
        image_info(image)
        relative = image.relative_to(images)
        stem = relative.stem
        if role == "test" and ("__" not in stem or not all(stem.split("__", 1))):
            raise ValueError(f"Use session__photo filenames for the independent test: {image.name}")
        session = stem.split("__", 1)[0]
        label = base / "labels" / relative.with_suffix(".txt")
        row = dict(id=keyed(role, relative.as_posix()), source="custom" if role == "test" else "phase8a",
                   role=role, image=image.relative_to(work).as_posix(), label="",
                   capture_session=f"custom:{session}", original_id=f"custom:{relative.with_suffix('').as_posix()}",
                   product_groups=product_groups.get(session, ""), lineage="original" if role == "test" else "unverified",
                   scene="", annotation_review="", rights_ref="")
        if role == "test":
            boxes = checked_boxes(label)
            row.update(label=label.relative_to(work).as_posix(), scene=box_scene(boxes),
                       annotation_review=reviewer_receipt.strip())
        rows.append(row)
    if not rows:
        raise ValueError(f"No eligible diagnostic images in {images}")
    write_table(base / "draft_inputs.csv", MANIFEST, rows)
    if role == "diagnostic":
        merge(work / "inputs.csv", MANIFEST, "id", rows)
    elif approve_all_test_annotations:
        if not reviewer_receipt.strip() or "custom" not in rights_register(work / "licenses.csv"):
            raise ValueError("Record the individual test review receipt and custom source rights before admission.")
        merge(work / "inputs.csv", MANIFEST, "id", rows)
    return len(rows)


def register_custom_rights(work, values):
    record = {"source": "custom", "per_image": "no", **values}
    if set(record) != set(LICENSES):
        raise ValueError("Fill the source rights fields once for the custom collection.")
    pending = work / ".custom-rights.csv"
    write_table(pending, LICENSES, [record])
    try:
        rights_register(pending)
        merge(work / "licenses.csv", LICENSES, "source", [record])
    finally:
        pending.unlink(missing_ok=True)


def baseline_rights(work, approved, *, reviewed=None):
    """Draft source rows from the verified V1 receipt and accept only explicit source decisions."""
    source_csv = approved / "source_attribution.csv"
    source_fields = ("dataset", "source_url", "workspace", "version", "license", "license_evidence",
                     "attribution", "source_documents")
    rows = []
    for source in table(source_csv, source_fields):
        rows.append(dict(source=source["dataset"], owner=source["workspace"], version=source["version"],
                         license=source["license"], license_url="", attribution=source["attribution"],
                         scope="", per_image="no", reviewed_by="", reviewed_on="",
                         evidence=f"V1 source record: {source['source_url']} | {source['license_evidence']}",
                         source_url=source["source_url"], source_documents=source["source_documents"]))
    draft = work / "public_review" / "v1_draft_licenses.csv"
    write_table(draft, (*LICENSES, "source_url", "source_documents"), rows)
    if reviewed:
        proposals = {row["source"]: row for row in rows}
        accepted = []
        allowed = set(LICENSES) - {"source", "per_image"}
        for source, updates in reviewed.items():
            if source not in proposals or set(updates) - allowed or not updates.get("evidence"):
                raise ValueError(f"Reviewed evidence is required for V1 source {source}.")
            row = {key: proposals[source][key] for key in LICENSES}
            row.update(updates)
            row["evidence"] += f" | source record: {proposals[source]['source_url']}"
            accepted.append(row)
        pending = draft.with_name(".validate-v1-licenses.csv")
        write_table(pending, LICENSES, accepted)
        try:
            rights_register(pending)
            merge(work / "licenses.csv", LICENSES, "source", accepted)
        finally:
            pending.unlink(missing_ok=True)
    return draft
