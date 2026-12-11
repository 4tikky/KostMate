"""Stage already downloaded Drive photos without catalog search or implied usage rights."""

import hashlib
import re
import shutil
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.common import read_yaml
from scripts.custom_annotation import upright_rgb
from scripts.external_acquisition import (IMAGE_SUFFIXES, MAX_BYTES, check_original, pool_kind,
                                          read_json_or, reference_rows, screen_duplicates)
from scripts.external_provenance import check_provenance
from scripts.model_training import write_json
from scripts.prepare_v2 import CLASSES, CONFIG, deterministic_json, digest, indexed, inside, table
from scripts.public_review import write_table
from scripts.rights_quarantine import PINTEREST_QUARANTINE, quarantined_photos

IMPORT_DIR = "drive_imports"
PROVENANCE = "source_provenance.csv"
FIELDS = ("candidate_id", "filename", "sha256", "class_hint", "publisher_url", "original_image_url", "creator",
          "license", "license_url", "attribution", "decision", "reviewer", "reviewed_on", "notes")
EVIDENCE_FIELDS = {"original_image_url": "original_url", "creator": "creator", "license": "license",
                   "license_url": "license_url", "attribution": "attribution"}
HINTS = dict(telur="egg", lipstik="lipstick", susu="milk", beras="rice", apel="apple", pisang="banana",
             roti="bread", sampo="shampoo", pelembab="moisturizer", sikat_gigi="toothbrush")
SOURCE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def filename_hint(filename):
    stem = Path(filename).stem.casefold().strip()
    stem = re.sub(r"(?:\s*\(\d+\)|[ _-]+\d+)$", "", stem).strip().replace(" ", "_")
    return HINTS.get(stem, stem if stem in CLASSES else "")


def copy_original(path, originals):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("File exceeds the original image size limit.")
    with Image.open(path) as image:
        mime = Image.MIME.get(image.format)
        if mime not in IMAGE_SUFFIXES:
            raise ValueError("Unsupported original image format.")
    # Use the decoded format for downstream readers, while leaving every byte unchanged.
    sha256 = digest(path)
    target = originals / (sha256 + IMAGE_SUFFIXES[mime])
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix=".drive-original-", dir=originals) as temporary:
            pending = Path(temporary) / target.name
            shutil.copyfile(path, pending)
            check_original(pending, {"mime": mime})
            if digest(pending) != sha256:
                raise ValueError("The Drive original changed during import.")
            pending.replace(target)
    actual, dhash, mirror, _ = check_original(target, {"mime": mime})
    if actual != sha256:
        raise ValueError("The cached Drive original does not match its SHA-256.")
    return target, mime, sha256, dhash, mirror


def review_key(row):
    return hashlib.sha256(deterministic_json(row)).hexdigest()


def verified_publisher(original, candidate, review, sources):
    if any(not review[key] for key in ("publisher_url", "reviewer", "reviewed_on")):
        raise ValueError("Record the publisher page, reviewer and review date.")
    date.fromisoformat(review["reviewed_on"])
    if sources is None:
        raise ValueError("Enable publisher verification after recording provenance decisions.")
    record = dict(sources.from_publisher(review["publisher_url"]))
    original_hash, _, _, _ = check_original(original, record)
    if original_hash != candidate["sha256"]:
        raise ValueError("Imported bytes changed since screening.")
    if not record.get("publisher_sha1"):
        # Flickr lacks a publisher checksum. Verify exactly the selected original without searching a catalog.
        with tempfile.TemporaryDirectory(prefix="kostmate-publisher-") as temp:
            check = Path(temp) / ("original" + IMAGE_SUFFIXES[record["mime"]])
            sources.download(record, check)
            if digest(check) != original_hash:
                raise ValueError("The publisher original and Drive photo differ in bytes.")
    for column, key in EVIDENCE_FIELDS.items():
        if review[column] and review[column] != record[key]:
            raise ValueError(f"The recorded {column} differs from the publisher record.")
    review.update({column: record[key] for column, key in EVIDENCE_FIELDS.items()})
    record.update(sha256=original_hash, discovered_by=["manual_drive_import"],
                  queries=[candidate["class_hint"]] if candidate["class_hint"] else [])
    check_provenance(record, original_hash, reviewed=False)
    return record


def external_references(pools):
    """Reuse previously measured exact and visual signatures for cached catalog candidates."""
    references = []
    for index, pool in enumerate(dict.fromkeys(Path(path).resolve() for path in pools)):
        for entry in read_json_or(pool / "catalog.json", []):
            references.append(dict(id=f"external-pool-{index}:{entry['source_id']}", role="external_candidate",
                                   source="external_catalog", **{key: entry[key] for key in ("sha256", "dhash", "mirror")}))
    return references


def make_sheets(work, records, pool):
    sheets = work / "contact_sheets"
    sheets.mkdir(exist_ok=True)
    pages = []
    ordered = sorted(records, key=lambda row: (row["class_hint"], row["filename"]))
    for offset in range(0, len(ordered), 12):
        grid = Image.new("RGB", (930, 732), "white")
        draw = ImageDraw.Draw(grid)
        for index, row in enumerate(ordered[offset:offset + 12]):
            left, top = index % 3 * 310, index // 3 * 183
            image = upright_rgb(inside(pool, row["file"]))
            image.thumbnail((292, 118))
            grid.paste(image, (left + (310 - image.width) // 2, top + 4))
            draw.text((left + 6, top + 127), f"{row['filename'][:36]} | {row['class_hint'] or 'no hint'}", fill="black")
            draw.text((left + 6, top + 144), row["candidate_id"], fill="black")
            draw.text((left + 6, top + 161), row["status"].replace("_", " "), fill="black")
        path = sheets / f"drive-{offset // 12 + 1:03d}.jpg"
        grid.save(path, quality=90)
        pages.append(path.relative_to(work).as_posix())
    return pages


def import_drive_images(source, pool, intake, approved, *, sources=None, additional_pools=()):
    """Import originals, check overlap and publish only reviewed, source-verified proposals to C2."""
    if (not source.is_dir() or pool.resolve().is_relative_to(source.resolve())
            or source.resolve().is_relative_to(pool.resolve())):
        raise ValueError("Choose a mounted Drive image folder separate from the acquisition pool.")
    pool_kind(pool, "development")
    work = pool / IMPORT_DIR
    originals = work / "originals"
    originals.mkdir(parents=True, exist_ok=True)
    assets = indexed(read_json_or(work / "imported.json", []), "candidate_id")
    files = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.casefold() in SOURCE_EXTENSIONS)
    if not files:
        raise ValueError("No supported photo files were found directly in the mounted Drive folder.")
    errors = []
    for path in files:
        try:
            target, mime, sha256, dhash, mirror = copy_original(path, originals)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            errors.append(dict(filename=path.name, reason=str(error)))
            continue
        identity = hashlib.sha256(deterministic_json([path.name, sha256])).hexdigest()[:20]
        candidate_id = f"drive:{identity}"
        assets[candidate_id] = dict(candidate_id=candidate_id, filename=path.name, class_hint=filename_hint(path.name),
                                    sha256=sha256, dhash=dhash, mirror=mirror, mime=mime,
                                    file=target.relative_to(pool).as_posix())

    csv_path = work / PROVENANCE
    reviews = indexed(table(csv_path, FIELDS), "candidate_id") if csv_path.exists() else {}
    if reviews.keys() - assets.keys():
        raise ValueError("The provenance CSV contains unknown candidate IDs. Keep the original generated ID column.")
    for candidate in assets.values():
        fixed = {name: candidate[name] for name in FIELDS[:4]}
        row = reviews.setdefault(candidate["candidate_id"], {**dict.fromkeys(FIELDS, ""), **fixed, "decision": "pending"})
        if any(row[key] != value for key, value in fixed.items()):
            raise ValueError(f"Keep the filename, hint and hashes unchanged for {candidate['candidate_id']}.")
    write_json(work / "imported.json", list(assets.values()))
    write_table(csv_path, FIELDS, reviews.values())

    references = reference_rows(approved, intake)
    catalog_references = external_references([pool, *additional_pools])
    records = [dict(row, source_id=row["candidate_id"], eligible=True, reason="") for row in assets.values()]
    audit = screen_duplicates(records, references + catalog_references, read_yaml(CONFIG)["near_threshold"])
    for row in records:
        if not row["eligible"]:
            row["status"] = row["reason"]
    cache_path = work / "verified_publishers.json"
    cache = read_json_or(cache_path, {})
    quarantine = quarantined_photos(work / PINTEREST_QUARANTINE)
    catalog = []
    for row in records:
        identity = row["candidate_id"]
        review = reviews[identity]
        row["reason_detail"] = ""
        cached = cache.get(identity, {})
        record = cached.get("provenance") if cached.get("review_key") == review_key(review) else None
        if identity in quarantine:
            row.update(status="quarantined_unverified_rights", reason_detail="Pinterest discovery")
            continue
        if row.get("status"):
            continue
        if review["decision"] == "reject":
            row["status"] = "reviewer_rejected"
            continue
        if review["decision"] != "accept":
            row["status"] = "pending_provenance_review"
            continue
        try:
            original = inside(pool, row["file"])
            if record is None or sources is not None:
                record = verified_publisher(original, row, review, sources)
                cache[identity] = dict(review_key=review_key(review), provenance=record)
            exact, _, _, _ = check_original(original, record)
            if exact != row["sha256"]:
                raise ValueError("The cached original has changed since duplicate screening.")
            check_provenance(record, exact, reviewed=False)
        except (OSError, ValueError, KeyError, Image.DecompressionBombError) as error:
            cache.pop(identity, None)
            row.update(status="pending_publisher_verification", reason_detail=str(error))
            continue
        row["status"] = "eligible_for_c2"
        catalog.append(dict(record, candidate_id=identity, file=row["file"], eligible=True,
                            review_key=review_key(review), rights_status="publisher_verified",
                            drive_review=dict(reviewer=review["reviewer"], reviewed_on=review["reviewed_on"],
                                              notes=review["notes"], original_filename=row["filename"])))
    write_table(csv_path, FIELDS, reviews.values())
    write_json(cache_path, cache)
    write_json(work / "selection_candidates.json", catalog)
    fields = ("candidate_id", "filename", "class_hint", "sha256", "status", "reason_detail")
    write_table(work / "import_report.csv", fields, [{key: row[key] for key in fields} for row in records])
    write_table(work / "overlaps.csv", ("source_id", "match", "reference_ids", "representative"), audit)
    write_table(work / "invalid_files.csv", ("filename", "reason"), errors)
    summary = dict(scanned=len(files), imported=len(records), invalid_files=len(errors), reference_images=len(references),
                   external_candidates_checked=len(catalog_references), statuses=dict(Counter(row["status"] for row in records)),
                   class_hints=dict(Counter(row["class_hint"] or "unmapped" for row in records)),
                   contact_sheets=make_sheets(work, records, pool))
    write_json(work / "summary.json", summary)
    return summary


def eligible_drive_candidates(pool):
    work = pool / IMPORT_DIR
    if not (work / "selection_candidates.json").exists():
        return {}
    reviews = indexed(table(work / PROVENANCE, FIELDS), "candidate_id")
    quarantine = quarantined_photos(work / PINTEREST_QUARANTINE)
    forbidden = {row["sha256"] for row in quarantine.values()}
    return {row["candidate_id"]: row for row in read_json_or(work / "selection_candidates.json", [])
            if row["sha256"] not in forbidden and row["candidate_id"] in reviews
            and row["review_key"] == review_key(reviews[row["candidate_id"]])}


def export_pinterest_workspace(pool, intake, output):
    """Register the confirmed Drive batch and copy exact bytes into an experimental editor package."""
    pool_kind(pool, "development")
    work = pool / IMPORT_DIR
    assets = indexed(read_json_or(work / "imported.json", []), "candidate_id")
    if not assets:
        raise ValueError("Use the existing C1b pool that contains the imported Pinterest batch.")
    for protected in (pool.resolve(), intake.resolve()):
        if output.resolve().is_relative_to(protected) or protected.is_relative_to(output.resolve()):
            raise ValueError("Place the Pinterest workspace outside the acquisition pool and approved intake.")
    records = []
    paths = {}
    for asset in assets.values():
        original = inside(pool, asset["file"])
        if digest(original) != asset["sha256"]:
            raise ValueError(f"C1b original bytes changed: {asset['filename']}")
        identifier = asset["candidate_id"]
        records.append(dict(candidate_id=identifier, sha256=asset["sha256"], filename=asset["filename"],
                            class_hint=asset["class_hint"], discovery_platform="Pinterest", usage_rights="unverified",
                            publisher_url=None, creator=None, license=None))
        paths[identifier] = original
    # Keep existing entries and publish the intake guard before preparing anything for local annotation.
    for ledger in (intake / PINTEREST_QUARANTINE, work / PINTEREST_QUARANTINE):
        registered = quarantined_photos(ledger)
        for row in records:
            if registered.get(row["candidate_id"], row) != row:
                raise ValueError(f"Pinterest quarantine conflicts for {row['candidate_id']}.")
            registered[row["candidate_id"]] = row
        with tempfile.TemporaryDirectory(prefix=".quarantine-", dir=ledger.parent) as temporary:
            staged = Path(temporary) / ledger.name
            write_json(staged, list(registered.values()))
            staged.replace(ledger)

    photos = [dict(row, file=f"images/{row['candidate_id'].split(':')[1]}{paths[row['candidate_id']].suffix}")
              for row in records]
    manifest = dict(schema=1, purpose="experimental_annotation", photos=photos)
    if output.exists():
        if read_json_or(output / "experimental.json", {}) != manifest:
            raise FileExistsError(f"Choose a new experimental workspace path: {output}")
        for row in photos:
            if digest(inside(output, row["file"])) != row["sha256"]:
                raise ValueError(f"The experimental copy changed: {row['filename']}")
        return len(photos)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pinterest-", dir=output.parent) as temporary:
        stage = Path(temporary) / "workspace"
        (stage / "images").mkdir(parents=True)
        for row in photos:
            target = stage / row["file"]
            shutil.copyfile(paths[row["candidate_id"]], target)
            if digest(target) != row["sha256"]:
                raise ValueError(f"The experimental copy changed: {row['filename']}")
        write_json(stage / "experimental.json", manifest)
        stage.rename(output)
    return len(photos)
