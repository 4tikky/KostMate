"""Normalize only identical duplicate dataset manifests in a Roboflow export."""

import hashlib
import json
import re
import shutil
import stat
import tempfile
from collections import defaultdict
from copy import copy
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

from yaml import SafeLoader, YAMLError, load

from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.restore_datasets import archive_member_path, validate_archive, validate_archive_paths
from scripts.public_sources import extract, roboflow_layout


class DatasetLoader(SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key, value in node.value:
            name = self.construct_object(key, deep=deep)
            if not isinstance(name, (str, int)) or isinstance(name, bool) or name in result:
                raise ValueError("Invalid or duplicate mapping key in normalized data.yaml.")
            result[name] = self.construct_object(value, deep=deep)
        return result


def checked_dataset_paths(folder):
    root, _ = roboflow_layout(folder)
    config = load((root / "data.yaml").read_text(encoding="utf-8"), Loader=DatasetLoader)
    names = config["names"]
    if isinstance(names, dict) and any(not re.fullmatch(r"0|[1-9][0-9]*", str(key)) for key in names):
        raise ValueError("Normalized class IDs must be nonnegative integers.")
    if config.get("path") not in (None, "", ".", "./"):
        raise ValueError("Normalized data.yaml must use the archive's dataset root.")
    allowed = {"train": ("train",), "val": ("val", "valid"), "test": ("test",)}
    for key, splits in allowed.items():
        value = config.get(key)
        if value in (None, ""):
            continue
        values = value if isinstance(value, list) else [value]
        local = {f"{split}/images" for split in splits} | {f"images/{split}" for split in splits}
        for part in values:
            if not isinstance(part, str):
                raise ValueError(f"Unsupported normalized data.yaml path for {key}.")
            # Roboflow's common ../train/images spelling is anchored to the
            # extracted package, never resolved against its parent.
            clean = part.strip().removeprefix("../").removeprefix("./").rstrip("/")
            if clean not in local or not (root / clean).is_dir():
                raise ValueError(f"Unsafe or missing normalized data.yaml directory for {key}: {part!r}")
    if not any((root / split / "images").is_dir() or (root / "images" / split).is_dir()
               for split in ("train", "val", "valid", "test")):
        raise ValueError("Normalized Roboflow archive has no supported image layout.")


def extract_roboflow(archive, output, audit_dir):
    """Keep raw ZIP intact and strictly validate a separately derived extraction."""
    source_hash = digest(archive)
    audit_dir.mkdir(parents=True, exist_ok=True)
    report_path = audit_dir / f"{source_hash}.json"
    report = {"original_archive": archive.name, "original_sha256": source_hash, "duplicate_groups": []}
    try:
        with ZipFile(archive) as source:
            paths = defaultdict(list)
            for index, member in enumerate(source.infolist()):
                paths[archive_member_path(member)].append((index, member))
            repeated = {path: entries for path, entries in paths.items() if len(entries) > 1}
            if not repeated:
                return extract(archive, output), None
            members = [entries[0][1] for entries in paths.values()]
            validate_archive_paths(members, audit_dir)
            for path, entries in repeated.items():
                group = {"path": path.as_posix(), "entries": []}
                report["duplicate_groups"].append(group)
                if path.name != "data.yaml" or any(
                    member.filename != path.as_posix() or member.is_dir()
                    or stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG)
                    for _, member in entries
                ):
                    raise ValueError(f"Duplicate entry is outside the regular data.yaml exception: {path}")
                if any(member.file_size > 1024 * 1024 for _, member in entries):
                    raise ValueError(f"Duplicate data.yaml exceeds the manifest size limit: {path}")
                contents = []
                for index, member in entries:
                    # Passing ZipInfo is essential. ZIP name lookup selects the last duplicate.
                    value = source.read(member)
                    contents.append(value)
                    group["entries"].append({"central_directory_index": index, "size": len(value),
                                             "sha256": hashlib.sha256(value).hexdigest()})
                group["byte_identical"] = all(value == contents[0] for value in contents[1:])
            conflicts = [group["path"] for group in report["duplicate_groups"] if not group["byte_identical"]]
            if conflicts:
                raise ValueError("Conflicting duplicate data.yaml entries: " + ", ".join(conflicts))

            derived = audit_dir / f"{source_hash}.normalized.zip"
            if derived.exists():
                previous = json.loads(report_path.read_text()) if report_path.is_file() else {}
                if previous.get("derived_sha256") != digest(derived):
                    raise ValueError("Cached derived ZIP differs from its normalization receipt.")
                report.update(derived_archive=derived.name, derived_sha256=previous["derived_sha256"])
            else:
                with tempfile.TemporaryDirectory(prefix=".normalize-", dir=audit_dir) as temporary:
                    staged = Path(temporary) / derived.name
                    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as destination:
                        for member in members:
                            with source.open(member) as original, destination.open(copy(member), "w", force_zip64=True) as entry:
                                shutil.copyfileobj(original, entry)
                    with ZipFile(staged) as checked:
                        validate_archive(checked, audit_dir)
                    report.update(derived_archive=derived.name, derived_sha256=digest(staged))
                    # Save the receipt before exposing the derived cache.
                    write_json(report_path, {**report, "status": "derived_pending_dataset_validation"})
                    staged.rename(derived)

        # Keep an existing extraction intact. Validate the new layout before
        # publishing it to the cache location used by the acquisition adapter.
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            dataset = extract(derived, output)
            checked_dataset_paths(dataset)
        else:
            with tempfile.TemporaryDirectory(prefix=".validate-yolo-", dir=output.parent) as temporary:
                dataset = extract(derived, Path(temporary) / "yolo")
                checked_dataset_paths(dataset)
                dataset.rename(output)
        report["status"] = "normalized"
        write_json(report_path, report)
        return output, report
    except (ValueError, BadZipFile, OSError, RuntimeError, TypeError, KeyError, YAMLError) as error:
        report.update(status="rejected", reason=str(error))
        write_json(report_path, report)
        raise ValueError(f"{error} (diagnostic: {report_path})") from None
