"""Locate existing YOLO exports or restore a local Phase 1 ZIP safely."""

import argparse
import re
import shutil
import stat
import tempfile
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from scripts.common import RAW, SOURCES, read_yaml


def source_ids(config):
    ids = [source["id"] for source in read_yaml(config)["sources"]]
    if not ids or len(ids) != len(set(ids)) or not all(re.fullmatch(r"[\w-]+", name) for name in ids):
        raise ValueError("Expected unique dataset IDs without directory separators")
    return ids


def dataset_manifest(directory):
    matches = list(directory.rglob("data.yaml")) if directory.is_dir() else []
    if len(matches) != 1:
        raise ValueError(f"{directory}: expected one data.yaml, found {len(matches)}")
    manifest = matches[0]
    if not any((manifest.parent / split / "images").is_dir()
               for split in ("train", "valid", "val", "test")):
        raise ValueError(f"{directory}: no supported YOLO image directories")
    return manifest


def find_raw(container, ids):
    """Return the unique directory containing all configured YOLO exports."""
    if not container.is_dir():
        return None
    matches = []
    for first in container.rglob(ids[0]):
        if not first.is_dir():
            continue
        try:
            for name in ids:
                dataset_manifest(first.parent / name)
        except ValueError:
            continue
        matches.append(first.parent)
    if len(matches) > 1:
        raise ValueError(f"{container}: multiple complete dataset roots; select one explicitly")
    return matches[0] if matches else None


def archive_member_path(member):
    path = PurePosixPath(member.filename)
    kind = stat.S_IFMT(member.external_attr >> 16)
    if (path.is_absolute() or not path.parts or ".." in path.parts
            or "\x00" in member.orig_filename or "\\" in member.filename or ":" in member.filename
            or kind not in (0, stat.S_IFREG, stat.S_IFDIR)):
        raise ValueError("ZIP contains an unsafe path or non-regular entry")
    return path


def validate_archive_paths(members, destination):
    paths = {}
    for member in members:
        path = archive_member_path(member)
        if path in paths:
            raise ValueError(f"ZIP contains a duplicate entry: {path}")
        paths[path] = member.is_dir()
    for path in paths:
        if any(parent in paths and not paths[parent] for parent in path.parents):
            raise ValueError(f"ZIP contains conflicting file and directory paths: {path}")
    if sum(info.file_size for info in members) > shutil.disk_usage(destination).free:
        raise ValueError("Insufficient free disk space to extract the ZIP")


def validate_archive(zipped, destination):
    validate_archive_paths(zipped.infolist(), destination)
    failed = zipped.testzip()
    if failed is not None:
        raise ValueError(f"ZIP CRC validation failed: {failed}")


def resolve_raw(local, archive, restored, ids, checksum=None):
    for candidate in (local, restored):
        root = find_raw(candidate, ids)
        if root is not None:
            return root.resolve()
    if archive is None:
        raise FileNotFoundError("No complete local dataset root and no backup archive supplied")
    if restored.exists():
        raise FileExistsError(f"Restore location already exists: {restored}")
    if restored.resolve().is_relative_to(local.resolve()):
        raise ValueError("Use a separate restore location outside the original dataset tree")
    if checksum:
        with archive.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != checksum.lower():
                raise ValueError("Backup SHA-256 does not match the expected checksum")
    restored.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=restored.parent) as staging:
        output = Path(staging) / "extracted"
        output.mkdir()
        with ZipFile(archive) as zipped:
            validate_archive(zipped, output)
            zipped.extractall(output)
        root = find_raw(output, ids)
        if root is None:
            raise ValueError("The validated ZIP does not contain all configured dataset exports")
        relative = root.relative_to(output)
        output.rename(restored)
    return (restored / relative).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--restored", type=Path, default=RAW.parent / "restored")
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--sha256", help="Optional expected backup checksum")
    args = parser.parse_args()
    print(resolve_raw(args.raw, args.archive, args.restored, source_ids(args.sources), args.sha256))


if __name__ == "__main__":
    main()
