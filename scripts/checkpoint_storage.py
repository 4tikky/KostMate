"""Private off-runtime stores with authenticated read-back of immutable checkpoint artifacts."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from uuid import uuid4
from zipfile import ZipFile

from scripts.prepare_dataset import digest

TARGET = "checkpoint-target.json"
MARKER = {"purpose": "kostmate_checkpoint_backups", "schema": 1}
RECEIPT = "checkpoint-receipt.json"
MAX_ARCHIVE_BYTES = 270 * 1024 * 1024
ARTIFACT = re.compile(r"(?:probe-[a-f0-9]{32}(?:\.json|\.zip(?:\.bin)?)|recovery-(?:v2n_finetuned|v2s_comparison)-e\d{3}-[a-f0-9]{32}\.zip(?:\.bin)?)")
LEGACY_MEMBERS = {"bundle-receipt.json", "resume_checkpoint.json", "results.csv", "weights/last.pt", "weights/best.pt",
                  "reports/training_config.yaml", "reports/dataset_provenance.json", "reports/environment.json"}


class ReadbackMismatch(ValueError):
    """The fetched object failed its byte receipt after transport completed."""


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_receipt(path):
    record = read_json(path)
    if (record.get("schema") != 1 or not ARTIFACT.fullmatch(record.get("file", ""))
            or not re.fullmatch(r"[a-f0-9]{64}", record.get("sha256", ""))
            or type(record.get("size")) is not int or not 0 < record["size"] <= MAX_ARCHIVE_BYTES):
        raise ValueError("Invalid remote checkpoint receipt.")
    return record


def verify_payload(path, receipt):
    if not path.is_file():
        raise ReadbackMismatch("Remote artifact download produced no file.")
    actual_size = path.stat().st_size
    if actual_size != receipt["size"]:
        raise ReadbackMismatch(f"Remote artifact size mismatch: expected {receipt['size']}, read {actual_size} bytes.")
    actual_hash = digest(path)
    if actual_hash != receipt["sha256"]:
        raise ReadbackMismatch(f"Remote artifact SHA-256 mismatch: expected {receipt['sha256']}, read {actual_hash}.")


def legacy_directory(names, archive_name):
    """Recognize only the expected checkpoint tree from Kaggle's legacy ZIP extraction."""
    if not archive_name.startswith("recovery-") or not archive_name.endswith(".zip") or not ARTIFACT.fullmatch(archive_name):
        raise ValueError("The remote receipt does not describe a legacy checkpoint ZIP.")
    for root in (archive_name.removesuffix(".zip"), archive_name):
        files = {TARGET, RECEIPT} | {f"{root}/{member}" for member in LEGACY_MEMBERS}
        optional_dirs = {f"{root}/", f"{root}/reports/", f"{root}/weights/"}
        if names - optional_dirs == files:
            return PurePosixPath(root)
    raise ValueError("The exact version does not list the expected extracted checkpoint files.")


class PrivateStore:
    def __init__(self, progress=print):
        self.progress = progress
        self.verified = False

    def preflight(self):
        self.verified = False
        with tempfile.TemporaryDirectory(prefix=".checkpoint-probe-") as temporary:
            path = Path(temporary) / f"probe-{uuid4().hex}.json"
            save_json(path, {"probe": path.stem, "purpose": MARKER["purpose"]})
            result = self.publish(path)
        self.verified = True
        self.progress(f"External backup preflight passed with SHA-256 read-back: {result['location']}")
        return result


class KaggleFailure(RuntimeError):
    """An operation failure containing only locally generated diagnostic text."""


class VersionMismatch(ValueError):
    """An exact version failed a checkpoint metadata check."""


def safe_failure(error):
    if isinstance(error, (KaggleFailure, VersionMismatch, ReadbackMismatch)):
        return str(error)
    if isinstance(error, json.JSONDecodeError):
        return f"invalid JSON (line {error.lineno}, column {error.colno})"
    return type(error).__name__


def safe_filename(name):
    if (isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_. /-]{1,160}", name)
            and not re.search(r"KG(?:AT|RT)_[a-fA-F0-9]{32}", name, re.IGNORECASE)):
        return name
    return "<unusual filename>"


class KaggleCheckpointStore(PrivateStore):
    def __init__(self, dataset, access_token, *, polls=30, pause=10, max_pause=60, progress=print):
        super().__init__(progress)
        if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", dataset) or not access_token:
            raise ValueError("Set a dedicated private owner/dataset slug and the Kaggle access token secret.")
        if not 1 <= polls <= 60 or not 0 <= pause <= max_pause <= 120:
            raise ValueError("Use at most 60 polls and a backoff capped at 120 seconds.")
        self.dataset, self._token = dataset, access_token
        self.polls, self.pause, self.max_pause = polls, pause, max_pause

    def preflight(self):
        self.verified = False
        with tempfile.TemporaryDirectory(prefix=".kaggle-opaque-probe-") as temporary:
            artifact = Path(temporary) / f"probe-{uuid4().hex}.zip"
            with ZipFile(artifact, "x") as archive:
                archive.writestr("opaque-transport-probe.json", json.dumps({"probe": artifact.stem}))
            result = self.publish(artifact)
        if result["file"] != artifact.name + ".bin":
            raise ValueError("Kaggle did not preserve the opaque ZIP filename on read-back.")
        self.verified = True
        self.progress(f"Opaque ZIP transport verified by exact version and SHA-256: {result['location']}")
        return result

    def api(self, action, *args):
        with tempfile.TemporaryDirectory(prefix=".kaggle-auth-") as isolated:
            env = {key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")}
            env.update(KAGGLE_CONFIG_DIR=isolated, KAGGLE_API_TOKEN=self._token)
            try:
                worker = subprocess.run([sys.executable, "-m", "scripts.kaggle_checkpoint_api", action, self.dataset,
                                         *map(str, args)], cwd=Path(__file__).resolve().parents[1], env=env,
                                        capture_output=True, text=True,
                                        timeout=600 if action in {"upload", "download"} else 45)
                result = json.loads(worker.stdout)
            except subprocess.TimeoutExpired:
                raise KaggleFailure(f"{action}: SDK worker timed out") from None
            except (OSError, ValueError):
                raise KaggleFailure(f"{action}: SDK worker output unavailable") from None
            if worker.returncode or "error" in result:
                fields = [result.get(key) for key in ("error", "kind", "status")]
                details = [item for item in fields if isinstance(item, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", item)]
                status = result.get("http_status")
                if type(status) is int and 100 <= status <= 599:
                    details.append(f"HTTP {status}")
                raise KaggleFailure(f"{action}: " + (", ".join(details) or "SDK request failed"))
            return result

    def fetch(self, version, name, folder):
        try:
            self.api("download", version, name, folder)
        except (RuntimeError, ValueError, OSError) as error:
            raise KaggleFailure(f"download {safe_filename(name)}: {safe_failure(error)}") from None
        if not (folder / name).is_file():
            raise VersionMismatch(f"Expected download was missing: {safe_filename(name)}.")

    def read_version(self, version, folder, *, expected=None):
        try:
            names = set(self.api("list", version)["files"])
        except (RuntimeError, ValueError, OSError, KeyError) as error:
            raise KaggleFailure(f"list files: {safe_failure(error)}") from None
        if TARGET not in names or RECEIPT not in names or len(names) != 3:
            files = ", ".join(safe_filename(name) for name in sorted(names)) or "none"
            raise VersionMismatch(f"Expected target, receipt and one artifact. Listed: {files}.")
        folder.mkdir(parents=True, exist_ok=False)
        self.fetch(version, TARGET, folder)
        if read_json(folder / TARGET) != MARKER:
            raise VersionMismatch("The remote dataset marker is invalid.")
        self.fetch(version, RECEIPT, folder)
        try:
            receipt = read_receipt(folder / RECEIPT)
        except (ValueError, OSError):
            raise VersionMismatch("The checkpoint receipt is invalid or unreadable.") from None
        if names != {TARGET, RECEIPT, receipt["file"]}:
            raise VersionMismatch(f"Receipt file {safe_filename(receipt['file'])} differs from the listed artifact.")
        if expected is not None and (receipt["file"].removesuffix(".bin") != expected["file"].removesuffix(".bin")
                                     or any(receipt[key] != expected[key] for key in ("sha256", "size"))):
            raise VersionMismatch(f"The exact version contains {safe_filename(receipt['file'])}, a different backup.")
        self.fetch(version, receipt["file"], folder)
        path = folder / receipt["file"]
        verify_payload(path, receipt)
        return path, receipt

    def describe(self, *, versions=5, version=None):
        if not 1 <= versions <= 20:
            raise ValueError("Choose between 1 and 20 recent versions.")
        state = self.api("diagnose")
        current = state["version"]
        known = {item["version"]: item for item in state.get("recovery_versions", [])}
        result = dict(dataset=self.dataset, current_version=current, dataset_status=state.get("dataset_status", "unknown"), versions=[])
        if state.get("dataset_status_error"):
            result["dataset_status_error"] = state["dataset_status_error"]
        requested = [int(version)] if version is not None else range(max([current, *known]), max(0, current - versions), -1)
        with tempfile.TemporaryDirectory(prefix=".kaggle-diagnose-") as temporary:
            for number in list(requested)[:versions]:
                item = dict(version=number, status=known.get(number, {}).get("status", "unknown"))
                try:
                    files = self.api("list", number)["files"]
                    item["files"] = [safe_filename(name) for name in files]
                    if RECEIPT in files:
                        folder = Path(temporary) / str(number)
                        folder.mkdir()
                        self.fetch(number, RECEIPT, folder)
                        receipt = read_receipt(folder / RECEIPT)
                        item["checkpoint_receipt"] = {key: receipt[key] for key in ("file", "size", "sha256")}
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    item["error"] = safe_failure(error)
                result["versions"].append(item)
        return result

    def retry(self, artifact):
        return self.publish(artifact, retry_existing=True)

    def publish(self, artifact, *, retry_existing=False):
        if not ARTIFACT.fullmatch(artifact.name):
            raise ValueError("Upload only a named KostMate checkpoint or probe.")
        # Keep the ZIP opaque to Kaggle's Dataset file processor. Only the remote filename changes.
        name = artifact.name + ".bin" if artifact.suffix == ".zip" else artifact.name
        receipt = dict(schema=1, file=name, sha256=digest(artifact), size=artifact.stat().st_size)
        if not 0 < receipt["size"] <= MAX_ARCHIVE_BYTES:
            raise ValueError("Checkpoint backup exceeds its compact archive size limit.")
        with tempfile.TemporaryDirectory(prefix=".kaggle-publish-") as temporary:
            scratch = Path(temporary)
            state = self.api("state")
            current = state["version"]
            tag = Path(name.removesuffix(".bin")).stem
            versions = {item["version"] for item in state.get("recovery_versions", []) if item.get("artifact") == tag}
            if retry_existing:
                # A fresh session may have lost the acknowledgement even though Kaggle persisted the file.
                for version in sorted(versions | set(range(current + 1, max(0, current - 5), -1)), reverse=True):
                    try:
                        _, found = self.read_version(version, scratch / f"retry-{version}", expected=receipt)
                        return dict(found, location=f"{self.dataset}/{version}")
                    except ReadbackMismatch as error:
                        versions.discard(version)
                        self.progress(f"Existing version {version} during retry: {safe_failure(error)}")
                    except (OSError, RuntimeError, ValueError) as error:
                        self.progress(f"Existing version {version} during retry: {safe_failure(error)}")
            known = set(self.api("list", current)["files"])
            legacy_expansion = False
            if {TARGET, RECEIPT} <= known and len(known) > 3:
                self.fetch(current, RECEIPT, scratch)
                try:
                    legacy_directory(known, read_receipt(scratch / RECEIPT)["file"])
                    legacy_expansion = True
                except ValueError:
                    pass
            if legacy_expansion:
                versions.discard(current)
            if TARGET not in known or not (known == {TARGET} or len(known) == 3 and RECEIPT in known
                                           and all(name in {TARGET, RECEIPT} or ARTIFACT.fullmatch(name) for name in known)
                                           or legacy_expansion):
                raise ValueError("Use a dedicated private Dataset containing the checkpoint target marker.")
            self.fetch(current, TARGET, scratch)
            if read_json(scratch / TARGET) != MARKER:
                raise ValueError("The private Dataset's checkpoint target marker is invalid.")
            if not versions:
                outgoing = scratch / "version"
                outgoing.mkdir()
                save_json(outgoing / TARGET, MARKER)
                save_json(outgoing / RECEIPT, receipt)
                save_json(outgoing / "dataset-metadata.json", {"id": self.dataset})
                shutil.copyfile(artifact, outgoing / name)
                verify_payload(outgoing / name, receipt)
                try:
                    response = self.api("upload", outgoing, f"KostMate persistent checkpoint {tag}")
                    hint = response.get("version")
                    if type(hint) is int and current < hint <= current + 5:
                        versions.add(hint)
                except RuntimeError as error:
                    self.progress(f"Kaggle submission unconfirmed ({safe_failure(error)}). Polling without resubmission.")
            return self.wait_for_version(scratch, current, tag, receipt, versions)

    def wait_for_version(self, scratch, current, tag, receipt, versions):
        damaged = set()
        delay = self.pause
        for attempt in range(1, self.polls + 1):
            prefix = f"Kaggle verification attempt {attempt}/{self.polls}"
            try:
                state = self.api("state")
                latest = state["version"]
                details = {item["version"]: item for item in state.get("recovery_versions", [])}
                versions.update(version for version, item in details.items() if item.get("artifact") == tag)
                versions.update(range(latest, max(current, latest - 4), -1))
                # An exact new version may be readable before the general Dataset metadata advances.
                if not versions:
                    versions.add(current + 1)
                for version in sorted(versions - damaged, reverse=True):
                    status = details.get(version, {}).get("status", "unknown")
                    try:
                        _, found = self.read_version(version, scratch / f"verified-{attempt}-{version}", expected=receipt)
                    except (OSError, RuntimeError, ValueError) as error:
                        self.progress(f"{prefix}, latest {latest}, version {version} ({status}): {safe_failure(error)}")
                        if isinstance(error, ReadbackMismatch):
                            damaged.add(version)
                        continue
                    return dict(found, location=f"{self.dataset}/{version}")
                if not (versions - damaged):
                    self.progress(f"{prefix}: previously fetched versions failed SHA-256; waiting for another published version.")
            except (KeyError, RuntimeError, ValueError) as error:
                self.progress(f"{prefix}, version discovery: {safe_failure(error)}")
            if attempt < self.polls:
                self.progress(f"Next verification in {delay:g} seconds.")
                time.sleep(delay)
                delay = min(self.max_pause, delay * 1.5)
        raise RuntimeError("Kaggle backup was not verified. Earlier Dataset versions were retained.")

    def download(self, folder, *, version=None, scan_versions=15, model=None):
        if version is not None:
            versions = [int(version)]
        else:
            state = self.api("state")
            latest = state["version"]
            named = {item["version"] for item in state.get("recovery_versions", [])
                     if 0 < item["version"] <= latest and (model is None or item.get("model") == model)}
            versions = sorted(named | set(range(latest, max(0, latest - scan_versions), -1)), reverse=True)
        for candidate in versions:
            try:
                files = self.api("list", candidate)["files"]
                if not any(name.startswith(f"recovery-{model}-" if model else "recovery-") for name in files):
                    continue
                path, receipt = self.read_version(candidate, folder / f"version-{candidate}-{uuid4().hex[:8]}")
                return path, dict(receipt, location=f"{self.dataset}/{candidate}")
            except (OSError, RuntimeError, ValueError) as error:
                self.progress(f"Kaggle version {candidate} restore: {safe_failure(error)}")
                if version is not None:
                    raise ValueError(f"Kaggle version {candidate} failed checkpoint read-back.") from None
        raise ValueError("No verified checkpoint bundle found in the checked Kaggle versions.")


class S3CheckpointStore(PrivateStore):
    """Alternative for a dedicated private AWS S3 bucket with all public access blocked."""

    def __init__(self, client, bucket, *, prefix="kostmate-checkpoints", progress=print):
        super().__init__(progress)
        self.client, self.bucket, self.prefix = client, bucket, prefix.strip("/")
        if not bucket or not self.prefix:
            raise ValueError("Set a private S3 bucket and dedicated checkpoint prefix.")

    def require_private(self):
        block = self.client.get_public_access_block(Bucket=self.bucket)["PublicAccessBlockConfiguration"]
        if any(block.get(name) is not True for name in ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")):
            raise ValueError("Enable all four S3 Block Public Access settings before backup.")

    def download(self, folder, *, key):
        self.require_private()
        name = Path(key).name
        if not key.startswith(self.prefix + "/") or not ARTIFACT.fullmatch(name):
            raise ValueError("Choose a checkpoint object within the configured S3 prefix.")
        response = self.client.get_object(Bucket=self.bucket, Key=key)
        receipt = {"schema": 1, "file": name, "sha256": response["Metadata"]["sha256"], "size": response["ContentLength"]}
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        with response["Body"] as content:
            if not 0 < receipt["size"] <= MAX_ARCHIVE_BYTES:
                raise ValueError("The remote object is outside the checkpoint archive size limit.")
            with path.open("xb") as target:
                shutil.copyfileobj(content, target)
        verify_payload(path, receipt)
        return path, dict(receipt, location=f"s3://{self.bucket}/{key}")

    def publish(self, artifact):
        self.require_private()
        if not ARTIFACT.fullmatch(artifact.name):
            raise ValueError("Upload only a named KostMate checkpoint or probe.")
        if not 0 < artifact.stat().st_size <= MAX_ARCHIVE_BYTES:
            raise ValueError("Checkpoint backup exceeds its compact archive size limit.")
        key, expected = f"{self.prefix}/{artifact.name}", digest(artifact)
        try:
            with artifact.open("rb") as stream:
                self.client.put_object(Bucket=self.bucket, Key=key, Body=stream, IfNoneMatch="*", Metadata={"sha256": expected})
        except Exception:
            self.progress("S3 submission acknowledgement was unavailable. Checking the exact object.")
        for attempt in range(3):
            try:
                with tempfile.TemporaryDirectory(prefix=".s3-readback-") as temporary:
                    _, receipt = self.download(Path(temporary), key=key)
                if receipt["sha256"] != expected:
                    raise ValueError("S3 read-back has a different SHA-256.")
                return receipt
            except Exception:
                self.progress(f"Awaiting verified S3 persistence ({attempt + 1}/3).")
                if attempt < 2:
                    time.sleep(4 * (attempt + 1))
        raise RuntimeError("S3 backup could not be verified. Previous immutable objects were retained.")
