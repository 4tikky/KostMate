"""Private off-runtime stores with authenticated read-back of immutable checkpoint artifacts."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from scripts.prepare_dataset import digest

TARGET = "checkpoint-target.json"
MARKER = {"purpose": "kostmate_checkpoint_backups", "schema": 1}
RECEIPT = "checkpoint-receipt.json"
MAX_ARCHIVE_BYTES = 270 * 1024 * 1024
ARTIFACT = re.compile(r"(?:probe-[a-f0-9]{32}\.json|recovery-(?:v2n_finetuned|v2s_comparison)-e\d{3}-[a-f0-9]{32}\.zip)")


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
    if not path.is_file() or path.stat().st_size != receipt["size"] or digest(path) != receipt["sha256"]:
        raise ReadbackMismatch("Remote artifact bytes differ from the checkpoint SHA-256 receipt.")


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


class KaggleCheckpointStore(PrivateStore):
    def __init__(self, dataset, access_token, *, polls=12, pause=15, progress=print):
        super().__init__(progress)
        if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", dataset) or not access_token:
            raise ValueError("Set a dedicated private owner/dataset slug and the Kaggle access token secret.")
        self.dataset, self._token = dataset, access_token
        self.polls, self.pause = polls, pause

    def api(self, action, *args):
        with tempfile.TemporaryDirectory(prefix=".kaggle-auth-") as isolated:
            env = {key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")}
            env.update(KAGGLE_CONFIG_DIR=isolated, KAGGLE_API_TOKEN=self._token)
            try:
                worker = subprocess.run([sys.executable, "-m", "scripts.kaggle_checkpoint_api", action, self.dataset,
                                         *map(str, args)], cwd=Path(__file__).resolve().parents[1], env=env,
                                        capture_output=True, text=True, timeout=600)
                result = json.loads(worker.stdout)
            except (OSError, subprocess.TimeoutExpired, ValueError):
                raise RuntimeError(f"Kaggle {action} failed or timed out.") from None
            if worker.returncode or "error" in result:
                raise RuntimeError(result.get("error", f"Kaggle {action} failed."))
            return result

    def read_version(self, version, folder, *, expected=None):
        names = set(self.api("list", version)["files"])
        if TARGET not in names or RECEIPT not in names or len(names) != 3:
            raise ValueError("This version has no complete checkpoint receipt.")
        folder.mkdir(parents=True, exist_ok=False)
        self.api("download", version, TARGET, folder)
        if read_json(folder / TARGET) != MARKER:
            raise ValueError("The remote dataset marker does not identify a dedicated checkpoint store.")
        self.api("download", version, RECEIPT, folder)
        receipt = read_receipt(folder / RECEIPT)
        if names != {TARGET, RECEIPT, receipt["file"]} or expected is not None and receipt != expected:
            raise ValueError("This version is not the requested backup.")
        self.api("download", version, receipt["file"], folder)
        path = folder / receipt["file"]
        verify_payload(path, receipt)
        return path, receipt

    def publish(self, artifact):
        if not ARTIFACT.fullmatch(artifact.name):
            raise ValueError("Upload only a named KostMate checkpoint or probe.")
        receipt = dict(schema=1, file=artifact.name, sha256=digest(artifact), size=artifact.stat().st_size)
        if not 0 < receipt["size"] <= MAX_ARCHIVE_BYTES:
            raise ValueError("Checkpoint backup exceeds its compact archive size limit.")
        with tempfile.TemporaryDirectory(prefix=".kaggle-publish-") as temporary:
            scratch = Path(temporary)
            current = self.api("state")["version"]
            known = set(self.api("list", current)["files"])
            if TARGET not in known or not (known == {TARGET} or len(known) == 3 and RECEIPT in known
                                               and all(name in {TARGET, RECEIPT} or ARTIFACT.fullmatch(name) for name in known)):
                raise ValueError("Use a dedicated private Dataset containing the checkpoint target marker.")
            self.api("download", current, TARGET, scratch)
            if read_json(scratch / TARGET) != MARKER:
                raise ValueError("The private Dataset's checkpoint target marker is invalid.")
            outgoing = scratch / "version"
            outgoing.mkdir()
            save_json(outgoing / TARGET, MARKER)
            save_json(outgoing / RECEIPT, receipt)
            save_json(outgoing / "dataset-metadata.json", {"id": self.dataset})
            shutil.copyfile(artifact, outgoing / artifact.name)
            verify_payload(outgoing / artifact.name, receipt)
            try:
                self.api("upload", outgoing, f"KostMate persistent checkpoint {artifact.stem}")
            except RuntimeError:
                # Submission may have succeeded server-side. Poll instead of creating duplicate versions.
                self.progress("Kaggle submission acknowledgement was unavailable. Checking for the exact remote version.")
            damaged = set()
            for attempt in range(self.polls):
                try:
                    latest = self.api("state")["version"]
                    for version in range(latest, max(current, latest - 4), -1):
                        if version in damaged:
                            continue
                        try:
                            self.read_version(version, scratch / f"verified-{attempt}-{version}", expected=receipt)
                        except ReadbackMismatch:
                            self.progress(f"Kaggle version {version} failed SHA-256 verification.")
                            damaged.add(version)
                            continue
                        except (OSError, RuntimeError, ValueError):
                            continue
                        return dict(receipt, location=f"{self.dataset}/{version}")
                except (KeyError, RuntimeError):
                    pass
                self.progress(f"Awaiting verified Kaggle persistence ({attempt + 1}/{self.polls}).")
                if attempt + 1 < self.polls:
                    time.sleep(self.pause)
        raise RuntimeError("Kaggle backup was not verified. Earlier Dataset versions were retained.")

    def download(self, folder, *, version=None, scan_versions=15, model=None):
        if version is not None:
            versions = [int(version)]
        else:
            state = self.api("state")
            latest = state["version"]
            named = {item["version"] for item in state.get("recovery_versions", [])
                     if 0 < item["version"] <= latest and (model is None or item["model"] == model)}
            # Version notes allow a YOLO26n recovery older than a full YOLO26s run to be found without scanning it.
            versions = sorted(named | set(range(latest, max(0, latest - scan_versions), -1)), reverse=True)
        for candidate in versions:
            try:
                files = self.api("list", candidate)["files"]
                if model and not any(name.startswith(f"recovery-{model}-") for name in files):
                    raise ValueError("This version has no checkpoint for the requested model.")
                if not any(name.startswith("recovery-") for name in files):
                    raise ValueError("This version contains no training recovery bundle.")
                path, receipt = self.read_version(candidate, folder / f"version-{candidate}-{uuid4().hex[:8]}")
                return path, dict(receipt, location=f"{self.dataset}/{candidate}")
            except (OSError, RuntimeError, ValueError) as error:
                if version is not None:
                    raise ValueError(f"Kaggle version {candidate} failed checkpoint read-back.") from error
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
