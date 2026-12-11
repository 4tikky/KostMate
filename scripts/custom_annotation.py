"""Local annotation project, reviewed YOLO export and optional frozen V1 suggestions."""

import hashlib
import json
import math
import re
import shutil
import tempfile
from datetime import date
from pathlib import Path

from PIL import Image, ImageOps

from scripts.common import ROOT, write_csv
from scripts.external_provenance import EXTERNAL_LINEAGE, EXTERNAL_SOURCE, check_provenance
from scripts.model_training import write_json
from scripts.prepare_v2 import (CLASSES, CUSTOM_REVIEW_BOUND, CUSTOM_REVIEW_PREFIX, MANIFEST,
                                box_scene, checked_boxes, digest, image_info, inside, verify_custom_review)

CUSTOM_ROLES = ("train", "val", "test")
EXPERIMENTAL_ROLE = "experimental"
METADATA = ("capture_session", "original_id", "product_groups", "rights_ref")


def geometry(start, end, original=None, corner=None):
    """Draw, translate, or resize normalized xyxy coordinates within the photo."""
    x, y = (min(1, max(0, value)) for value in end)
    if original is None:
        return [min(start[0], x), min(start[1], y), max(start[0], x), max(start[1], y)]
    left, top, right, bottom = original
    if corner is not None:
        anchor = (left if corner[0] else right, top if corner[1] else bottom)
        return geometry(anchor, (x, y))
    dx = min(1 - right, max(-left, x - start[0]))
    dy = min(1 - bottom, max(-top, y - start[1]))
    return [left + dx, top + dy, right + dx, bottom + dy]


def label_text(boxes):
    rows = []
    for cls, left, top, right, bottom in boxes:
        if (type(cls) is not int or not 0 <= cls < len(CLASSES)
                or not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1):
            raise ValueError("Every box needs a valid class and positive area within the image.")
        values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
        rows.append(f"{cls} " + " ".join(f"{value:.10f}" for value in values))
    return "".join(row + "\n" for row in rows)


class AnnotationProject:
    def __init__(self, folder, role):
        if role not in (*CUSTOM_ROLES, EXPERIMENTAL_ROLE):
            raise ValueError("Select train, val, test or experimental.")
        self.folder = folder
        self.state = folder / "project.json"
        if self.state.is_file():
            self.data = json.loads(self.state.read_text(encoding="utf-8"))
            if (self.data.get("schema") != 1 or self.data.get("role") != role
                    or self.data.get("classes") != list(CLASSES)):
                raise ValueError("Open this project with its original role and frozen class order.")
        else:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.data = dict(schema=1, role=role, classes=list(CLASSES), index=0, items=[])
            self.save()
        self.role = role

    def save(self):
        with tempfile.TemporaryDirectory(prefix=".annotation-", dir=self.folder) as temporary:
            candidate = Path(temporary) / self.state.name
            write_json(candidate, self.data)
            candidate.replace(self.state)

    def import_external(self, manifest):
        if self.role == EXPERIMENTAL_ROLE:
            raise ValueError("Open approved external selections in their own training or evaluation project.")
        package = json.loads(manifest.read_text(encoding="utf-8"))
        if package.get("schema") != 1 or package.get("role") != self.role or not package.get("photos"):
            raise ValueError("Open an external selection package exported for this role.")
        if self.data["items"] and not self.data.get("external"):
            raise ValueError("Use a separate project for acquired external photographs.")
        paths, evidence = [], {}
        for row in package["photos"]:
            path = inside(manifest.parent, row["file"])
            record = row["provenance"]
            check_provenance(record, digest(path))
            existing = next((item for item in self.data["items"] if item["sha256"] == record["sha256"]), None)
            if existing and existing["external_provenance"] != record:
                raise ValueError(f"An imported photo now has different provenance: {path.name}")
            paths.append(path)
            evidence[path] = row
        self.data["external"] = True
        self.save()
        return self.import_images(paths, external=evidence)

    def import_experimental(self, manifest):
        if self.role != EXPERIMENTAL_ROLE:
            raise ValueError("Unverified photos require a separate experimental project.")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("schema") != 1 or data.get("purpose") != "experimental_annotation" or not data.get("photos"):
            raise ValueError("Open a quarantined experimental package.")
        evidence = {}
        for row in data["photos"]:
            image = inside(manifest.parent, row["file"])
            if (row.get("discovery_platform") != "Pinterest" or row.get("usage_rights") != "unverified"
                    or any(row.get(name) for name in ("publisher_url", "license", "creator"))
                    or digest(image) != row.get("sha256")):
                raise ValueError(f"Experimental photo provenance or bytes changed: {image.name}")
            evidence[image] = row
        return self.import_images(evidence, experimental=evidence)

    def import_images(self, paths, *, external=None, experimental=None):
        if (self.role == EXPERIMENTAL_ROLE) != (experimental is not None):
            raise ValueError("Import unverified images only through their experimental manifest.")
        if self.data.get("external") and external is None:
            raise ValueError("Import downloaded photos using their selection manifest.")
        by_hash = {item["sha256"] for item in self.data["items"]}
        added, duplicates, errors = 0, 0, []
        store = self.folder / "images"
        store.mkdir(exist_ok=True)
        for path in paths:
            try:
                digest_value, _, _, _ = image_info(path)
                if digest_value in by_hash:
                    duplicates += 1
                    continue
                safe_stem = re.sub(r"[^\w.-]", "_", path.stem)[:80]
                filename = f"{digest_value[:24]}_{safe_stem}{path.suffix.lower()}"
                target = store / filename
                with tempfile.TemporaryDirectory(prefix=".import-", dir=store) as temporary:
                    pending = Path(temporary) / filename
                    shutil.copyfile(path, pending)
                    if digest(pending) != digest_value:
                        raise ValueError("Image changed during import.")
                    if target.exists() and digest(target) != digest_value:
                        raise ValueError("Imported file conflicts with the project copy.")
                    if not target.exists():
                        pending.replace(target)
            except (OSError, ValueError) as error:
                errors.append(f"{path.name}: {error}")
                continue
            item = dict(file=filename, original_filename=path.name, sha256=digest_value,
                        boxes=[], assisted=False, review=None, capture_session="",
                        original_id=f"photo-{digest_value}", product_groups="", rights_ref="", notes="")
            if external is not None:
                row = external[path]
                record = row["provenance"]
                check_provenance(record, digest_value)
                item.update(external_provenance=record, capture_session=row["capture_session"],
                            original_id=record["source_id"], rights_ref=record["source_id"],
                            product_groups=row["product_groups"])
            if experimental is not None:
                row = experimental[path]
                if row["sha256"] != digest_value:
                    raise ValueError("The experimental image changed during import.")
                item.update(experimental_provenance=row, original_filename=row["filename"],
                            original_id=row["candidate_id"], rights_ref="unverified")
            self.data["items"].append(item)
            by_hash.add(digest_value)
            added += 1
            self.save()
        return added, duplicates, errors

    def update(self, index, *, boxes=None, metadata=None, assisted=False, notes=None):
        item = self.data["items"][index]
        updates = {key: metadata[key].strip() for key in METADATA} if metadata is not None else {}
        if "external_provenance" in item and updates.get("rights_ref", item["rights_ref"]) != item["rights_ref"]:
            raise ValueError("The source-linked rights reference is fixed for an external photo.")
        if self.role == EXPERIMENTAL_ROLE and updates.get("rights_ref", "unverified") != "unverified":
            raise ValueError("Usage rights stay unverified in this experimental workspace.")
        if boxes is not None:
            label_text(boxes)
            updates["boxes"] = boxes
        if notes is not None:
            updates["notes"] = notes.strip()
        if assisted:
            if self.role == "test":
                raise ValueError("Independent test annotation is manual only.")
            if self.role == EXPERIMENTAL_ROLE:
                raise ValueError("The experimental workspace accepts manual boxes only.")
            updates["assisted"] = True
        if any(item[key] != value for key, value in updates.items()):
            item.update(updates, review=None)
            self.save()

    def review(self, index, reviewer, *, reviewed_on, confirmed, notes=""):
        item = self.data["items"][index]
        if not confirmed or not reviewer.strip():
            raise ValueError("Confirm the individual review and enter the reviewer.")
        if self.role != EXPERIMENTAL_ROLE and any(not item[key] for key in METADATA if key != "product_groups"):
            raise ValueError("Confirm the individual review and enter the reviewer, session, original ID and rights reference.")
        label_text(item["boxes"])
        item["notes"] = notes.strip()
        decision = "experimental_visual_review" if self.role == EXPERIMENTAL_ROLE else "reviewed_complete"
        item["review"] = dict(reviewer=reviewer.strip(), reviewed_on=date.fromisoformat(reviewed_on).isoformat(),
                              decision=decision, notes=item["notes"])
        self.save()

    def export(self, parent):
        if self.role == EXPERIMENTAL_ROLE:
            raise ValueError("Experimental annotations stay in the local workspace and cannot export a dataset.")
        items = self.data["items"]
        if not items or any(not item["review"] for item in items):
            raise ValueError("Explicitly review every photo in this project before export.")
        name = f"custom_{self.role}"
        output = parent / name
        if output.exists():
            raise FileExistsError(f"Choose a fresh export parent. {output} already exists.")
        with tempfile.TemporaryDirectory(prefix=".custom-export-", dir=parent) as temporary:
            root = Path(temporary)
            stage = root / name
            for directory in ("images", "labels", "reviews"):
                (stage / directory).mkdir(parents=True)
            rows = []
            for item in items:
                image = stage / "images" / item["file"]
                label = stage / "labels" / image.with_suffix(".txt").name
                shutil.copyfile(self.folder / "images" / item["file"], image)
                if digest(image) != item["sha256"]:
                    raise ValueError(f"Source image changed: {item['original_filename']}")
                label.write_text(label_text(item["boxes"]), encoding="utf-8", newline="\n")
                boxes = checked_boxes(label)
                external = item.get("external_provenance")
                row = dict(id=f"custom-{self.role}-{item['sha256'][:32]}",
                           source=EXTERNAL_SOURCE if external else "custom", role=self.role,
                           image=image.relative_to(root).as_posix(), label=label.relative_to(root).as_posix(),
                           lineage=EXTERNAL_LINEAGE if external else "original", scene=box_scene(boxes),
                           **{key: item[key] for key in METADATA})
                bound = dict(row, sha256=item["sha256"], label_sha256=digest(label))
                record = dict(schema=2 if external else 1, **{key: bound[key] for key in CUSTOM_REVIEW_BOUND}, **item["review"],
                              method="v1_assisted" if item["assisted"] else "manual",
                              original_filename=item["original_filename"])
                if external:
                    record["external_provenance"] = external
                data = (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                reference = stage / "reviews" / (hashlib.sha256(data).hexdigest() + ".json")
                reference.write_bytes(data)
                row["annotation_review"] = CUSTOM_REVIEW_PREFIX + reference.relative_to(root).as_posix()
                verify_custom_review(root, dict(bound, annotation_review=row["annotation_review"]))
                rows.append(row)
            write_csv(stage / "intake.csv", MANIFEST, rows)
            stage.rename(output)
        return output


def upright_rgb(path):
    with Image.open(path) as photo:
        return ImageOps.exif_transpose(photo).convert("RGB")


class V1Suggestions:
    def __init__(self):
        from onnxruntime import InferenceSession

        artifact = ROOT / "frontend/public/models/kostmate-yolo26n.onnx"
        metadata = json.loads(artifact.with_suffix(".metadata.json").read_text(encoding="utf-8"))
        if digest(artifact) != metadata["sha256"] or metadata["classes"] != list(CLASSES):
            raise ValueError("The shipped V1 model does not match its stored hash and class order.")
        self.session = InferenceSession(str(artifact), providers=["CPUExecutionProvider"])

    def detect(self, path, threshold):
        import numpy as np

        from scripts.model_export import decode_end_to_end, letterbox_bgr

        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        image = upright_rgb(path)
        tensor, transform = letterbox_bgr(np.asarray(image)[:, :, ::-1], 640, 640)
        result, = self.session.run(["output0"], {"images": tensor})
        detections = decode_end_to_end(result, transform, threshold, dict(enumerate(CLASSES)))
        return [[cls, left / image.width, top / image.height, right / image.width, bottom / image.height]
                for cls, (left, top, right, bottom), _ in detections if left < right and top < bottom]
