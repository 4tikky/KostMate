"""Stage reviewed-source COCO image references and draft YOLO annotations for Phase 8B."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.common import write_csv
from scripts.verify_browser_model import CLASSES

TARGETS = ("apple", "banana", "toothbrush")


def coco_drafts(instances, output, license_ids, per_class=30, seed=26):
    """Use local official instances JSON. Drafts require an independent annotation review."""
    if not license_ids or per_class < 1:
        raise ValueError("Choose reviewed license IDs and a positive per-class sample size.")
    data = json.loads(instances.read_text(encoding="utf-8"))
    licenses = {row["id"]: row for row in data["licenses"]}
    if set(license_ids) - set(licenses):
        raise ValueError("An approved license ID does not exist in the supplied COCO metadata.")
    categories = {row["id"]: row["name"] for row in data["categories"] if row["name"] in TARGETS}
    images = {row["id"]: row for row in data["images"] if row.get("license") in license_ids}
    labels = defaultdict(list)
    for entry in data["annotations"]:
        if entry["category_id"] in categories and entry["image_id"] in images:
            labels[entry["image_id"]].append(entry)
    totals, selected = Counter(), []
    for image_id in sorted(labels, key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).digest()):
        names = {categories[ann["category_id"]] for ann in labels[image_id] if not ann.get("iscrowd")}
        if any(totals[name] < per_class for name in names):
            selected.append(image_id)
            totals.update(names)
    if not selected:
        raise ValueError("No COCO images matched the requested target and license filters.")
    target = output / "draft_labels"
    target.mkdir(parents=True)
    rows = []
    for image_id in selected:
        photo = images[image_id]
        name = photo["file_name"]
        if Path(name).name != name or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Unexpected filename in COCO metadata.")
        width, height = photo["width"], photo["height"]
        if min(width, height) <= 0:
            raise ValueError(f"Invalid COCO image dimensions for {image_id}")
        annotated, crowd = [], False
        for ann in labels[image_id]:
            if ann.get("iscrowd"):
                crowd = True
                continue
            x, y, w, h = ann["bbox"]
            left, right = max(0, x), min(width, x + w)
            top, bottom = max(0, y), min(height, y + h)
            if right <= left or bottom <= top:
                raise ValueError(f"Invalid COCO bounding box for {image_id}")
            box = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                   (right - left) / width, (bottom - top) / height)
            cls = CLASSES.index(categories[ann["category_id"]])
            annotated.append(f"{cls} " + " ".join(str(value) for value in box))
        (target / Path(name).with_suffix(".txt")).write_text("\n".join(annotated) + "\n", encoding="utf-8")
        license_record = licenses[photo["license"]]
        rows.append(dict(image_id=image_id, filename=name, image_url=photo.get("coco_url", ""),
                         attribution_url=photo.get("flickr_url", ""), license_id=photo["license"],
                         license=license_record["name"], license_url=license_record["url"],
                         crowd_requires_review=crowd, status="pending_full_image_and_rights_review"))
    write_csv(output / "review_candidates.csv", tuple(rows[0]), rows)
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--license-id", type=int, nargs="+", required=True)
    parser.add_argument("--per-class", type=int, default=30)
    args = parser.parse_args()
    print(coco_drafts(args.instances, args.output, args.license_id, args.per_class))
