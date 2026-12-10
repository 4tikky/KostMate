"""Compare a recorded real Chromium scan with the same artifact in Python ORT."""

import argparse
import json
from pathlib import Path

import cv2
import onnxruntime as ort

from scripts.model_evaluation import iou
from scripts.model_export import decode_end_to_end, letterbox_bgr
from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.verify_browser_model import CLASSES


def compare(model, image, browser_result):
    data = json.loads(browser_result.read_text())
    if data["confidence"] != .25 or Path(data["image"]).name != image.name:
        raise ValueError("Choose the same recorded image and confidence threshold")
    source = cv2.imread(str(image))
    if source is None:
        raise ValueError(f"Cannot read {image}")
    tensor, transform = letterbox_bgr(source, 640, 640)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    python = decode_end_to_end(session.run(["output0"], {"images": tensor})[0], transform, .25,
                               dict(enumerate(CLASSES)))
    h, w = source.shape[:2]
    browser = []
    for row in data["warm"]:
        box = row["bounds"]
        browser.append((CLASSES.index(row["detectedClass"]),
                        (box["x"] * w, box["y"] * h, (box["x"] + box["width"]) * w,
                         (box["y"] + box["height"]) * h), row["confidence"]))
    pairs = sorted(((iou(a[1], b[1]), i, j) for i, a in enumerate(python) for j, b in enumerate(browser)
                    if a[0] == b[0]), reverse=True)
    used_python, used_browser, matches = set(), set(), []
    for overlap, i, j in pairs:
        if overlap < .50:
            break
        if i in used_python or j in used_browser:
            continue
        used_python.add(i)
        used_browser.add(j)
        a, b = python[i], browser[j]
        matches.append(dict(class_id=a[0], class_name=CLASSES[a[0]], iou=overlap,
                            python_confidence=a[2], chromium_confidence=b[2],
                            confidence_abs_difference=abs(a[2] - b[2]), python_xyxy_px=a[1],
                            chromium_xyxy_px=b[1],
                            coordinate_abs_differences_px=[abs(x - y) for x, y in zip(a[1], b[1])]))

    def describe(rows, used):
        return [dict(class_id=row[0], class_name=CLASSES[row[0]], xyxy_px=row[1], confidence=row[2])
                for i, row in enumerate(rows) if i not in used]

    return dict(image=data["image"], image_sha256=digest(image), model_sha256=digest(model),
                confidence=.25, original_size=dict(width=w, height=h),
                browser=data["browser"], viewport=data["viewport"], python_ort=ort.__version__,
                matched=matches, unmatched_python=describe(python, used_python),
                unmatched_chromium=describe(browser, used_browser),
                first_chromium_ms=data["coldTiming"], repeat_chromium_ms=data["warmTiming"],
                interpretation="Same input and threshold per case, greedy same-class IoU >= 0.50. "
                               "Benchmark is local Chromium; no mobile device performance claim.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "image", "browser_result", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, compare(args.model, args.image, args.browser_result))


if __name__ == "__main__":
    main()
