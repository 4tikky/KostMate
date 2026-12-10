"""Measure YOLO26n baseline parity without re-exporting or training the checkpoint."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

from scripts.model_evaluation import annotate, iou, match_boxes, normalized_to_xyxy
from scripts.model_export import decode_end_to_end, letterbox_bgr
from scripts.model_training import write_json
from scripts.prepare_dataset import digest
from scripts.verify_browser_model import CLASSES, verify

BASELINE = "82c082c75af022900525d260f1e5b6764ae58fcff1181044440ca6266281f3ff"
THRESHOLDS = (.10, .15, .25, .50)
NAMES = dict(enumerate(CLASSES))
INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 1000, 6)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_artifacts(model, best=None, phase3_metadata=None):
    if digest(model) != BASELINE:
        raise ValueError("ONNX does not match the deployed baseline V1 SHA-256.")
    contract = verify(model, phase3_metadata)
    if best is not None:
        if phase3_metadata is None:
            raise ValueError("Use the original Phase 3 export metadata to verify best.pt.")
        expected = read_json(phase3_metadata).get("best_pt_sha256")
        if not expected or digest(best) != expected:
            raise ValueError("best.pt does not match the original Phase 3 export receipt.")
        contract["best_pt_sha256"] = expected
    return contract


def load_checkpoint(best):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(1)
    yolo = YOLO(str(best), task="detect")
    if dict(yolo.names) != NAMES:
        raise ValueError("best.pt class ordering differs from baseline V1.")
    net = yolo.model.float().eval().cpu()
    net.end2end = True
    if not net.end2end:
        raise ValueError("The checkpoint does not expose the end-to-end one-to-one head.")
    net.set_head_attr(max_det=OUTPUT_SHAPE[1], agnostic_nms=False)

    def run(data):
        with torch.inference_mode():
            value = net(torch.from_numpy(data))
        return (value[0] if isinstance(value, tuple) else value).detach().cpu().numpy()

    return run


def check_output(value):
    if value.shape != OUTPUT_SHAPE or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError(f"Invalid raw result {value.shape} {value.dtype}.")
    ids = value[0, :, 5]
    scores = value[0, :, 4]
    if not ((ids == ids.astype(np.int32)) & (ids >= 0) & (ids < len(CLASSES))).all():
        raise ValueError("Raw output contains an invalid class ID.")
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Raw output contains an invalid score.")
    return value


def statistics(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Can't compare tensors of different shapes or with non-finite values.")
    delta = np.abs(a - b)
    return dict(shape=list(a.shape), max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                differing_elements=int(np.count_nonzero(delta)), elements=int(delta.size))


def raw_comparison(a, b):
    return dict(ranked_coordinates=statistics(a[..., :4], b[..., :4]),
                ranked_scores=statistics(a[..., 4], b[..., 4]),
                ranked_class_id_mismatches=int(np.count_nonzero(a[..., 5] != b[..., 5])),
                note="Rank comparisons include low scores and are sensitive to TopK ordering and ties.")


def describe(rows):
    return [dict(class_id=int(cls), class_name=NAMES[cls], xyxy_px=box, score=score) for cls, box, score in rows]


def detection_comparison(a, b, min_iou=.5):
    pairs = sorted(((iou(box, other), i, j) for i, (cls, box, _) in enumerate(a)
                    for j, (c, other, _) in enumerate(b) if cls == c), reverse=True)
    used_a, used_b, matches = set(), set(), []
    for overlap, i, j in pairs:
        if overlap < min_iou:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append(dict(a_index=i, b_index=j, class_id=int(a[i][0]), iou=overlap,
                            score_abs_difference=abs(a[i][2] - b[j][2]),
                            max_coordinate_abs_difference_px=max(abs(x-y) for x, y in zip(a[i][1], b[j][1]))))
    return dict(matches=matches, unmatched_a=[i for i in range(len(a)) if i not in used_a],
                unmatched_b=[i for i in range(len(b)) if i not in used_b])


def from_raw(raw, transform, threshold):
    reference = decode_end_to_end(raw, transform, np.float32(threshold), NAMES)
    valid = [row for row in reference if row[1][2] > row[1][0] and row[1][3] > row[1][1]]
    return valid, len(reference) - len(valid)


def worker_rows(detections, transform, threshold):
    width, height = transform[-2:]
    rows = []
    for detection in detections:
        if detection["confidence"] >= float(np.float32(threshold)):
            cls = CLASSES.index(detection["detectedClass"])
            box = detection["bounds"]
            corners = (box["x"] * width, box["y"] * height, (box["x"] + box["width"]) * width,
                       (box["y"] + box["height"]) * height)
            rows.append((cls, corners, detection["confidence"]))
    return rows


def load_capture(folder, case, checksum):
    identifier = case["id"]
    capture = read_json(folder / (identifier + ".json"))
    if (capture["sha256"] != checksum or capture["imageSha256"] != case["sha256"]
            or tuple(capture["inputShape"]) != INPUT_SHAPE or tuple(capture["outputShape"]) != OUTPUT_SHAPE
            or capture["provider"] != "wasm"):
        raise ValueError(f"Browser provenance or tensor contract does not match for {identifier}.")
    tensor = np.fromfile(folder / (identifier + ".input.f32"), dtype="<f4").reshape(INPUT_SHAPE)
    raw = check_output(np.fromfile(folder / (identifier + ".output.f32"), dtype="<f4").reshape(OUTPUT_SHAPE))
    t = capture["transform"]
    transform = t["scale"], t["left"], t["top"], t["width"], t["height"]
    return tensor, raw, transform, capture


def preview(path, panels, destination):
    columns, cell_width, cell_height = min(3, len(panels)), 320, 258
    rows = (len(panels) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "#f8f7f4")
    draw = ImageDraw.Draw(sheet)
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    for i, (name, records, size) in enumerate(panels):
        tile = image.copy()
        position = i % columns * cell_width, i // columns * cell_height
        if image.size != size:
            draw.text((position[0] + 7, position[1] + 28), "Decoder dimensions differ", fill="black")
        else:
            annotate(tile, [(box, NAMES[cls] if score is None else f"{NAMES[cls]} {score:.2f}", "#80fa8a")
                            for cls, box, score in records])
            tile.thumbnail((cell_width - 14, cell_height - 30))
            sheet.paste(tile, (position[0] + 7, position[1] + 24))
        draw.text((position[0] + 7, position[1] + 6), f"{name} · {len(records)} boxes", fill="black")
    sheet.save(destination, quality=85)


def run(manifest_path, model, output, *, best=None, phase3_metadata=None, browser=None):
    contract = verify_artifacts(model, best, phase3_metadata)
    manifest = read_json(manifest_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    torch_forward = load_checkpoint(best) if best else None

    def python_forward(tensor):
        return check_output(session.run(["output0"], {"images": tensor})[0])

    output.mkdir(parents=True, exist_ok=False)
    gallery = output / "previews"
    gallery.mkdir()
    tensors = output / "tensors"
    tensors.mkdir()
    summary = dict(contract=contract, versions={"opencv": cv2.__version__, "onnxruntime": ort.__version__},
                   manifest=manifest, thresholds=THRESHOLDS, results=[])
    if best:
        import torch
        import ultralytics
        summary["versions"].update(torch=torch.__version__, ultralytics=ultralytics.__version__)
    for case in manifest["cases"]:
        identifier = case["id"]
        if not identifier.replace("-", "").isalnum() or Path(case["image"]).name != case["image"]:
            raise ValueError("Invalid diagnostic case path.")
        path = manifest_path.parent / "images" / case["image"]
        if digest(path) != case["sha256"]:
            raise ValueError(f"Input bytes changed for {identifier}.")
        photo = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if photo is None:
            raise ValueError(f"Python could not decode {case['file']}.")
        source, transform = letterbox_bgr(photo, 640, 640)
        inputs = {"python": source}
        outputs = {"python_ort": python_forward(source)}
        transforms = {"python_ort": transform}
        result = dict(id=identifier, python_transform=transform, comparisons={}, thresholds={})
        if torch_forward:
            outputs["pytorch"] = check_output(torch_forward(source))
            transforms["pytorch"] = transform
            result["comparisons"]["pytorch_vs_python_ort_raw"] = raw_comparison(outputs["pytorch"], outputs["python_ort"])
        if browser:
            data, raw, web_transform, capture = load_capture(browser, case, contract["sha256"])
            inputs["browser"] = data
            outputs["browser_wasm"] = raw
            outputs["python_ort_on_browser_input"] = python_forward(data)
            transforms["browser_wasm"] = transforms["python_ort_on_browser_input"] = web_transform
            result.update(browser_transform=capture["transform"], chromium=capture["chromium"])
            result["comparisons"].update(
                preprocessed=statistics(source, data),
                python_ort_preprocessing_effect=raw_comparison(outputs["python_ort"], outputs["python_ort_on_browser_input"]),
                ort_runtimes_same_tensor=raw_comparison(outputs["python_ort_on_browser_input"], raw),
            )
        np.savez_compressed(tensors / (identifier + ".npz"), **{"input_" + k: v for k, v in inputs.items()}, **outputs)
        for threshold in THRESHOLDS:
            rows, dropped, evaluations, panels = {}, {}, {}, []
            for name, raw in outputs.items():
                area = transforms[name][-2:]
                rows[name], dropped[name] = from_raw(raw, transforms[name], threshold)
                if name == "browser_wasm":
                    rows[name] = worker_rows(capture["detections"], web_transform, threshold)
                if name != "python_ort_on_browser_input":
                    panels.append((name, rows[name], area))
                if case["labels"] is not None:
                    truth = normalized_to_xyxy(case["labels"], *area)
                    evaluations[name] = match_boxes(truth, rows[name])
            if case["labels"] is not None:
                panels.insert(0, ("Reference labels",
                                  [(cls, box, None) for cls, box in normalized_to_xyxy(case["labels"], *transform[-2:])],
                                  transform[-2:]))
            pairs = {f"{a}_vs_{b}": detection_comparison(rows[a], rows[b]) for a, b in combinations(rows, 2)}
            result["thresholds"][f"{threshold:.2f}"] = dict(
                detections={name: describe(values) for name, values in rows.items()},
                clipped_degenerate_exclusions=dropped, comparison=pairs, label_matches=evaluations)
            preview(path, panels, gallery / f"{identifier}-{threshold:.2f}.jpg")
        summary["results"].append(result)
    write_json(output / "diagnostics.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "model", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--best", type=Path)
    parser.add_argument("--phase3-metadata", type=Path)
    parser.add_argument("--browser", type=Path)
    args = parser.parse_args()
    run(args.manifest, args.model, args.output, best=args.best,
        phase3_metadata=args.phase3_metadata, browser=args.browser)


if __name__ == "__main__":
    main()
