"""Compare browser Model Lab captures with Python ORT using identical FP32 input bytes."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from scripts.model_diagnostics import (INPUT_SHAPE, OUTPUT_SHAPE, THRESHOLDS, check_output, describe,
                                       detection_comparison, from_raw, raw_comparison, worker_rows)
from scripts.prepare_v2 import digest
from scripts.verify_model_lab import MODELS, V1, read_json

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "frontend/public/models/kostmate-yolo26n.onnx"


def fixtures(folder):
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=False)
    with Image.open(ROOT / "frontend/public/images/kitchen.webp") as photo:
        rgb = photo.convert("RGB").resize((640, 640))
    rgb.save(images / "square.jpg", quality=95)
    rgb.save(images / "square.png")
    rgb.resize((777, 517)).save(images / "wide.png")
    transparent = Image.new("RGBA", (777, 517), (0, 0, 0, 0))
    transparent.paste(rgb.resize((492, 492)), (142, 12))
    transparent.save(images / "transparent.png")
    cases = [dict(id=path.stem + "_" + path.suffix[1:], image=path.name, sha256=digest(path))
             for path in sorted(images.iterdir())]
    (folder / "manifest.json").write_text(json.dumps(dict(cases=cases), indent=2) + "\n")


def compare(manifest, captures, output, package=None):
    models = {"v1_baseline": (BASELINE, V1)}
    if package:
        receipt = read_json(package / "model-lab-receipt.json")
        models.update({key: (package / f"{key}.onnx", receipt["models"][key]["sha256"]) for key in MODELS})
    failures, runtime = [], {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    for name, (path, expected) in models.items():
        if digest(path) != expected:
            raise ValueError(f"Model SHA-256 changed for {name}.")
        runtime[name] = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    records = []
    for case in read_json(manifest)["cases"]:
        identifier = case["id"]
        capture = read_json(captures / f"{identifier}.json")
        if capture["imageSha256"] != case["sha256"] or capture["provider"] != "wasm":
            raise ValueError(f"Unverified browser capture for {identifier}.")
        path = captures / f"{identifier}.input.f32"
        tensor = np.fromfile(path, dtype="<f4").reshape(INPUT_SHAPE)
        if not np.isfinite(tensor).all():
            raise ValueError(f"Invalid browser input for {identifier}.")
        t = capture["transform"]
        transform = t["scale"], t["left"], t["top"], t["width"], t["height"]
        events = capture.get("sessionEvents")
        expected_events = [dict(action=action, model=model) for model in models for action in ("run", "release")]
        if package and events != expected_events:
            failures.append(dict(case=identifier, error="Missing or out-of-order browser session events",
                                 expected=expected_events, actual=events))
        by_model = {record["id"]: record for record in capture["predictions"]}
        for model, session in runtime.items():
            record = by_model.get(model)
            if not record or record["sha256"] != models[model][1]:
                failures.append(dict(case=identifier, model=model, error=capture["errors"].get(model, "Missing verified output")))
                continue
            try:
                python_raw = check_output(session.run(["output0"], {"images": tensor})[0])
                raw_path = captures / f"{identifier}.{model}.output.f32"
                browser_raw = check_output(np.fromfile(raw_path, dtype="<f4").reshape(OUTPUT_SHAPE))
            except (OSError, ValueError, RuntimeError, ort.capi.onnxruntime_pybind11_state.Fail) as error:
                failures.append(dict(case=identifier, model=model, error=str(error)))
                continue
            thresholds = {}
            for threshold in THRESHOLDS:
                reference, removed = from_raw(python_raw, transform, threshold)
                browser = worker_rows(record["detections"], transform, threshold)
                matching = detection_comparison(reference, browser)
                deltas = matching["matches"]
                if (matching["unmatched_a"] or matching["unmatched_b"]
                        or any(pair["iou"] < .99 or pair["score_abs_difference"] > .001 for pair in deltas)):
                    failures.append(dict(case=identifier, model=model, confidence=threshold, error="Detection discrepancy"))
                thresholds[str(threshold)] = dict(python_count=len(reference), browser_count=len(browser),
                                                  python=describe(reference), browser=describe(browser),
                                                  class_agreement=not matching["unmatched_a"] and not matching["unmatched_b"],
                                                  minimum_matched_iou=min((pair["iou"] for pair in deltas), default=None),
                                                  maximum_confidence_delta=max((pair["score_abs_difference"] for pair in deltas), default=None),
                                                  python_clipped_degenerate=removed, **matching)
            timings = {name: record[name] for name in ("loadingMs", "firstInferenceMs", "inferenceMs")}
            records.append(dict(case=identifier, image_sha256=case["sha256"], input_tensor_sha256=digest(path),
                                model=model, model_sha256=record["sha256"], chromium=capture["chromium"],
                                browser_timing_ms=dict(model_loading=timings["loadingMs"],
                                                       first_inference=timings["firstInferenceMs"],
                                                       warm_inference=timings["inferenceMs"]),
                                browser_session_events=events,
                                transform=t, thresholds=thresholds, raw=raw_comparison(python_raw, browser_raw)))
    result = dict(schema=1, python_ort=ort.__version__, browser_provider="wasm", input_shape=INPUT_SHAPE,
                  output_shape=OUTPUT_SHAPE, matching_iou=.5, required_matched_iou=.99, max_score_delta=.001,
                  scope="controlled diagnostic images, no accuracy claims",
                  untested_models=[key for key in MODELS if key not in models],
                  passed_measured_cases=bool(records) and not failures, all_models_measured=len(models) == 3 and bool(records) and not failures,
                  comparisons=records, failures=failures)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fixtures").add_argument("folder", type=Path)
    run = sub.add_parser("compare")
    for name in ("manifest", "captures", "output"):
        run.add_argument(name, type=Path)
    run.add_argument("--package", type=Path)
    args = parser.parse_args()
    if args.action == "fixtures":
        fixtures(args.folder)
    else:
        result = compare(args.manifest, args.captures, args.output, args.package)
        print(f"Measured {len(result['comparisons'])} model/image cases and {len(result['failures'])} discrepancies.")
        if not result["passed_measured_cases"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
