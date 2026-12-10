"""Inspect the exported YOLO26 graph and benchmark FP32 predictions on CPU."""

import ast
import time
from pathlib import Path

import numpy as np

from scripts.common import write_csv
from scripts.model_evaluation import iou
from scripts.model_training import write_json
from scripts.phase2b_review import read_table
from scripts.prepare_dataset import digest


def inspect_onnx(session, operators):
    def describe(values):
        return [dict(name=item.name, shape=[n if isinstance(n, (int, str)) else None for n in item.shape],
                     dtype=item.type) for item in values]

    metadata = session.get_modelmeta().custom_metadata_map
    raw = metadata.get("end2end", "").casefold()
    end_to_end = raw == "true" and "TopK" in operators and "NonMaxSuppression" not in operators
    names = ast.literal_eval(metadata["names"]) if "names" in metadata else None
    return dict(inputs=describe(session.get_inputs()), outputs=describe(session.get_outputs()),
                metadata_end2end=metadata.get("end2end"), graph_has_topk="TopK" in operators,
                graph_has_nms="NonMaxSuppression" in operators,
                postprocessing="end_to_end_no_external_nms" if end_to_end else "unverified_or_external",
                exported_names=names, providers=session.get_providers())


def letterbox_bgr(image, height, width):
    import cv2

    original_h, original_w = image.shape[:2]
    scale = min(height / original_h, width / original_w)
    scaled_w, scaled_h = round(original_w * scale), round(original_h * scale)
    if (scaled_w, scaled_h) != (original_w, original_h):
        image = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    xpad, ypad = (width - scaled_w) / 2, (height - scaled_h) / 2
    left, top = round(xpad - .1), round(ypad - .1)
    image = cv2.copyMakeBorder(image, top, height - scaled_h - top, left, width - scaled_w - left,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, (scale, left, top, original_w, original_h)


def decode_end_to_end(output, transform, confidence, names):
    shape = output.shape
    if len(shape) != 3 or shape[0] != 1 or shape[2] != 6:
        raise ValueError(f"Unexpected YOLO26 end-to-end output: {shape}")
    scale, left, top, width, height = transform
    detections = []
    for x1, y1, x2, y2, score, class_id in output[0]:
        if not np.isfinite([x1, y1, x2, y2, score, class_id]).all():
            raise ValueError("Non-finite graph output")
        if score < confidence:
            continue
        c = int(class_id)
        if c != class_id or c not in names or not 0 <= score <= 1:
            raise ValueError("Unexpected class ID or confidence in graph output")
        box = (float(np.clip((x1 - left) / scale, 0, width)), float(np.clip((y1 - top) / scale, 0, height)),
               float(np.clip((x2 - left) / scale, 0, width)), float(np.clip((y2 - top) / scale, 0, height)))
        detections.append((c, box, float(score)))
    return detections


def compare_detections(torch_rows, onnx_rows):
    used_a, used_b, matches = set(), set(), []
    pairs = sorted(((iou(a[1], b[1]), ai, bi) for ai, a in enumerate(torch_rows)
                    for bi, b in enumerate(onnx_rows) if a[0] == b[0]), reverse=True)
    for overlap, ai, bi in pairs:
        if overlap < .5:
            break
        if ai in used_a or bi in used_b:
            continue
        used_a.add(ai)
        used_b.add(bi)
        a, b = torch_rows[ai], onnx_rows[bi]
        matches.append((overlap, abs(a[2] - b[2]), max(abs(x - y) for x, y in zip(a[1], b[1]))))
    def column(index, reducer):
        return reducer(row[index] for row in matches) if matches else None

    return dict(torch_count=len(torch_rows), onnx_count=len(onnx_rows), matched=len(matches),
                unmatched_torch=len(torch_rows) - len(matches), unmatched_onnx=len(onnx_rows) - len(matches),
                minimum_iou=column(0, min), max_confidence_difference=column(1, max),
                max_box_coordinate_difference_px=column(2, max))


def export_and_compare(yolo, best, images, names, reports, imgsz=640, confidence=.25):
    import cv2
    import onnx
    import onnxruntime as ort
    import torch

    if not images:
        raise ValueError("Choose representative validation images for export comparison")
    model = yolo(str(best), task="detect")
    if dict(model.names) != names:
        raise ValueError("Checkpoint class IDs differ from the approved class mapping")
    output = Path(model.export(format="onnx", imgsz=imgsz, dynamic=False, batch=1,
                               quantize=32, simplify=False, opset=17, nms=False, device="cpu"))
    graph = onnx.load(output)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
    metadata = inspect_onnx(session, {node.op_type for node in graph.graph.node})
    metadata.update({"sha256": digest(output), "best_pt_sha256": digest(best), "opset": 17,
                     "opset_imports": {entry.domain or "ai.onnx": entry.version for entry in graph.opset_import},
                     "runtime_version": ort.__version__, "model_classes": names,
                     "reference_checkpoint": best.name, "confidence_threshold": confidence,
                     "input_height": imgsz, "input_width": imgsz})
    report = reports / "onnx_validation.json"
    write_json(report, metadata)
    if (len(metadata["inputs"]) != 1 or len(metadata["outputs"]) != 1
            or metadata["inputs"][0]["shape"] != [1, 3, imgsz, imgsz]
            or any(tensor["dtype"] != "tensor(float)" for tensor in metadata["inputs"] + metadata["outputs"])
            or metadata["postprocessing"] != "end_to_end_no_external_nms"
            or metadata["exported_names"] != names):
        raise ValueError(f"Unexpected ONNX interface. Inspect {report} before browser integration.")
    input_name = metadata["inputs"][0]["name"]
    net = yolo(str(best), task="detect").model.float().eval().cpu()
    net.end2end = True
    if not net.end2end:
        raise ValueError("The PyTorch reference lacks the exported one-to-one detection head")
    results = []

    def pytorch(data):
        with torch.inference_mode():
            raw = net(torch.from_numpy(data))
        return (raw[0] if isinstance(raw, tuple) else raw).detach().cpu().numpy()

    def runtime(data):
        return session.run(None, {input_name: data})[0]

    warm = np.zeros((1, 3, imgsz, imgsz), np.float32)
    # Time only synchronous model execution and tensor result retrieval on the CPU.
    warm_output = runtime(warm)
    if warm_output.ndim != 3 or warm_output.shape[0] != 1 or warm_output.shape[-1] != 6:
        raise ValueError(f"Unexpected ONNX output layout: {warm_output.shape}")
    net.set_head_attr(max_det=warm_output.shape[1], agnostic_nms=False)
    pytorch(warm)
    total_pt, total_ort = 0., 0.
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read parity image: {path.name}")
        data, transform = letterbox_bgr(image, imgsz, imgsz)
        start = time.perf_counter()
        pt = pytorch(data)
        middle = time.perf_counter()
        ort_output = runtime(data)
        end = time.perf_counter()
        total_pt += (middle - start) * 1000
        total_ort += (end - middle) * 1000
        comparison = compare_detections(decode_end_to_end(pt, transform, confidence, names),
                                        decode_end_to_end(ort_output, transform, confidence, names))
        results.append(dict(image=path.name, raw_max_abs_difference=float(np.abs(pt - ort_output).max())
                            if pt.shape == ort_output.shape else None, **comparison))
    metadata["observed_output_shape"] = list(ort_output.shape)
    metadata["comparison"] = results
    metadata["preprocessing"] = ("Letterbox to static canvas with RGB padding 114 and bilinear resize. "
                                 "Convert BGR to RGB, NCHW float32, divide by 255. "
                                 "Subtract letterbox offset from xyxy, divide by scale and clip to source image.")
    metadata["output_contract"] = ("Per detection row: x1,y1,x2,y2,confidence,class_id in canvas pixels. "
                                   "Filter by confidence. The graph runs the YOLO26 end-to-end top-k head; no external NMS.")
    metadata["parity_convention"] = ("Shared letterbox, YOLO26 one-to-one head, top-k limit and confidence threshold. Same-class greedy matches "
                                     "require IoU ≥ 0.50. Raw tensor differences are sensitive to the ordering of tied scores.")
    metadata["cpu_latency_ms"] = {"pytorch": total_pt / len(results), "onnxruntime": total_ort / len(results)}
    write_json(report, metadata)
    write_json(best.parent.parent / "model_metadata.json", metadata)
    bench = reports / "inference_benchmark.csv"
    rows = [row for row in read_table(bench if bench.is_file() else None) if row["workload"] != "onnx_comparison"]
    rows.extend(dict(workload="onnx_comparison", backend=backend, device="CPU",
                     stage="model_forward", mean_ms=value) for backend, value in metadata["cpu_latency_ms"].items())
    write_csv(bench, ("workload", "backend", "device", "stage", "mean_ms"), rows)
    return output, metadata
