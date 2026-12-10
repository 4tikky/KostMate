"""Verify the shipped Phase 3 ONNX artifact and emit its browser contract."""
import argparse
import json
from pathlib import Path

from scripts.prepare_dataset import digest
from scripts.model_export import inspect_onnx

CLASSES = ("apple", "banana", "bread", "egg", "lipstick", "milk", "moisturizer",
           "rice", "serum", "shampoo", "sunscreen", "toothbrush")


def verify(model_path, phase3_path=None):
    import onnx
    import onnxruntime as ort

    graph = onnx.load(model_path, load_external_data=False)
    if any(initializer.data_location == onnx.TensorProto.EXTERNAL for initializer in graph.graph.initializer):
        raise ValueError("Expected one self-contained ONNX file")
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    result = inspect_onnx(session, {node.op_type for node in graph.graph.node})
    opsets = {entry.domain: entry.version for entry in graph.opset_import}
    checksum = digest(model_path)
    if (result["inputs"] != [{"name": "images", "shape": [1, 3, 640, 640], "dtype": "tensor(float)"}]
            or result["outputs"] != [{"name": "output0", "shape": [1, 1000, 6], "dtype": "tensor(float)"}]
            or opsets.get("") != 17
            or result["postprocessing"] != "end_to_end_no_external_nms"
            or result["exported_names"] != dict(enumerate(CLASSES))):
        raise ValueError("Artifact does not match the reported Phase 3 model contract")
    if phase3_path:
        phase3 = json.loads(phase3_path.read_text())
        if (phase3.get("sha256") != checksum
                or any(phase3.get(field) != result[field] for field in ("inputs", "outputs", "postprocessing"))
                or phase3.get("exported_names") != {str(i): name for i, name in enumerate(CLASSES)}):
            raise ValueError("Independent Phase 3 metadata and model artifact disagree")
    embedded = session.get_modelmeta().custom_metadata_map
    return dict(sha256=checksum, size_bytes=model_path.stat().st_size,
                architecture="YOLO26n", opset=17, inputs=result["inputs"], outputs=result["outputs"],
                postprocessing=result["postprocessing"], classes=list(CLASSES),
                graph_has_topk=result["graph_has_topk"], graph_has_nms=result["graph_has_nms"],
                author=embedded.get("author"), license=embedded.get("license"),
                exporter_version=embedded.get("version"), independent_phase3_report_checked=bool(phase3_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--phase3-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.model, args.phase3_metadata)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
