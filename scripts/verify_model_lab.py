"""Verify private V2 ONNX files against export and validation-only selection receipts."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.prepare_v2 import deterministic_json, digest
from scripts.v2_benchmark import MODE
from scripts.verify_browser_model import verify

BENCHMARK = "f19a2394aaa257d7f367ddcf0bd9cf8e25cf1c30c10bc2b21f78950cb42ca82e"
MODELS = ("v2n_finetuned", "v2s_comparison")
V1 = "82c082c75af022900525d260f1e5b6764ae58fcff1181044440ca6266281f3ff"
PHASE8C_SELECTION = "497da31f17ca51bb597a59ab483d4269a41a0c058c2c4479f0e8fc147c67d8a5"
PHASE8C_CHECKPOINTS = {
    MODELS[0]: "bd340114637e94a3b251cf3c6f4d372d2b288a90188cc9413a123bf77aa53f7c",
    MODELS[1]: "ed072dbcfcd223ade8be6f30d902f54d2cf957b49e39a332f11dc5dafdb695c9",
}
PARITY_EVIDENCE = ("parity_results.json", "raw_parity_results.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def verify_package(package, selection_path, selection_sha, *, checkpoint_pins=None):
    selection = read_json(selection_path)
    declared = selection.pop("sha256", None)
    if (not is_hash(selection_sha) or declared != selection_sha
            or hashlib.sha256(deterministic_json(selection)).hexdigest() != selection_sha
            or selection.get("mode") != MODE or selection.get("benchmark_sha256") != BENCHMARK
            or selection.get("selection_metric") != "val_map50_95" or selection.get("selected_v2") != MODELS[1]):
        raise ValueError("Frozen validation-selection receipt disagrees with the pinned benchmark or selection SHA-256.")
    export_path = package / "export_receipt.json"
    export = read_json(export_path)
    if export.get("benchmark_sha256", BENCHMARK) != BENCHMARK or export.get("selection_sha256", selection_sha) != selection_sha:
        raise ValueError("The export receipt references a different benchmark or validation selection.")
    entries = export.get("models", export)
    verified = {}
    for model in MODELS:
        record = entries.get(model)
        checkpoint = selection.get("checkpoints", {}).get(model, {})
        frozen_hash = checkpoint.get("checkpoint_sha256")
        if (not isinstance(record, dict) or not is_hash(frozen_hash) or checkpoint.get("split") != "val"
                or checkpoint.get("benchmark_sha256") != BENCHMARK or checkpoint.get("mode") != MODE):
            raise ValueError(f"Missing export or frozen validation checkpoint evidence for {model}.")
        if checkpoint_pins is not None and frozen_hash != checkpoint_pins[model]:
            raise ValueError(f"Frozen selection checkpoint SHA-256 differs from the original {model} pin.")
        output_hashes = [record[key] for key in ("onnx_sha256", "sha256") if key in record]
        checkpoint_hashes = [record[key] for key in ("checkpoint_sha256", "best_pt_sha256") if key in record]
        graph = package / f"{model}.onnx"
        actual = digest(graph)
        if (not output_hashes or any(value != actual for value in output_hashes) or actual == V1
                or not checkpoint_hashes or any(value != frozen_hash for value in checkpoint_hashes)
                or not 0 < graph.stat().st_size <= 128 * 1024 * 1024):
            raise ValueError(f"ONNX bytes or checkpoint lineage failed verification for {model}.")
        if "size_bytes" in record and record["size_bytes"] != graph.stat().st_size:
            raise ValueError(f"ONNX file size differs from the export receipt for {model}.")
        contract = verify(graph)
        contract.update(architecture="YOLO26n" if model == MODELS[0] else "YOLO26s", checkpoint_sha256=frozen_hash)
        verified[model] = contract
    if len({item["sha256"] for item in verified.values()}) != len(MODELS):
        raise ValueError("The V2 ONNX files have identical hashes.")
    evidence = {name: digest(package / name) for name in
                ("export_receipt.json", *PARITY_EVIDENCE) if (package / name).is_file()}
    return dict(schema=1, benchmark_sha256=BENCHMARK, selection_sha256=selection_sha,
                selected_v2=selection["selected_v2"], models=verified, evidence_sha256=evidence)


def verify_phase8c(package):
    selection = package / "selection.json"
    benchmark = package / "benchmark_comparison.json"
    required = [*(package / f"{name}.onnx" for name in MODELS), package / "export_receipt.json",
                *(package / name for name in PARITY_EVIDENCE), selection, benchmark]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required Phase 8C files:\n" + "\n".join(missing))
    historical = read_json(benchmark)
    if (historical.get("benchmark_sha256") != BENCHMARK or historical.get("selection_sha256") != PHASE8C_SELECTION
            or historical.get("validation_selected_v2") != MODELS[1]
            or historical.get("scope") != "Historical V1 benchmark, shared eligible subset"
            or set(historical.get("benchmark_test_metrics", {})) != {"v1_baseline", *MODELS}):
        raise ValueError("benchmark_comparison.json does not describe the pinned historical experiment.")
    for name in PARITY_EVIDENCE:
        read_json(package / name)
    receipt = verify_package(package, selection, PHASE8C_SELECTION, checkpoint_pins=PHASE8C_CHECKPOINTS)
    receipt["evidence_sha256"].update({selection.name: digest(selection), benchmark.name: digest(benchmark)})
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    args = parser.parse_args()
    if bool(args.selection) != bool(args.selection_sha256):
        parser.error("Provide both --selection and --selection-sha256 for a different package layout.")
    try:
        receipt = (verify_package(args.package, args.selection, args.selection_sha256) if args.selection
                   else verify_phase8c(args.package))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    path = args.package / "model-lab-receipt.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(path)


if __name__ == "__main__":
    main()
