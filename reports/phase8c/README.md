# Phase 8C Model Comparison Lab

## Audit and measured results

- The Vite SPA uses React Router and a production scanner with a dedicated ONNX worker. The scanner loads the bundled V1 graph and its metadata from `frontend/public/models`, checks SHA-256 and size, and verifies tensor metadata after session creation. Its default provider is WASM with optional WebGPU. Phase 8C preserves that path and artifact. [Phase 8A browser audit](../phase8a/README.md)
- Both workers use the same FP32 RGB letterbox, EXIF handling, normalized coordinate restoration, confidence cutoff, and end-to-end parser. The 640 × 640 input composites transparent pixels over RGB 114 before resizing. Phase 8A measured a substantial input difference from the OpenCV path that drops alpha, so the Phase 8C controlled test gives Python the actual browser-built tensor. Close scores can reorder below the cutoff where YOLO uses TopK. Compare thresholded boxes by class and IoU before interpreting raw row differences.
- Compatibility requires a self-contained graph, FP32 `images [1,3,640,640]` and `output0 [1,1000,6]`, opset 17, the frozen 12-class order, and the end-to-end TopK head. A dynamic graph, quantized graph, changed class order, output with pre-NMS scores, or unsupported WASM operator requires investigation. Python graph checks and browser runtime checks cover different failure modes.
- The checked-in V1 graph verified at SHA-256 `82c082c75af022900525d260f1e5b6764ae58fcff1181044440ca6266281f3ff` and 9,826,839 bytes. Both V2 ONNX files, the V2 export receipts, and the frozen selection receipt were unavailable in this workspace. Their verification and all-model browser parity remain pending. The installation workflow keeps the V2 weights local and out of the frontend build.
- Python ONNX Runtime 1.32.0 and Chromium 156.0.8078.79 with ONNX Runtime Web 1.31.1 agreed on V1 for all four image cases at 0.10, 0.15, 0.25, and 0.50. Each case retained one detection per threshold, with zero unmatched detections. Minimum matched IoU was 0.99999979 and maximum absolute confidence delta was 0.00000060. Fixtures are variations of the repository kitchen illustration and contain no accuracy labels. [V1 artifact receipt](v1-artifact.json) · [Browser parity report](browser-parity-v1.json)
- The project owner reported historical benchmark mAP50 of 86.38%, 80.82%, and 82.20% for V1 Nano, V2 Nano, and V2 Small respectively. The owner also reported successful controlled PyTorch–ONNX parity for both V2 exports. V1 remains the production model and V2 Small remains the V2 candidate selected on validation. The historical benchmark, diagnostic photos, and runtime parity report serve distinct purposes from a sealed external test.

## Run locally

From the repository root on `feature/model-comparison-lab`:

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the Vite URL at **/model-lab**. For V1 alone, uncheck both V2 models, select a JPG, PNG or WebP, and run the comparison. Load and verify time includes fetching or reading graph bytes, hashing, and session creation. Each selected model runs twice in one WASM session, with the second run reported as warm inference. Models run sequentially, each session releases after its run, and the worker terminates after completion. The shared preprocessing time covers one decode and letterbox pass. Threshold changes reparse the cached FP32 outputs and update postprocessing time, boxes, counts and exports.

### Enable both V2 models

Keep the extracted package and Notebook 07 receipts outside the repository. The V2 package needs `v2n_finetuned.onnx`, `v2s_comparison.onnx`, and `export_receipt.json`. The existing parity JSON files can stay beside them. Use the original validation-only selection receipt from Notebook 07 Stage D and its separately recorded SHA-256.

From the repository root with the CV dependencies installed:

```sh
python -m scripts.verify_model_lab /absolute/path/KostMate-V2-Verified-ONNX \
  --selection /absolute/path/frozen-selection.json \
  --selection-sha256 PINNED_SELECTION_SHA256
```

The verifier checks the exact ONNX hash, checkpoint SHA-256 from the export receipt against the frozen selection, benchmark identity, and the graph contract. The accepted export receipt layout has records keyed by model ID, at the top level or under `models`. Each needs `onnx_sha256` or `sha256`, and `checkpoint_sha256` or `best_pt_sha256`. Compare the actual package schema before adapting a differently structured receipt. The verifier writes a fresh `model-lab-receipt.json` beside the graphs and refuses to overwrite an earlier verification receipt. The local browser file chooser checks the graph bytes against this generated receipt. Keep the generated receipt and original package together under your control.

Select the generated receipt and both ONNX files together in **Verified V2 package**, then select a photo and use **Run comparison**. Models with missing or invalid files have their own error state. The lab uses local file reads for V2 weights and user images. The production scanner only loads the bundled V1 weights.

### Repeat controlled browser parity

From the repository root, use a fresh work directory and a configured Python environment. Install Chromium with `npx playwright install chromium` in `frontend`, or point `PLAYWRIGHT_CHROMIUM_PATH` at an existing executable.

```sh
python -m scripts.model_lab_parity fixtures /tmp/kostmate-lab-cases
cd frontend
node diagnostics/capture.mjs /tmp/kostmate-lab-cases/manifest.json /tmp/kostmate-lab-capture \
  --model-lab /absolute/path/KostMate-V2-Verified-ONNX
cd ..
python -m scripts.model_lab_parity compare /tmp/kostmate-lab-cases/manifest.json \
  /tmp/kostmate-lab-capture /tmp/kostmate-lab-parity.json \
  --package /absolute/path/KostMate-V2-Verified-ONNX
```

For V1-only runs, omit the package path after `--model-lab` and omit `--package`. Keep the capture directory local if you substitute private cases. Captures include browser input tensors. The JSON report retains counts, class IDs, scores, IoUs, missing detections, and raw ranked differences. Read `all_models_measured` before using it as a three-model parity report.

### Import reviewed ground truth

Annotate the oriented original independently of model predictions. Use normalized top-left `x`, `y`, `width`, and `height`, with the frozen class IDs. Run the comparison to see the source file SHA-256, then import a JSON such as:

```json
{
  "imageSha256": "paste-the-displayed-sha256",
  "source": "Original publisher URL, attribution or capture notes",
  "scope": "external_candidate",
  "boxes": [{"classId": 0, "bounds": {"x": 0.15, "y": 0.20, "width": 0.25, "height": 0.25}}]
}
```

Use `diagnostic` for inspected photos and `historical` for benchmark cases. Use an empty `boxes` list only for reviewed images without target objects. The lab matches boxes one-to-one at IoU ≥ 0.50, first by correct class, then by overlapping wrong class. Wrong-class pairs have their own outcome, and the unmatched counts cover the remaining predictions and annotations. JSON and CSV include provenance and matching evidence where supplied. Independent evaluation still requires a separately reviewed and sealed set with rights, lineage, and overlap checks. This local report produces counts per image and threshold.

The earlier apple, milk, egg, sunscreen and mixed-object cases make a useful diagnostic replay once the original photos are available. Keep those outcomes separate from any subsequent external evaluation.

## Regression results

- 106 Python tests and 18 frontend unit tests passed.
- All 14 Chromium development E2E tests passed with one worker. The first run with two workers timed out in the existing mock Supabase inventory write retry case. It passed on the sequential rerun.
- All three production-build browser tests passed against local Vite preview. They cover direct routes and asset routing, original V1 bytes and guest WASM scanning, and narrow and desktop layouts.

## Complete the pinned Phase 8C package verification

Place the seven original files together outside the repo, for example at
`/workspace/shared/KostMate-V2-Verified-ONNX/`. The expected files are
`v2n_finetuned.onnx`, `v2s_comparison.onnx`, `export_receipt.json`,
`parity_results.json`, `raw_parity_results.json`, `selection.json`, and
`benchmark_comparison.json`. All seven were unavailable during the follow-up
Cloud run. No V2 artifact receipt, V2 smoke test result, or three-model browser
parity report was produced.

Use the installed CV Python environment from the repo root:

```sh
package=/workspace/shared/KostMate-V2-Verified-ONNX
python -m scripts.verify_model_lab "$package"
python -m scripts.model_lab_parity fixtures /tmp/kostmate-lab-cases
(
  cd frontend
  node diagnostics/capture.mjs /tmp/kostmate-lab-cases/manifest.json /tmp/kostmate-lab-capture --model-lab "$package"
  KOSTMATE_MODEL_LAB_PACKAGE="$package" npm run test:e2e -- --project=guest e2e/model-lab.spec.ts
)
python -m scripts.model_lab_parity compare /tmp/kostmate-lab-cases/manifest.json \
  /tmp/kostmate-lab-capture /tmp/kostmate-lab-parity.json --package "$package"
```

The pinned intake command verifies the canonical selection digest, both
original V2 checkpoint pins and the historical comparison linkage. It also
records hashes for the prior parity reports as source evidence. The new
Chromium report records model load, first inference and warm inference
times, counts, class matches, minimum matched IoU, maximum confidence delta,
unmatched detections, and run/release events. The gate still requires no
unmatched detections, all matched IoUs ≥ 0.99, and every matched confidence
delta ≤ 0.001. The smoke test expects rendered boxes at 0.10 for all models on
a known diagnostic fixture. If the bundled illustration has no detections
for a model, investigate the parity outputs and use a fixed, previously
inspected diagnostic with `KOSTMATE_MODEL_LAB_SMOKE_IMAGE` to exercise overlays.

The [independent evaluation guide](independent-evaluation.md) covers internet sourcing,
licensing and provenance, reference-overlap screening, review, and sealing.

Follow-up regressions passed 107 Python tests, 18 frontend unit tests, 14
Chromium E2E tests, and three production-build browser checks. The artifact-gated
three-model smoke test was skipped. A V1 check of the updated capture code
verified load and warm inference timing, session release, and zero detection
discrepancies on the four controlled cases. The production scanner regression
observed only the pinned V1 ONNX request and no lab assets.
