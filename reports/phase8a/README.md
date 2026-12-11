# Phase 8A model diagnostic and generalization audit

## What was measured

The repository ONNX artifact passed the ONNX checker and the Phase 6 contract
verification. Its SHA-256 is
`82c082c75af022900525d260f1e5b6764ae58fcff1181044440ca6266281f3ff`.
Chromium 156 ran the actual browser Worker and an instrumented WASM session
using the same model, production decoder and parser. Their detections agreed
on six inputs. Python ONNX Runtime 1.32.0 ran each original file using Phase 3
OpenCV preprocessing and reran each captured browser input tensor. The tests
used two repository illustrations and four synthetic fixtures.

| Input | Max absolute input difference on [0, 1] | Browser / Python detection counts at 0.10, 0.15, 0.25, 0.50 |
| --- | ---: | --- |
| Kitchen illustration | 0 | 2 / 2, 1 / 1, 1 / 1, 1 / 1 |
| Collections illustration | 0.003922 | 3 / 3, 1 / 1, 1 / 1, 1 / 1 |
| RGB color chart | 0 | 0 / 0 at all four thresholds |
| Odd-size opaque gradient | 0.003922 | 0 / 0 at all four thresholds |
| JPEG with EXIF orientation 6 | 0.003922 | 0 / 0 at all four thresholds |
| Transparent PNG | 0.552941 | 0 / 0 at all four thresholds |

All detections above threshold matched by class at IoU ≥ 0.50, with zero
unmatched detections on these inputs. The two illustrations retained banana
at 0.25. At 0.10 the kitchen also produced a lipstick prediction, and the
collections image also produced milk and sunscreen predictions. These
illustrations have no ground truth in this audit. On the kitchen image at
0.25, the score difference was `1.79e-7` and the maximum box coordinate
difference was `0.000092 px`. The largest ranked score difference on identical
browser tensors across the six inputs was `4.18e-7`. Raw coordinate and class
arrays do not align row for row throughout TopK. Numerous low-scoring rows
change positions, so compare the detections at the operating threshold and
inspect near-threshold rows before interpreting ranked raw errors.
[Machine-readable fixture results](fixture_results.json)

The approved dataset, saved `best.pt`, and the exact reported failure images
were unavailable in Cloud. The production origin was outside the Cloud
egress allowlist, and its HTTPS request returned a proxy 403 before reaching
Vercel. The measurements above cover the local ONNX path on these inputs.
Production artifact delivery, deployed browser behavior, all-class parity,
and the reported external errors remain unverified.

## Browser path vs. Phase 3 reference

The Phase 3 export reference explicitly builds one square input for both
PyTorch and ORT. Its separate validation and held-out metric path calls
Ultralytics `model.val`. The 86.38% mAP@50 measures performance over the
approved test set and a range of operating points. It cannot resolve recall
for one image at the scanner's 0.25 threshold. Compare against the saved
one-to-one export reference before diagnosing a deployment defect.
[Phase 3 export source](../../scripts/model_export.py) ·
[Phase 3 evaluation source](../../scripts/model_evaluation.py)

| Item | Finding |
| --- | --- |
| Channels, layout, range | The browser writes R, G, B into separate planes as Float32, scaled by 1/255. The reference converts OpenCV's BGR into RGB and transposes to the same NCHW layout. The channel chart matched element for element. |
| Letterbox | Both target 640 × 640, use the smaller side ratio, round resized sizes to nearest with ties-to-even, and center with RGB 114 padding. Splitting odd padding puts the extra pixel on the right or bottom. The browser clamps each resized dimension to at least one pixel. The reference failed on a synthetic 1300 × 1 input whose smaller axis rounded to zero. |
| Resize and interpolation | Browser preprocessing implements fixed-point bilinear sampling. The reference calls OpenCV INTER_LINEAR. The resize fixtures and collections illustration showed differences of about one intensity level at some pixels. The kitchen input matched exactly. |
| Image decoding and orientation | The Worker sets createImageBitmap orientation to from-image and disables automatic color-space conversion on decode before drawing to a canvas. OpenCV performs its own decoding and EXIF handling. Both paths oriented the orientation-6 fixture from 777 × 517 to 517 × 777. The browser composites alpha over RGB 114, while the OpenCV color path drops alpha. That produced large tensor differences on the transparent fixture. ICC variants, other EXIF values, device/browser differences, and animated formats were outside this run. |
| Input and output contract | The verified graph uses images FP32 [1,3,640,640] and output0 FP32 [1,1000,6]. Rows are canvas-pixel xyxy, confidence, and class ID. Embedded names and browser metadata agree in order for all twelve IDs. |
| Confidence and caps | The graph performs TopK and has no external NMS. The application requests detections down to 0.05, starts the review slider at 0.25, and applies a Float32 inclusive cutoff. It has no additional per-class NMS or detection-count cap. Raising the slider can hide otherwise valid candidates and only visible candidates are saved. The scanner also restricts supported image MIME types and upload size, and the worker limits decoded images to 40 megapixels. |
| Coordinates and exclusions | Both paths subtract letterbox origin, divide by the original uniform scale, and clip to source dimensions. Browser records are normalized for rendering and reject non-finite, out-of-range, inverted, and clipped zero-area rows. The Phase 3 decoder can retain a clipped degenerate row. Diagnostic reports expose exclusions when aligning that policy. |
| Integrity | The Worker checks size, SHA-256, names, input/output signatures, and runtime metadata. Matching the live deployed artifact to the trusted repository hash still requires a client that can reach Vercel. |

[Browser preprocessing](../../frontend/src/domain/onnx/preprocess.ts) ·
[Worker](../../frontend/src/domain/onnx/inference.worker.ts) ·
[Output parser](../../frontend/src/domain/onnx/contract.ts)

## Dataset investigation

The Phase 3 configuration records 5,537 approved images, 10,067 boxes, and
1,806 manifest groups. The declared train, validation, and test splits contain
3,832/887/818 images and 7,099/1,419/1,549 boxes. The Phase 2A counts recorded
before mapping and group deduplication were milk 2,539, egg 1,770, banana 1,755,
apple 977, lipstick 161, toothbrush 125, and shampoo 91. These counts describe
earlier label availability. They cannot establish the class balance or
effective independent group counts in the approved split.
[Phase 3 dataset receipt specification](../../configs/phase3.yaml) ·
[Phase 2A counts recorded in the Phase 2B config](../../configs/phase2b.yaml)

Phase 2B's approval validation checks image and annotation hashes and rejects
a manifest group or exact image hash spanning splits. Near-duplicate detection
uses dHash with horizontal mirrors. Strong cropping, rotation, subtle packaging
changes, or unresolved capture sessions can still leave related material
undetected. A trusted source annotation can omit visible objects. Existing
configuration and rules allow trusted structurally valid annotations without
an individual completeness review. The audit can quantify candidate visual
matches and known augmentation/lineage flags. It requires the approved archive
to count such cases and a reviewer to decide if they are leakage or omissions.
[Approved dataset validation](../../scripts/prepare_dataset.py) ·
[Trusted public-source policy](../../scripts/trusted_public.py)

The notebook exports source/split/class counts, group counts, lineage flags,
annotated box areas, class pair co-occurrence, and candidate cross-split
visual groups. Its manual queue samples independent groups for apple, milk,
egg, shampoo, lipstick, and toothbrush. Check these questions against the
review previews and record observed counts in the review CSV.

- **Apple and egg** · Are all visible items labeled, with one tight box per
  individual item? Review cartons, piles, occlusions, and isolated instances.
  Compare white-background and shelf scenes.
- **Milk and shampoo** · Does each source rely on a few package shapes, brands,
  backgrounds, or text-heavy labels? Review the terms for liquid, carton,
  bottle, and grouped display units. Include sunscreen and lipstick in
  the comparison because they are the reported wrong classes.
- **Lipstick and toothbrush** · Check box sizes, multiple products in one
  pack, label scope, and class consistency across independent groups.
- **Mixed scenes** · Check for visible objects left unlabeled, annotation
  conventions for multiple instances, and source-specific pairings. Low
  co-occurrence in label files can reflect missing labels.

The approved images and review ledger were unavailable here. Brand diversity,
visual style, augmentation prevalence, residual leakage, individual-vs-group
box counts, and actual annotation completeness remain open.

## Root-cause tests and improvement plan

1. Reproduce the reported failures with the exact original files on the deployed
   scanner and in Colab. Record the browser/device, model hash, MIME type,
   orientation, and thresholds. If the deployment differs from the local
   Worker on identical inputs, inspect the hosted artifact, Worker version,
   decode path and platform before changing the data.
2. Look first for disagreements between Python ORT and browser WASM on the
   identical captured tensor. A difference that disappears with identical
   tensors points to decoding or preprocessing. If PyTorch and Python ORT
   disagree on the reference tensor, investigate checkpoint identity, the
   end-to-end head/export and threshold crossings. If all three agree on a miss
   or confusion, first check the score sweep and box supervision. Shared misses
   still need a contrast between labeled validation and independent photos.
3. Confirm domain shift and problematic annotation conventions with independent
   groups and manual review. Compare high-scoring banana cases with the weaker
   classes in the same capture conditions. Test whether the model has learned
   packaging or backgrounds as shortcuts. These are hypotheses.
4. Lock an independently labeled boarding-house test set before any fine-tuning.
   Track per-class recall and precision at the intended threshold, confusion
   pairs, small/multiple-instance misses, and browser latency/size. Compare
   every candidate against V1 on the same fixtures and independent set.

| Option | When it helps | Cost and limitation |
| --- | --- | --- |
| A · Fix browser preprocessing/inference | Choose this first if same-image comparisons isolate deploy/runtime or decoding behavior. Standardize the alpha/decode policy if it affects real photos. | CPU/browser engineering and regression testing. Same-output misses need another explanation. |
| B · Improve data and fine-tune YOLO26n | Correct missing, contradictory, grouped, or implausible boxes and add independent diverse examples for weak classes. | Targeted labeling and a Colab GPU run. Requires a frozen test set and a new export/parity check. |
| C · Train YOLO26s on the controlled data | Compare capacity after data quality and V1 behavior are established. | Extra GPU memory, training time, model size and browser latency. The same incomplete supervision can remain limiting. Benchmark on target phones. |
| D · Collect a boarding-house dataset | Directly tests transfer and gives examples of the backgrounds, packages, and mixed scenes students encounter. | Collection, consent and annotation time. Group by session, device and scene, hold out groups, and balance diversity rather than repeated frames. |
| E · Improve multi-category completeness | Exhaustive per-instance annotation reduces false background supervision in crowded scenes. | Significant image-by-image review time. Start with a focused subset and document class and pack/group conventions. |

Prioritize the diagnostic gate, then D and E. Run B only after the data review
confirms actionable supervision gaps. Consider C after a controlled YOLO26n
comparison. Keep baseline V1 available for every comparison.

## Check the egg photo hashes

The project owner identified `telur (1).jpg` and `telur.jpg` as two filenames
for the same photo. The private Phase 8A backup can establish whether they
were byte-identical. After mounting Drive in Colab, run this read-only check.
If the hashes differ, compare the original images visually because a JPEG
can be re-encoded without changing which photo it shows.

```python
import json
from pathlib import Path
from zipfile import ZipFile

backup = Path("/content/drive/MyDrive/KostMate/phase3/diagnostics/baseline-20261210T050311Z")
egg_filenames = {"telur (1).jpg", "telur.jpg"}
found_pair = False
for archive in sorted(backup.rglob("diagnostics.zip")):
    with ZipFile(archive) as exported:
        report = json.loads(exported.read("parity/diagnostics.json"))
    hashes = {case["file"]: case["sha256"] for case in report["manifest"]["cases"]
              if case["cohort"] == "external" and case["file"] in egg_filenames}
    if hashes.keys() == egg_filenames:
        found_pair = True
        print(archive, hashes, "Byte-identical" if len(set(hashes.values())) == 1 else "Different SHA-256")
if not found_pair:
    print("No archived Phase 8A run contained both filenames.")
```

## Run the full diagnostic

1. Open [05_model_diagnostics.ipynb](../../notebooks/05_model_diagnostics.ipynb)
   in Colab and use a Python CPU runtime. A GPU is unnecessary.
2. Run A and mount Drive. Run B to restore the verified approved dataset from
   `MyDrive/KostMate/phase2b/trusted-20261210T040440498433Z-approved.zip` and copy
   `weights/best.pt`, `weights/best.onnx`, and `model_metadata.json` from
   `MyDrive/KostMate/phase3/experiments/baseline_yolo26n/baseline-20261210T050311Z/`.
   The metadata must be the original Phase 3 export receipt. B verifies dataset
   approval, the checkpoint hashes, and identity with the deployed baseline
   file tracked in Git before loading the PyTorch checkpoint.
3. Run C and upload the original external failure photos. Include optional
   same-stem YOLO labels for manually verified photos. Check the printed
   validation coverage across all 12 classes. Run D with Chromium capture
   enabled. It compares `0.10`, `0.15`, `0.25`, and `0.50` for each image.
   If the browser installation fails, obtain Python-only results by disabling
   capture and keep browser parity pending.
4. Run E to view images, produce the full dataset audit, and inspect the
   manual-review queue. Run F to save the private ZIP and audit folder under
   `MyDrive/KostMate/phase3/diagnostics/baseline-20261210T050311Z/`.

To reproduce the local ONNX-only fixture measurements, use these commands at
the repository root after installing the Phase 3 Python dependencies and
Node.js 22+. Set `PLAYWRIGHT_CHROMIUM_PATH` if using system Chromium.

```sh
npm --prefix frontend ci
(cd frontend && npx playwright install chromium)
work=$(mktemp -d)
python tests/make_model_diagnostic_fixtures.py "$work/fixtures"
python -m scripts.diagnostic_dataset prepare "$work/inputs" --fixtures "$work/fixtures"
node frontend/diagnostics/capture.mjs "$work/inputs/manifest.json" "$work/browser"
python -m scripts.model_diagnostics "$work/inputs/manifest.json" \
  frontend/public/models/kostmate-yolo26n.onnx "$work/parity" --browser "$work/browser"
```

The diagnostic JSON records all above-threshold detections, their matched or
unmatched indices, optional label matches, and ranked raw differences. The
compressed NPZ files contain the input and output tensors. Use the labels and
runtime comparisons together when estimating domain shift.
