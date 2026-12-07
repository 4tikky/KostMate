# Phase 1 feasibility recommendation

**Conditional Go for dataset acquisition and independent evaluation design.** Keep the model and class selection on hold. The five Roboflow projects could not be inspected or downloaded in Codex Cloud because the HTTPS CONNECT proxy returned 403 for both Universe and the official API. The bound API key was present; its authorization is unverified. No source license, attribution, source version, image count, class availability or annotation quality has been confirmed. The release gate for training is a licensed, measured and manually reviewed dataset.

## Sources and alternatives

Recheck all five requested sources first. Prefer original images, clear attribution and complete bounding boxes. Use these alternatives if a requested source is unavailable or lacks coverage.

| Alternative | Equivalent categories to investigate | License and attribution review |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | Apple, Banana, Bread, Tomato, Lipstick, Toothbrush appear in the [V7 class configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/open-images-v7.yaml). Verify box counts and class coverage in the official export. | Open Images documents CC BY 4.0 for annotations and CC BY 2.0 for images. Check per-image provenance and licensing because the dataset maintainers advise verifying each image. Record author and license credits. Full download was outside this run. |
| [COCO 2017](https://cocodataset.org/#termsofuse) | Banana, apple, toothbrush appear in the [COCO class configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml). Verify independent image counts and unseen in-domain performance. | COCO annotations use CC BY 4.0. Image rights vary by image. Keep only images with verifiable compatible licenses and record credits. Full download was outside this run. |
| First-party student photos with permission | All uncovered classes, initially Indonesian product packaging and multi-object kos scenes. | Obtain consent and an explicit license or permission for intended use. Avoid identifying information and private surroundings in distributed images. |

## Candidate scope pending evidence

There are **no approved final classes**. These tiers prioritize what to audit or collect. Promote a class only after verifying license, independent scene coverage, annotation completeness and a viable held-out evaluation split.

| Tier | Candidate | Reason or missing evidence |
|---|---|---|
| Minimum audit shortlist | apple | Known alternative category with a recognizable shape. Include varietal, cut/whole and lighting controls. |
| Minimum audit shortlist | banana | Known alternative category. Test individual bananas and bunches, with an explicit counting convention. |
| Minimum audit shortlist | toothbrush | Known alternative category. Check packaged and unpackaged examples and small objects near toiletries. |
| Balanced additions | tomato, bread | Known alternative categories. Tomato needs occlusion and clusters. Bread needs a decision on slices, loaves and packaging. |
| Balanced additions | toothpaste, shampoo, lipstick | Toothpaste needs controls against facial cleanser tubes. Shampoo needs controls against wash and lotion bottles. Lipstick has an alternative category, but caps, cartons and similar cosmetics need review. |
| Optional expansion | egg, milk, rice, onion | Define single egg versus carton; distinguish milk from similar cartons; choose packaged versus loose rice and cooked rice scope; verify onion varieties and similar produce. |
| Optional expansion | soap, face_wash, moisturizer, sunscreen | Establish a bar versus liquid soap rule, distinguish cleanser from toothpaste, and verify moisturizer and sunscreen definitions across lotions and near-identical bottles. |
| Postpone unless additional data resolves ambiguity | serum, mascara, foundation, eyeliner | Serum needs packaging variation and look-alike dropper controls. Mascara and eyeliner need distinct evidence for nearly identical tubes and reliable small-object coverage. Foundation needs a clear distinction across bottles, tubes and compacts. |

Exclude clothing from visual detection in this phase. Future inventory workflows can still register clothing manually.

## Architecture decision

| Factor | A. Single YOLO26 multiclass model | B. Three category models |
|---|---|---|
| Data compatibility and labels | Requires shared taxonomy and review of omitted targets across all mixed scenes. | Allows category-specific label policies and reduces cross-category missing-label risk. Omissions within each category still matter. |
| Imbalance | Requires joint checks of class, domain and source frequencies. | Category isolation reduces competition across categories. Rare within-category classes remain a problem. |
| Training and maintenance | One pipeline, export, update and regression suite. | Three training runs and export/regression suites, with separate version tracking. |
| Inference and browser memory | One loaded session and one inference per scan. Class-head and runtime memory need measurement on target hardware. | One category per scan can load one session. Scanning all categories costs multiple passes; retaining three sessions increases peak memory. |
| Model file size | One backbone and head. | Three backbones add aggregate download and storage cost. Category-on-demand may reduce per-session downloads. |
| ONNX | Validate parity after YOLO26 export and benchmark ONNX Runtime Web on mobile. | Same compatibility checks for each export plus session switching and cache behavior. |
| User experience | One mixed-inventory scan. | User selects a category or the app runs additional routing/passes. |

Prefer **Strategy A for a small MVP** if mixed-scene review establishes usable annotation completeness. It has lower integration overhead for one student and supports one scan. Revisit **Strategy B** if the audit confirms substantial cross-category omission that cannot be relabeled within the course. With zero audited sources, this preference is provisional.

## Domain fit and preparation estimates

Supermarket photos can overrepresent shelf fronts, repeated packaging, uniform aisle lighting and abundant instances. Kost environments can have warm or dim lighting, clutter, top-down views, handheld blur, small objects, partial packaging, occlusion and local Indonesian brands. Public scores alone cannot establish kos performance.

For an initial pilot, budget **30–50 independent held-out photos per shortlisted class** across several students or rooms, plus **30 mixed/negative scenes**, with varied brands, lighting, viewpoint, and occlusion. Use group IDs for rooms, physical products, capture sessions and bursts. Include visually related distractors. Collect the holdout independently of training data and avoid tuning on it. Budget **25–50 manually reviewed source images per retained class** as an initial sample, stratified across source, split and difficulty. Estimate relabeling time after timing the first 30 reviewed images. These numbers are planning estimates, not measured dataset sizes.

## Suggested first training baseline after review

Consider **YOLO26n at 640 px**, with a group-aware **70/15/15** train/validation/test split and a separate kos holdout. Start at **80 epochs** with **patience 15** and select by validation mAP50–95. Group all known duplicate/augmentation lineages and preserve scarce-class coverage where possible. Use moderate scale, translation and lighting/color variation and mirror only where label meaning is unchanged. Preserve tiny objects and readable packaging boundaries. Keep validation/test augmentation disabled. Track per-class AP50 and AP50–95, precision, recall, confusion, per-class count MAE, and false positives on negative scenes. For browser feasibility, measure ONNX parity, download bytes, warm/cold latency and peak memory on representative mobile hardware. A CUDA-enabled Colab GPU is a reasonable baseline environment after the dataset is approved.

YOLO detects observable categories. Expiration, contents, safety and exact brand require separate verified information. Any future expiration feature should rely on manufacturer information, user input and optional OCR.

Next phase for review is dataset preparation: confirm access and rights, complete the manual audit, decide classes and architecture, plan derived annotation corrections and freeze a group-aware split. Begin preparation only after review.
