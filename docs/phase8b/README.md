# Phase 8B · Dataset improvement for YOLO26 V2

## Evidence for the V2 plan

The project owner reported Phase 8A agreement across PyTorch, Python ORT and
Chromium WASM on 48 validation images and nine external file entries covering all twelve
classes. At 0.10, 0.15, 0.25 and 0.50, the reported matches were 94, 91, 84
and 71 with zero unmatched. All three backends reproduced the external
apple, milk, egg and mixed-scene failures. Examples include apple →
bread at about 0.225, milk → sunscreen at about 0.778, and egg → banana
at about 0.271. Raising the confidence threshold alone would leave the milk
false positive. Lowering it cannot correct class identity.

The approved V1 receipt records 5,537 images, 10,067 boxes and 1,806 groups.
The owner reported the following V1 training-group measurements.

| Apple | Banana | Bread | Egg | Lipstick | Milk | Moisturizer | Rice | Serum | Shampoo | Sunscreen | Toothbrush |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 108 | 285 | 197 | 260 | 43 | 318 | 160 | 89 | 49 | 35 | 99 | 50 |

Reported median normalized training box areas in Supermarket Items were
apple 0.013076, banana 0.017578, bread 0.012532, egg 0.008887 and milk
0.017012. The previews showed refrigerated scenes, small objects, noise and
apparent cutout artifacts. All lineage entries were reported as unverified.
The dHash audit found zero residual cross-split candidates using its threshold.
It could miss related photos and strong edits. The annotation statistics
recorded no cross-category pairs. That can reflect incomplete labels and
source sampling. Manual annotation review remains incomplete.

These are reported Phase 8A findings. The Phase 8B Cloud workspace has no
approved image tree, Phase 8A external originals, or private audit exports.
The V1 model, dataset files and manual labels were untouched. Local tests
exercise the workflow using synthetic images only.
[Baseline receipt specification](../../configs/phase3.yaml) ·
[Phase 8A audit methods](../../reports/phase8a/README.md)

## Improvement strategy

1. Start by collecting independent, confirmed original photos for cases V1
   misses. Prioritize lipstick, shampoo, toothbrush and serum for group
   diversity. Prioritize supermarket-to-household domain shift for apple,
   egg and milk. Include objects and retail packaging against plain and
   cluttered backgrounds. Add hard negatives and mixed-category examples.
   [Collection and annotation protocol](collection_and_annotations.md)
2. Add specific public sources where their box semantics and image rights
   check out. Record the version, original IDs and per-image owner/license
   when applicable. The COCO helper produces draft references and normalized
   YOLO labels for apple, banana and toothbrush. It never marks them reviewed.
   [Dataset candidate inventory](candidates.md)
3. Use the Phase 8A V1 audit previews or rerun its read-only dataset audit.
   Stratify review by source, class, independent group and area. In
   `v1_review.csv` use the V1 manifest filename and SHA-256 with `retain`
   or `exclude` and recorded evidence. Retain useful small boxes and
   scene context. Exclude confirmed severe augmentation artifacts, wrong
   semantic classes, unresolved group/instance labels or badly incomplete
   annotations from the V2 copy. Underrepresented classes should be replaced
   with reviewed independent positives before filtering them aggressively.
   Keep the original label and image files intact. A relabeled V1 image
   belongs in the new intake with an explicit original ID and provenance.
   Exclude the old row with evidence first so two label versions cannot be
   exported as exact duplicates.
4. Build V2 and review independent group counts, class and scene coverage,
   object-scale distributions, source/lineage counts, annotated previews and
   exclusions. A build is a candidate. `review_ready` reports minimum
   coverage and test-size goals. It cannot establish label correctness.
5. Freeze the development SHA-256 and retain the independently sealed test
   digest before either model experiment. Compare V1 and both proposed
   candidates on the same holdout only after choosing checkpoints and
   thresholds using validation. [Experiment design](../../configs/phase8b_experiments.yaml)

## Exclude an image after public batch admission

Open [the Phase 8B Colab notebook](../../notebooks/06_dataset_improvement_v2.ipynb).
Run Stage A to mount Drive, then run **B5** with the actual reviewer's name or ID
and the date of visual review. The cell registers `rf_milk_v1-4d446e264a057d90dccb`
for its stock photo watermark and unverified image-level usage rights. It derives
the SHA-256 from the admitted file and verifies both image and label against the
original receipt. It saves the record in `phase8b/intake/public_training_exclusions.csv`
on Drive. Identical reruns leave the register intact.

Run Stage E with the approved V1 and the existing independent test seal to build
a fresh candidate. Stage E requires the exclusion record whenever the identified
milk image is in intake. It also excludes exact SHA-256 copies from development.
The original intake files, admission receipt and rights records remain available
for audit. `reports/public_training_exclusions.csv` lists the decision and matched
rows, and the candidate development digest covers the exported register. Use the
fresh candidate if an earlier build preceded the exclusion.

## Intake manifest

Use [inputs.template.csv](inputs.template.csv), [licenses.template.csv](licenses.template.csv),
and optional [v1_review.template.csv](v1_review.template.csv) in a private
staging directory. Paths in the inputs CSV are relative to that directory.

| Field | Expected value |
| --- | --- |
| id and source | Unique simple ID for the row. Use `custom` for original custom captures. Use one source key per approved release or rights policy. Use corresponding V1 source keys in the rights register for material you can retain. |
| role | `development` for group-based train/val assignment, `train`, `val` or `test` for fixed roles, or `diagnostic` for previous Phase 8A images. Diagnostic rows have an image and group information. Leave their label, scene, rights and review fields blank. |
| image and label | Relative file paths. Provide a real empty label file for reviewed negatives. Use the frozen twelve-class mapping. |
| capture_session and original_id | Documented namespaced identifiers. Every variant of an original or burst in one session reuses the relevant identifier, even across sources. For public originals with an unknown session, use the original source/photo identifier as the conservative minimum and note the uncertainty. |
| product_groups | Optional semicolon-separated stable identifiers for physical instances or related capture inventory. Use different IDs for merely similar brands and never use a bare class name. A shared product ID places all connected images in one group. |
| lineage | `original`, `known_augmented`, or `unverified`. Only reviewed originals can enter evaluation. A derivative or unverified record directs its adaptive component to train. |
| scene | `single`, `same_category`, `mixed_category`, or `negative`. Based on supported annotated objects and the three KostMate categories. Test and development rows use the same definitions. |
| annotation_review and rights_ref | References to documented per-image completeness review and per-image rights evidence as required by the source. A COCO photo should reference its verified author/license record. Do not invent approval entries. |

The source rights register requires owner, release, license, attribution,
reviewer/date, evidence and usage scope. Set `private_training` for rights
limited to private project use and `redistribution` only with affirmative
evidence. The pipeline verifies that required rights records are present and
that per-image evidence is supplied where declared. It does not issue a legal
assessment. Review the actual terms and individual author evidence before
recording each row. V1 sources without sufficient source-level rights are
excluded, and a flagged potentially overlapping V1 example still participates
in leakage checks. Do not reuse the annotation license as the image license.

## Grouping, holdout and outputs

The [separate historical V1 benchmark](v1_benchmark_experiment.md) uses notebook
07. The independent external protocol below continues in notebook 06.

- V2 uses the verified approved dataset as read-only input. Eligible V1 train
  rows can be copied. V1 val/test rows remain reserved and outside V2 learning
  and its final independent test. Unverified V1 lineage does not enter validation.
- The candidate loader ranks eligible new development groups by rare-class
  and source availability and uses the recorded seed for reproducibility.
  The validation fraction is a target across adaptive development groups and explicitly assigned validation rows.
  The locked test is a separate collection. Report achieved composition and
  inspect deviations. Exact and mirrored dHash matches, known original and
  capture session IDs, documented product identities, and V1 manifest groups
  stay together. A test group connected to another role stops the build.
  Development groups connected to old diagnostic or baseline evaluation
  photos are excluded. An explicitly requested val collision stops the build.
  Near candidates are conservative and may include false matches.
- Register the eight unique Phase 8A diagnostic photos before building. Keep them outside
  development and independent test. Record the sealed SHA-256 separately.
  The test seal includes image and label bytes by hash, source rights,
  reviewed annotations and group metadata. The build requires the same
  receipt and externally retained digest, then verifies copies. The test
  directory never appears in the development YAML. Give the test files to a separate custodian to protect against accidental access. Do not tune against the held-out test results.
- Outputs include `development/data.yaml`, manifests, per-source rights,
  separately located `locked_evaluation`, seal, receipt, exclusion CSVs,
  class and scale stats, and annotated development previews. A reportable
  negative remains an empty YOLO annotation. Build adds no augmentation.
  Training-only transforms are specified as future experiment settings.

### Phase 8A diagnostic deduplication

The original diagnostic run covered nine filenames. The project owner confirmed
from the archived SHA-256 records that `telur (1).jpg` and `telur.jpg` were
byte-identical, then staged eight unique photos in Drive. Keep one copy of the
egg photo in diagnostic intake. The build minimum counts eight distinct image
SHA-256 hashes. The original case hashes stay in the private Phase 8A backup.
[Check the archived hashes from Colab](../../reports/phase8a/README.md#check-the-egg-photo-hashes)

## Custom annotation and intake

Use the external photo workflow when self-captured coverage is unavailable.
[Colab acquisition, rights review, and selection packages](external_acquisition.md)

Use the local annotation tool to prepare separate reviewed train, validation,
and manual-only test projects. Stage the reviewed exports with B6 before sealing
and building the candidate.
[Windows setup, collection checklist, and Drive layout](custom_annotation.md)

## Colab run order

Open [06_dataset_improvement_v2.ipynb](../../notebooks/06_dataset_improvement_v2.ipynb) in a
CPU Colab runtime. Mount Drive with the approved Phase 2B snapshot. Use the
candidate inventory to verify rights, then collect and annotate the first batch.
Stage the originals and ledgers under `MyDrive/KostMate/phase8b/intake`.
Stage the eight unique Phase 8A photos in intake as diagnostic rows. Prepare a
separate capture set for test, have the custodian freeze and record its
digest, build the candidate with that digest, and review reports. Back up
development and locked-test folders separately. Resolve coverage gaps
without changing an already sealed test set. If independent coverage is too
thin, report the shortfall or commission a new independently sealed holdout
before model selection with a new test version and scope.

A local CLI run uses the same checks after the annotated inputs are ready.

```sh
python -m scripts.prepare_v2 lock \
  --root /path/to/intake --manifest /path/to/intake/inputs.csv \
  --rights /path/to/intake/licenses.csv --out /private/test-seal.json

python -m scripts.prepare_v2 build \
  --approved /path/to/approved-v1 --root /path/to/intake --manifest /path/to/intake/inputs.csv \
  --rights /path/to/intake/licenses.csv --v1-review /path/to/intake/v1_review.csv \
  --lock /private/test-seal.json --test-sha256 "$recorded_test_digest" --out /private/v2-candidate

python -m scripts.prepare_v2 verify /private/v2-candidate --test-sha256 "$recorded_test_digest"
```

## Controlled experiments after dataset approval

Experiment A fine-tunes the verified V1 `best.pt`. Experiment B starts
YOLO26s from official pretrained weights on the same V2 development
candidate. Keep the class order, training budget, augmentation protocol,
seed and validation procedure fixed. If memory requires a smaller batch,
apply the same batch and effective schedule in both runs and record the
choice. Differences between A and B include initialization as well as
capacity. A later ablation can compare capacity with matched initialization
protocols.

Report standard precision, recall, F1, mAP@50, mAP@50–95 and per-class AP.
Report performance on independent real-world images, separate single and
mixed scenes, class confusions, per-image counting error, and negative
false positives. Export identical FP32 settings for browser comparisons.
Measure ONNX size and p50/p95 cold and warm inference on the same browsers
and devices. Choose using validation, real-world outcomes and deployment
constraints, then report the frozen holdout evaluation. These experiment
configurations are design only.
