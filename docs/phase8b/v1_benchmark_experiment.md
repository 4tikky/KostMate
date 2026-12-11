# KostMate V2 · Reuse the audited V1 benchmark

Use [notebook 07](../../notebooks/07_v2_benchmark_experiment.ipynb) to compare
V1 and V2 on the same eligible subset of the historical V1 benchmark. The
reported Colab preflight found **4,204 eligible training images in 1,597 groups**,
all 12 classes at or above 12 train groups each, zero V2 validation images, zero
independent V2 test images, and 27 quarantined Pinterest photos. Those numbers
precede the benchmark audit. The original V1 receipt listed 887 validation and
818 test images. Retained split counts, class coverage and leakage exclusions
must come from the new audit of the private assets.

| Result | Meaning |
| --- | --- |
| Historical V1 result | The original Phase 3 evaluation on the original V1 split. Retain it as a historical report. |
| V1 benchmark comparison | Rerun the frozen V1 `best.pt` on the exact audited V1 subset used for V2. |
| V2 benchmark comparison | Fine-tuned YOLO26n and pretrained-initialized YOLO26s evaluated on that same subset, after selecting a V2 checkpoint on validation. |
| Future independent external generalization | Keep notebook 06, its independent test seal, and its reporting separate. The historical benchmark has already been used by the project and cannot measure performance on a new external distribution. |

## Audit rules

- Verify the approved V1 manifest and dataset receipt, image and label SHA-256,
  ordered classes, original split and group, declared source lineage, and the
  source-level or per-image usage policy. When a V1 source requires per-image
  rights and the approved manifest has only source-level evidence, its images
  are excluded. Known augmentations, review exclusions and conflicting exact
  labels are excluded with named reasons.
- The strict audit excludes unknown evaluation lineage. For a historical
  comparison, an explicit opt-in may retain original V1 split rows with
  **recorded unverified lineage** after their bytes, rights and grouping pass.
  Each retained row with uncertain lineage is marked in the audit. That choice
  preserves the historical benchmark's limitations. It has no effect on
  notebook 06's independent test rules.
- Group V1, admitted public training rows and diagnostic images together by
  exact bytes, mirrored perceptual hashes, declared session and product keys,
  source filename lineage, and original V1 groups. Every original V1 validation
  and test group is protected, including groups whose benchmark rows are
  withheld. Training images linked to them are excluded. Groups spanning both
  evaluation splits or linked to a reserved diagnostic are withheld instead of
  reassigned. Undocumented provenance and visual matches missed by perceptual
  hashing remain possible.
- The old admission receipts, milk exclusion and all 27 Pinterest hashes are
  required from the existing intake. Pinterest stays quarantined. The source
  V1 tree, public intake and protected external test data are preserved.

## Colab run order

1. Run **A** to mount Drive and restore the approved V1 backup. Reuse the
   existing `phase8b/intake`. Complete the C1b Pinterest registration in notebook
   06 first if the private quarantine ledger is missing. No acquisition cells
   are needed for this benchmark.
2. Enable **B** to build a fresh strict audit under
   `MyDrive/KostMate/phase8b/benchmark_experiments/<benchmark_run>/bundle`.
   Review `reports/summary.json` for exact retained split counts and gaps,
   `class_coverage.csv` for per-class image, box and independent group counts,
   `v1_benchmark_audit.csv` for every V1 validation and test row, and
   `exclusions.csv` for excluded inputs. If cryptographic, rights or group
   checks block a row, resolve the evidence or keep it withheld. If you decide
   to retain historical rows with unverified lineage, use a new `benchmark_run`
   and explicitly enable `retain_historical_unverified_lineage`. Keep both
   audit results. Record the chosen benchmark SHA-256 separately. The benchmark
   uses the existing numerical coverage checks of one train group, two val
   groups and three test groups per class, plus 60 benchmark test images. It
   also reports the 12-train-group collection goal separately.
3. If coverage passes, select a GPU and enable **C** with `v2n_finetuned`.
   Its initialization is the private Phase 3 `best.pt`, verified against the
   original Phase 3 model and dataset receipts. Then run **C** with
   `v2s_comparison` using a trusted [official YOLO26s checkpoint](https://docs.ultralytics.com/models/yolo26/)
   and its independently recorded SHA-256. Both use pinned Ultralytics, the
   same seed, resolution, optimizer, schedule, and augmentations. Checkpoints
   and logs are backed up to separate Drive run folders. Keep distinct run
   names for changed conditions. Training uses only the benchmark development
   YAML, with validation for early stopping and checkpoint selection.
4. Enable **D** to score all three `best.pt` files on the eligible validation
   subset and freeze the V2 choice by validation mAP@50–95. A tie keeps YOLO26n.
   Keep the selection receipt SHA-256 separately. Validation evidence and
   checkpoint hashes are bound to the benchmark SHA-256.
5. Only after D, enable **E** to report all three frozen checkpoints on the
   eligible benchmark test. Supply the separately recorded selection hash.
   The cell checks that all three checkpoints are unchanged before exposing
   benchmark test data. Do not change the winner or tune from these results.
   Compare with the new V1 result on the same subset, even when the historical
   full-split V1 metric is already available.

All notebook execution switches default to off. No training was performed
while implementing the notebook, and no production checkpoint is replaced.
