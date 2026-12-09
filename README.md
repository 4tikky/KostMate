# KostMate

**YOLO-Based Personal Inventory Management for Student Living**

*Scan it. Track it. Never forget it.*

Phase 1 covers public dataset acquisition, structural and manual annotation auditing,
duplicate detection and feasibility analysis. See the [current audit](reports/dataset_audit.md)
and [feasibility recommendation](reports/feasibility_recommendation.md).

## Local reproduction

Use Python 3.11 or newer. From the project root:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

1. If using the API, supply `ROBOFLOW_API_KEY` via your secret manager or a silent shell
   prompt such as Bash's `read -rs -p 'Roboflow API key: ' ROBOFLOW_API_KEY; export ROBOFLOW_API_KEY`.
   `.env.example` documents the name. Scripts read the process environment.
2. Run `.venv/bin/python -m scripts.download_datasets --metadata-only` to verify
   API access and list numeric version IDs. Follow the five Universe URLs in
   `configs/dataset_sources.yaml` to check dataset type, rights, class information,
   provenance and per-version augmentation. Record the reviewed `version`,
   `license`, `attribution`, `version_evidence` and `license_evidence` per source.
   Add original and augmented counts only when defined and published.
3. Run `.venv/bin/python -m scripts.download_datasets`. It requests the official
   `yolov8` bounding-box export format and preserves the export layout as-is.
   It continues across sources and returns nonzero if any source fails.
4. Run `.venv/bin/python -m scripts.audit_datasets`, even if only some exports are
   available. For a clean output location, add `--reports /path/to/new/report-directory`.
   Default paths are derived from the checkout. Reports include structural issues,
   class/image/instance counts, duplicate groups, geometric distributions and
   stratified contact sheets when data is available. Use a fresh report folder when
   comparing exports so plots from past runs cannot be confused with new results.
5. Follow the [manual review protocol](docs/manual_review.md), record reviewed class
   mappings in the YAML and rerun. Candidate comparisons require approved mappings.
   Refresh the feasibility recommendation after manual review.

### Manual export and Colab

If the API is blocked, use Universe's dataset versions page on an authorized network.
Review rights and attribution first. Select the version and YOLOv8 bounding-box ZIP.
Extract it into `datasets/raw/<id>/`, where `<id>` is one of the five source IDs
in the YAML. Retain the original `data.yaml`, READMEs and train/valid/test
`images/` and `labels/` folders. One nested export root is supported. To audit
an existing directory tree elsewhere, use `--raw /path/to/raw` with one directory
per source. No API key is required for the audit itself.

Open [the audit notebook](notebooks/01_dataset_audit.ipynb) in Colab and follow its
project and data upload instructions. The notebook runs the same commands as the CLI.

Run the isolated, temporary-fixture checks with
`.venv/bin/python -m unittest discover -s tests -v`. Keep raw files and derived
previews private unless their licenses permit distribution.

## Phase 2A annotation cleaning

Run [the Colab notebook](notebooks/02_annotation_cleaning.ipynb) from a checkout
containing the Phase 2A scripts. It uses a complete existing raw tree first.
Otherwise it mounts Google Drive and validates `MyDrive/KostMate/datasets_raw.zip`
before extracting a separate local copy. The checksum option accepts a trusted
SHA-256 if one was recorded. Archive CRC checks detect accidental corruption.
Set `KOSTMATE_RAW_DIR` for a custom local dataset root.

For a local backup, resolve the raw root and pass it to the cleaner:

```sh
raw=$(.venv/bin/python -m scripts.restore_datasets --archive /path/to/datasets_raw.zip) &&
  .venv/bin/python -m scripts.clean_annotations --raw "$raw"
```

The backup argument can be omitted if all sources already exist under
`datasets/raw` or `datasets/restored`. The cleaner writes per-source YOLO exports,
`summary.csv`, and `issues.csv` under a new output directory in
`datasets/processed`. For reruns, pass a new `--output` path.
It preserves valid boxes and converts simple normalized YOLO polygons to tight
bounding boxes. It removes repeated identical valid annotations. Missing, empty
or invalid labels, unreadable images, shared label stems, distinct annotations
that produce the same box, and high-IoU boxes of different classes require review.
Those images remain in the raw export and are omitted from the derived copy.
`issues.csv` identifies the files and row numbers for review. Class IDs and
source split membership are preserved.

`summary.csv` counts valid original boxes, polygon-shaped rows, validated
conversions, recovered images and remaining invalid rows. `class_distribution.csv`
compares original and emitted class counts. The pipeline checks the derived
labels again with the strict bounding-box validator and records the result in
`structural_audit.csv`. Review the side-by-side previews and use the final Colab
cell to package the reports and previews into a ZIP.

## Phase 2B dataset preparation

Open [the Phase 2B notebook](notebooks/03_dataset_preparation.ipynb) in Colab from
this revision. It reuses local Phase 2A exports or validates and restores
`MyDrive/KostMate/phase2a/datasets_cleaned.zip`. Set
`KOSTMATE_PHASE1_DUPLICATES` if the original duplicate CSV is outside the default
report locations.

1. **A–D — Inspect.** Restore the exports, then generate
   `proposed_mappings.yaml`, the editable mapping CSV, source/class and duplicate
   contact sheets, and provisional full, moderate, and MVP statistics. The
   [proposal policy](configs/phase2b_proposals.yaml) supplies aliases and shortlist
   limits. Source manifests supply the actual class spellings. Provisional output
   contains statistics only.
2. **E — Record review.** Use the Stage B mapping CSV for semantic decisions
   and the image-by-image completeness browser below. Keep the five prior
   skincare exceptions in the Phase 2A review set.
3. **F–G — Build and export.** After reviewing grouping, enable the reviewed
   build. It reuses cached hashes and groups within the current runtime when
   the input files and grouping settings still match. Rerun C and D after
   changing filename rules. Compare actual split coverage, class imbalance,
   candidate previews and reports, then export the report ZIP.
4. **H — Approve.** Select a reviewed candidate and paste its exact SHA-256 after
   checking splits and minority evaluation coverage. Approved statistics come
   from the verified manifest, and an optional Drive backup is available. Keep
   the separate boarding-house evaluation set out of these splits.

Proposals do not change the reviewed [Phase 2B configuration](configs/phase2b.yaml).
For CLI usage, run `.venv/bin/python -m scripts.prepare_dataset --help`.

### Visual completeness review for the custom 12-class MVP

- In Colab, run through C and open E. Use the source and class selectors and
  inspect each annotated image before choosing **Approve**, **Exclude**, or
  **Defer**. Each click saves to `KostMate/phase2b/custom_mvp_completeness.csv` in
  Google Drive. Reopen E to resume. Use one runtime per review CSV.
- Reuse the Stage B mapping CSV or load your existing mapping decisions.
  Approve a scene only after checking all 12 classes are labeled or absent.
  Ambiguous cosmetic-source serum mappings stay deferred. This leaves
  separately verified skincare serum available for review.
- E2 shows observed independent group counts and exports the skincare video
  template. Set `source_video` for frames you can trace to the same video,
  place the edited file at `KostMate/configs/skincare_video_review.csv` on
  Drive, then rerun E2 and C to confirm the grouping.
- F rereads the saved image decisions and builds the reviewed MVP. Check
  `mvp_coverage.csv` for classes with too few validation or test groups.
  The default threshold is three groups per split. Stage H requires all
  twelve requested classes and the existing verified SHA-256 approval.
