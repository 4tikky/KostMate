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
