# Phase 8B.3 · Custom photographs and annotation

## Collection checklist

For downloaded photographs, use the verified external selection workflow and
its separate provenance export. [Phase 8B.3.1 acquisition guide](external_acquisition.md)

- Start with about 36 training photos, 24 validation photos, and 60 independent test photos. The training count supplements V1 and the admitted public images. The coverage report compares groups per class with the existing goals of 12 for training, two for validation, and three for test. Review any gaps, especially when several photos come from one capture session. The independent test target remains 60 photos.
- Assign a role before shooting. Keep sessions, locations, repeated inventory, and physical product instances out of other roles. Use distinct products, brands, packaging, and settings for validation and test. Record actual shared lineage even if it reveals a conflict.
- Photograph clear apples and eggs individually and in groups. Include milk near visually similar sunscreen packaging, shampoo near cosmetics, and different toothbrush, lipstick, and serum packages in development. Use plain and cluttered backgrounds, several distances, and both single- and multi-category scenes. Include intentionally reviewed empty scenes and lookalikes.
- Confirm the photographer's consent and permission to photograph the space. Keep names, location data and permission records private. Frame out identifying details during capture. The tool preserves original bytes, including EXIF metadata. Put only a private consent reference in the review fields.
- Keep a separate independent test project and have the custodian annotate it without model suggestions. Reserve the eight previously inspected Phase 8A photos for leakage checks. Keep all photos and labels out of Git.

[Annotation rules and frozen 12-class order](collection_and_annotations.md#frozen-annotation-vocabulary)

## Start on Windows

Use PowerShell with Git and Python 3.11 or 3.12 from python.org with Tcl/Tk enabled. In an existing checkout, update `main` and start at the environment step.

```powershell
git clone https://github.com/4tikky/KostMate.git
cd KostMate
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.annotate_custom --role train --project "$env:USERPROFILE\KostMate-private\train"
```

Run the same command with `--role val --project "$env:USERPROFILE\KostMate-private\val"` for validation. The test custodian uses `--role test` and a separate private path. Reopen with the same role and path to resume. On macOS or Linux, use the same module command with your environment's Python and a local private project folder. If Tk fails to import, use a Python installation with Tk support.

For optional V1 suggestions in train or validation, install the CPU inference dependencies in the same environment. The tool checks the shipped ONNX SHA-256 and class order. It runs inference locally without training or uploading photos.

```powershell
.\.venv\Scripts\python.exe -m pip install onnxruntime opencv-python-headless
```

## Annotate, review, and export

1. Click **Import photos** and select a batch. The tool copies original bytes into the local project and skips exact copies already imported there.
2. Choose a class and drag in **Add** mode. In **Edit**, select a box and drag its center to move it or drag a corner to resize it. Use the class dropdown to relabel the selected box and **Delete selected box** to remove it. Add every object the model missed. **Suggest boxes with V1** is optional for an unreviewed train or validation photo with no boxes. The review receipt records V1 assistance when used.
3. Fill in the capture session, original image ID, product group IDs, and consent reference for each photo. Reuse the same globally unique session ID for a capture block, and reuse the same product group ID for the same physical unit or repeated inventory. Separate multiple product IDs with `;`. Keep the generated original ID unless you have a known source ID you need to link across files. Leave product groups blank only when there is no known shared product group.
4. Enter your reviewer name or ID. Click **Mark this photo reviewed** only after checking all 12 classes, verifying each visible object's box, confirming the photo is an original, and recording permission. A reviewed empty photo has an empty YOLO file. Use notes for a second review or evidence about difficult items. Leave ambiguous shots pending until resolved. Box and metadata edits reopen an existing review. Previous and Next move between photos. Progress is saved in `project.json` and the local project `images/` directory.
5. Choose **Export reviewed YOLO** and a fresh private parent directory. Every photo in the project needs a review before it can be exported. The tool writes `custom_train`, `custom_val`, or `custom_test` with byte-identical `images/`, normalized `labels/`, per-photo hash-bound `reviews/`, and an `intake.csv`. Upload the entire role folder. Keep the local project so you can correct and re-export before admission. A conflicting export cannot replace an already admitted row, and a sealed test must follow the existing versioned holdout process if it needs revision.

## Google Drive and Colab

Keep full intake private. The independent test custodian should control access to `custom_test/`, reports and receipts that reference the test cohort, and the `holdout/` folder. Share only development exports with annotators who work on training or validation.

```text
MyDrive/KostMate/phase8b/
├── intake/
│   ├── inputs.csv                          existing intake ledger
│   ├── licenses.csv                        existing rights register, plus custom rights
│   ├── public_review/                      existing public admission receipts
│   ├── public_training_exclusions.csv       existing milk exclusion
│   ├── phase8a_diagnostic/images/           eight staged originals
│   ├── custom_train/                       images/, labels/, reviews/, intake.csv
│   ├── custom_val/                         images/, labels/, reviews/, intake.csv
│   ├── custom_test/                        same export layout, custodian access
│   └── custom_staging_*.json                coverage and overlap reports
└── holdout/                                restricted test seal and evaluation backups
```

1. Open [the Phase 8B notebook](../../notebooks/06_dataset_improvement_v2.ipynb) and run A. Reuse the saved public intake, exclusion register, diagnostics, and V1 rights. B1–B5 need no rerun for this custom submission.
2. In B6, register the `custom` source once using actual permission evidence. Supply `owner`, `version`, `license`, `license_url`, `attribution`, `scope`, `reviewed_by`, `reviewed_on` in `YYYY-MM-DD`, and `evidence`. Use `private_training` and an `internal:` evidence URL if that is the actual agreed scope and the permission record is private. Keep the per-photo consent references in the exported intake rows.
3. In B6 set `custom_roles = ["train", "val"]` and leave `admit_custom = False`. Inspect the report for exact duplicates, cross-role groups, class box totals and independent group gaps. Resolve collisions by correcting any erroneous metadata or deciding which role should keep the photo or group. Never rename metadata to hide a genuine overlap. Set `admit_custom = True` and rerun to append the checked rows. The custodian follows the same preflight and admission with `custom_roles = ["test"]` in the private session with access to the full intake.
4. Run C to restore the approved V1, then D to seal the admitted independent test and save its SHA-256 separately. E checks the full dataset against V1, diagnostics, custom and public intake, the exclusion register, and the test seal. F backs up the development candidate and locked evaluation separately. Review E's final group coverage before planning an experiment.
