# Phase 8B.3.1 · Acquire external photographs and annotate them manually

Use the [Phase 8B notebook](../../notebooks/06_dataset_improvement_v2.ipynb) to
replace the planned self-captured collection with individually reviewed external
photographs. The existing public training intake, V1 rights, eight diagnostic
photos and milk watermark exclusion stay in Drive.

## Collection and source checks

- Aim for **36 train, 24 validation and 60 independent test** images. The search covers apple, banana, bread, egg, lipstick, milk, moisturizer, rice, serum, shampoo, sunscreen and toothbrush. Include recognizable packaging, varied backgrounds, multiple objects, mixed pantry and toiletry categories, and hard negatives such as conditioner or juice packaging. Query hits are leads. Labels and per-class group coverage come from individual annotation.
- Use the full photograph original from a supported publisher. Commons supplies original download URLs, creator credits, current license evidence and a file checksum. Openverse supplies search hits that KostMate resolves to Commons or to Flickr with the optional Flickr API key. The Flickr verifier looks up the published creator, current license and original size. Unsupported or unverifiable hits appear in the screening report.
- Eligible licenses are CC0, Public Domain Mark, and unported CC BY. Review the original publisher page against `candidates.csv` before selection. Check creator credit, the license for that specific photograph, the relevance and authenticity of the photo, and any other restrictions. Skip watermarked, uncertain, edited, promotional or duplicate photos. Keep attribution together with the data. A license does not substantiate product identity or cover every privacy or third-party-rights concern.
- Reserve test discovery, selection and annotation for the custodian. Use a separate private acquisition run and project. Keep source series, author groups, capture sessions and physical products disjoint. Reuse the same group IDs when shots belong together. Ask the custodian to review potential overlaps before sharing development exports. Hashing detects exact copies and candidate visual matches. Re-encoding, cropping and creator aliases can still require visual review.

## Google Colab run order

1. Run **A** to mount Drive and **C** to restore the approved V1. Reuse the existing private intake. Stages B1–B5 do not need to run again when the public intake, diagnostic roles and exclusion register are already saved.
2. In **C1** choose `external_run_name` and set `run_external_acquisition = True`. The default searches all classes and additional scene prompts. Use `per_query` up to 20 or `optional_query_override` with refined searches if coverage is thin. Colab Secrets optionally accepts `OPENVERSE_ACCESS_TOKEN` for a bearer token and `FLICKR_API_KEY` to verify Openverse Flickr hits. Without them, the notebook can query anonymous Openverse and verify Commons hits. Keep secrets out of the notebook and Git. Rerunning a batch reuses verified cached bytes when the publisher record matches.
3. Inspect the contact sheets and `candidates.csv`. `overlaps.csv` links detected exact or near duplicates to available V1, public, diagnostic and other intake rows. Matching candidates are withheld. `screening_issues.csv` records catalog and file failures. Compare `summary.json` query hits with the collection targets. Search is opportunistic, so rerun with more specific prompts if the available photos lack diversity. Contact sheets use resized evaluation copies. The original downloads remain intact.
4. In **C2** put only reviewed IDs in `selected_source_ids`, grouped by `train`, `val` or `test`. For example, use a source ID from `candidates.csv` in `selected_source_ids["train"]`. Enter the person and date of the individual visual and rights review. `external_groups` can supply `capture_session`, `product_groups` (semicolon-delimited) and `source_series` by source ID. Default capture grouping conservatively uses the creator. The publisher asset and normalized creator stay in leakage grouping even if you record more precise capture metadata. Selection rejects duplicate and lineage groups that cross roles. Download the role ZIP from Drive and extract it as a folder.
5. Annotate the selected photos locally using the commands below. Upload each resulting `custom_train`, `custom_val` or `custom_test` directory under `phase8b/intake`. Keep test photos and receipts custodian-only.
6. In **B6**, register the external per-image rights policy once using `external_policy_reviewer` and `external_policy_reviewed_on`. Use `custom_roles = ["train", "val"]` for development or `["test"]` for the custodian. Leave `admit_custom = False` for the first run. Inspect the group coverage and leakage report before enabling admission. The preflight checks approved V1, existing intake and the external exports, including conflicts with fixed roles, declared groups and the protected visual reference sets. A separately packaged test run is checked against the now-admitted development data. Conflicts stop admission without replacing existing rows.
7. The custodian runs **D** to seal the reviewed test and retains its SHA-256 separately. **E** requires that same digest and rechecks leakage before building, and **F** backs up development and locked evaluation separately. Keep the existing 60-image independent test target and the per-class group checks. Keep an existing seal on disk and follow the versioned holdout process if a new test version is needed.

## Local editor on Windows

Follow the [Windows setup](custom_annotation.md#start-on-windows) once. Use the
role's `selection.json` so source IDs, original URLs, licenses, creators, hashes
and rights decisions travel with each photo.

```powershell
.\.venv\Scripts\python.exe -m scripts.annotate_custom --role train `
  --project "$env:USERPROFILE\KostMate-private\external-train" `
  --external-selection "$env:USERPROFILE\Downloads\external_train\selection.json"
```

Use `val` and the separate validation ZIP and project path for validation. Only
the custodian opens a `test` project with its test ZIP. Test has manual boxes
only. The same `--project` and `--role` resume an imported session. Draw or
correct all visible target boxes, confirm each photo's review, and use
**Export reviewed YOLO**. External exports use `source=external_photos` and
`lineage=external_original`. Each annotation receipt contains the per-image
rights record and the original SHA-256. Export preserves the downloaded image
bytes, including any metadata present in the origin file.

## Drive layout

```text
MyDrive/KostMate/phase8b/
├── external_acquisition/<run>/
│   ├── images/                 unchanged downloaded originals
│   ├── catalog.json            publisher evidence and byte hashes
│   ├── candidates.csv          source links and review status
│   ├── overlaps.csv            exact/near match audit
│   ├── screening_issues.csv    metadata and acquisition failures
│   └── contact_sheets/         review previews
├── external_selections/<run>/  ZIPs and selection.json by role
├── intake/                     existing intake plus reviewed custom_<role> exports
└── holdout/                    custodian-only seal and evaluation backup
```

Live catalog searches were blocked by the Cloud network proxy during
implementation. The Colab cells perform acquisition where the catalogs and
publisher media hosts are reachable. Automated tests use synthetic images and
catalog responses. Their counts do not measure real class coverage.
