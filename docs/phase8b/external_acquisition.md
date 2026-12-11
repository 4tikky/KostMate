# Phase 8B.3.2 · Find relevant external photographs and annotate them manually

Use the [Phase 8B notebook](../../notebooks/06_dataset_improvement_v2.ipynb) to
replace the planned self-captured collection with individually reviewed external
photographs. The existing public training intake, V1 rights, eight diagnostic
photos and milk watermark exclusion stay in Drive.

## Why acquisition changed

The reported Phase 8B.3.1 Colab run checked 5,925 reference photos and downloaded
31 Commons images. Thirty passed the automatic checks and one overlapped a
reference. Review found poor subject relevance, including room interiors,
flasks, sanitation workers and empty dropper bottles. Openverse Flickr results
required an API key for publisher verification. These are observations from the
old run. Revised acquisition counts and class coverage need a new Colab run.

## Collection and source checks

- For development selection, aim for **at least 15 potentially relevant candidates per class** where sources support it. Final targets remain **36 train, 24 validation and 60 independent test** images. The search covers apple, banana, bread, egg, lipstick, milk, moisturizer, rice, serum, shampoo, sunscreen and toothbrush. Include recognizable packaging, varied backgrounds, multiple objects, mixed pantry and toiletry categories, and hard negatives such as conditioner or juice packaging. Query hits are leads. Labels and per-class group coverage come from individual annotation.
- Use the full photograph original from a supported publisher. Commons supplies original download URLs, creator credits, current license evidence and a file checksum. Openverse supplies search hits that KostMate resolves to Commons or Flickr. With the optional Flickr API key, C1 also searches Flickr directly. The Flickr verifier looks up the published creator, current license and original size. Unsupported or unverifiable hits appear in the screening report.
- Eligible licenses are CC0, Public Domain Mark, and unported CC BY. Review the original publisher page against `candidates.csv` before selection. Check creator credit, the license for that specific photograph, the relevance and authenticity of the photo, and any other restrictions. Skip watermarked, uncertain, edited, promotional or duplicate photos. Keep attribution together with the data. A license does not substantiate product identity or cover every privacy or third-party-rights concern.
- Reserve test discovery, selection and annotation for the custodian. Use a separate private acquisition run and project. Keep source series, author groups, capture sessions and physical products disjoint. Reuse the same group IDs when shots belong together. Ask the custodian to review potential overlaps before sharing development exports. Hashing detects exact copies and candidate visual matches. Re-encoding, cropping and creator aliases can still require visual review.

## Google Colab run order

1. Run **A** to mount Drive and **C** to restore the approved V1. Reuse the existing private intake. Stages B1–B5 do not need to run again when the public intake, diagnostic roles and exclusion register are already saved.
2. In **C1**, set `external_pool = "development"` and `run_external_acquisition = True`. Reuse the existing development run name to rescreen its cached originals with the tightened metadata checks. The defaults use several object-specific queries and Commons file categories per class. Set `page_size` to 1–20, `max_pages_per_search` to 1–10, and `candidate_budget` to an integer or a dictionary such as `{"serum": 35, "lipstick": 30}`. The budget limits automatic acquisition for each class or scene group before duplicate and visual review, so the final count may be lower. `optional_query_override` can narrow a follow-up run to selected classes and phrases. Colab Secrets optionally accepts `OPENVERSE_ACCESS_TOKEN` for authenticated Openverse and `FLICKR_API_KEY` for direct search and publisher verification. Keep secrets out of the notebook and Git.
3. To import a Google Images result, use **Visit** and copy the exact Wikimedia Commons file page or Flickr photo page. Paste it under the relevant class in `manual_publisher_urls`, such as `{"serum": ["https://commons.wikimedia.org/wiki/File:..."]}`. Google redirect links work when they identify a supported publisher page. Image cache URLs, generic shop pages and sites without a supported verifier are rejected. Set `search_catalogs = False` if you only want to import those links or rerank the existing cached candidates. The software uses the original publisher API to check the specific photo, original file, creator, attribution and license. Manually supplied photos still go through duplicate, rights and individual review checks.
4. Optionally set `use_clip = True` in a development run. C1 loads pretrained CLIP locally in Colab for inference only. It ranks the photograph as a whole, comparing each target phrase to alternatives such as irrelevant scenes, empty containers, illustrations and inappropriate content. The scores are relative to that prompt set. Use class-specific contact sheets to compare proposals, and examine the full original when necessary before judging object presence. Potentially inappropriate previews are hidden in model-ranked sheets. Treat flags as review cues and check the records regardless of score. The independent test custodian uses a **new private run** with `external_pool = "test"` and `use_clip = False`. A development pool cannot package test images.
5. Inspect the per-class sheets and reports listed below. In **C2** record rejected IDs and reasons in `rejected_source_ids`, then put only individually reviewed IDs in `selected_source_ids`. Enter the person and date of the visual and rights review. C1 reuses verified originals and remembers reviewer rejections and invalid originals within the same pool. C2 carries known `capture_session`, `product_groups` and `source_series` from `external_groups`. The publisher asset and normalized creator stay in leakage grouping even if you record more precise capture metadata. Selection rejects duplicate and lineage groups that cross roles. Download the role ZIP from Drive and extract it as a folder.
6. Annotate the selected photos locally using the commands below. Upload each resulting `custom_train`, `custom_val` or `custom_test` directory under `phase8b/intake`. Keep test photos and receipts custodian-only.
7. In **B6**, register the external per-image rights policy once using `external_policy_reviewer` and `external_policy_reviewed_on`. Use `custom_roles = ["train", "val"]` for development or `["test"]` for the custodian. Leave `admit_custom = False` for the first run. Inspect the group coverage and leakage report before enabling admission. The preflight checks approved V1, existing intake and the external exports, including conflicts with fixed roles, declared groups and the protected visual reference sets. A separately packaged test run is checked against the now-admitted development data. Conflicts stop admission without replacing existing rows.
8. The custodian runs **D** to seal the reviewed test and retains its SHA-256 separately. **E** requires that same digest and rechecks leakage before building, and **F** backs up development and locked evaluation separately. Keep the existing 60-image independent test target and the per-class group checks. Keep an existing seal on disk and follow the versioned holdout process if a new test version is needed.

## Finalize the existing development intake

The latest Colab run reported 29 files scanned, 27 imported, and no duplicate
exclusions. `susu (1).jpg` and `telur (3).jpg` failed image validation. The 27
imported photos were found on Pinterest and their usage rights are unverified.
The previous shortlist reported 32 train and five validation picks from verified
sources. The 27 Pinterest copies are outside that eligible shortlist.

1. Run **A** and **C**. In **C1b**, use the existing development run name and enable `register_pinterest_quarantine`. The cell reads the existing `drive_imports/imported.json`, verifies the stored SHA-256 values, and registers Pinterest as the discovery platform. The ledger retains `unverified` rights and leaves publisher, creator and license unknown. C1b preserves the existing copies, original Drive files, selections, and receipts. Skip C1 and the earlier acquisition cells.
2. In **C2**, point `saved_development_selection` to the existing `phase8b/external_selections/<run>` folder. Reuse the role ZIPs and their existing evidence after C2 validates their photos against the eligible catalog. If the picks were never packaged, paste the existing verified `commons:…` or `flickr:…` IDs under train and val and record the rights reviewer and date. C2 can validate the saved selection as a whole, including session, product and source groups. If annotation work already exists, resume those same projects. Use **B6** to preflight and admit reviewed exports if they are still pending.
3. Run **Coverage preflight** to compare V1 plus admitted public batches with all current eligible intake after exclusions and duplicate grouping. The 12 groups per class for training are a collection goal. The report separately shows the build review minima of one train group, two validation groups and three independent test groups per class, plus the 60-image independent test goal. Saved shortlist counts are image counts and need box annotations and group checks before they establish coverage.
4. Use **D** with the existing eligible, separately annotated independent test set and retain its seal SHA-256. If a seal already exists, reuse it. Run **E** with that digest and inspect the final coverage before training. V1 plus admitted public expansion can supply training, since the public batch receipts are train-only and the V1 validation and test sets remain reserved. They supply zero V2 validation and independent test images on their own. If no suitable eligible holdout already exists, the full V2 workflow is blocked at independent evaluation. A sealed test is still required after the coverage preflight.

The actual per-class group counts must come from the private approved V1 and
Drive intake. The 380 reported public intake rows are a raw intake count before
applying the milk exclusion, duplicate grouping and other eligibility rules.

### Optional private experimental annotation

Download `phase8b/experimental/pinterest_annotation.zip` from Drive and extract
it outside the repository and approved intake. To open it from PowerShell after
[local setup](custom_annotation.md#start-on-windows), run the following.

```powershell
.\.venv\Scripts\python.exe -m scripts.annotate_custom --role experimental `
  --project "$env:USERPROFILE\KostMate-private\pinterest-experimental" `
  --experimental-manifest "$env:USERPROFILE\Downloads\pinterest_annotation\experimental.json"
```

Save visual reviews and boxes in the experimental editor and resume by reopening
the same project. This mode has no training, validation, test or YOLO export.
Its reviews record visual checks only. Keep both the archive and local project
private. The quarantine applies by SHA-256 to copies from any source. A valid
usage basis must be documented and the quarantine explicitly reviewed before
any future release into the normal intake workflow.

## Read the C1 reports

| File | What it measures |
| --- | --- |
| `summary.json` | Existing and newly downloaded originals, cache hits, counts by publisher, eligibility, and reference count. |
| `candidates.csv` | Candidate IDs, original publisher metadata, per-image source links and rights verification status. |
| `class_coverage.csv` | Eligible proposals per frozen class and gaps to 15 for development. With CLIP, also shows proposals whose target score won and the gap to 15 such proposals. Class labels are still unknown. |
| `semantic_relevance.csv` | Prompt scores and flags for eligible proposals actually scored by the development model. |
| `overlaps.csv` | Exact and near visual match groups against approved V1, public, diagnostic and other intake, including links between external candidates. |
| `screening_issues.csv` | Separate counts for discovery errors, publisher rights or metadata failures, relevance exclusions, invalid originals and repeat rejections. |
| `contact_sheets/` | One set of sheets per class or scene group, with source IDs, publisher rights status and model scores when enabled. |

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
│   ├── screening_issues.csv    acquisition, rights and metadata failures
│   ├── class_coverage.csv      development proposal counts and gaps
│   ├── semantic_relevance.csv  optional model scores and flags
│   ├── rejected_candidates.json    saved individual reviewer rejections
│   └── contact_sheets/         review previews
├── external_selections/<run>/  ZIPs and selection.json by role
├── intake/                     existing intake plus reviewed custom_<role> exports
└── holdout/                    custodian-only seal and evaluation backup
```

Cloud returned proxy 403 responses for both live catalogs. This revision was
verified with synthetic photos, publisher responses and semantic scores. Run C1
in Colab to measure the new relevance and class coverage on actual photos.
