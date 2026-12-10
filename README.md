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

## Phase 2B trusted public dataset

Open [the Phase 2B notebook](notebooks/03_dataset_preparation.ipynb) in Colab.
Run **A–G** with `review_mode = "trusted_public_dataset"`. The pipeline reuses
your cleaned Phase 2A files or restores the existing ZIP from Google Drive.
It applies the established label aliases to the 12-class MVP, carries forward
recorded exclusions and confirmed annotation errors, and withholds ambiguous
cosmetic serum scenes. An optional `mapping_review.csv` supplies earlier
semantic decisions.

The candidate uses seed 26, moderate image-level balancing and group-aware
70/15/15 target ratios. Check the achieved splits and minority-class coverage in
F. Known augmented derivatives are withheld from evaluation. To prioritize
documented originals, optionally provide
`KostMate/configs/verified_originals.csv` with `dataset,image,sha256,evidence`.
List sources with uncertain augmentation lineage in C to keep their unverified
images in training. Confirmed skincare video groups from earlier reviews are
reused.

G exports reports and shows the YOLO candidate path. In **H**, paste the candidate
SHA-256 after reviewing coverage and limitations, then rerun H to promote and
back up the dataset to Drive. Promotion requires all 12 classes, training samples
for each class and nonempty train, validation and test splits. Keep the independent
boarding-house evaluation dataset separate.

Structural validation checks file pairing, boxes, hashes and split isolation.
The manifest records trusted images as `accepted_public_source_annotations`.
Partial annotations and unidentified augmentation lineage can still affect
evaluation. Source attribution and available license records are included.
Unknown licenses require a check before redistribution.

Set `review_mode = "manual_review"` in B to use the optional advanced
stratified workflow and individual evaluation review. Stop before training.

## Phase 3 YOLO26n training in Colab

Open [the Phase 3 notebook](notebooks/04_model_training.ipynb) and select
**Runtime → Change runtime type → GPU**. Run **A–C** to install the pinned
Ultralytics release and verify the existing approved Phase 2B artifact. The
notebook uses the approved local directory or the previously saved Drive ZIP.
It checks the approval digest, image and label hashes, class IDs, declared
counts and group isolation. A disposable copy keeps Ultralytics caches out of
the approved dataset. No source dataset acquisition is involved.

1. **D–E:** Review the baseline configuration and keep the printed experiment
   ID. Start a new experiment with `experiment_action = "new"`.
2. **F:** Set `run_training = True`. Baseline settings are pretrained YOLO26n,
   100 epochs, 640 px, batch 16, patience 15, seed 26 and AMP. If CUDA runs out
   of memory, try batch 8 or 4 with the same architecture.
3. **G–I:** Evaluate `best.pt` on validation. Set `model_selection_frozen` and
   `run_test` only after the final checkpoint is chosen. Review diagnostic
   images and try independent boarding-house uploads without mixing them into
   the approved splits.
4. **J–K:** Export the FP32 ONNX graph and compare it with CPU PyTorch on the
   same validation inputs. Review the measured tensor interface and parity
   report. Export the report ZIP after running the analyses you need.

For **resume**, rerun A–D, enter the same experiment ID in E, set
`experiment_action = "resume"`, and enable F. The notebook restores
`weights/last.pt` and the previous results from Drive. Keep the same dataset,
architecture and original training settings. You can adjust batch size,
GPU index and workers. An interrupted run must have an optimizer-bearing
checkpoint. Use `experiment_action = "open"` for a completed experiment.

Local output is under `/content/KostMate/reports/phase3/<experiment_id>/`.
The Drive mirror is
`MyDrive/KostMate/phase3/experiments/baseline_yolo26n/<experiment_id>/`.
Each experiment stores weights, logs, the training configuration, predictions,
and a `reports/` directory. Once generated, the ONNX model is in `weights/`,
with `model_metadata.json` at the experiment root. Generated artifacts are
ignored by Git.

The public dataset passed structural validation. Semantic completeness and
some augmentation/session lineage remain unverified. Public split scores do
not establish performance on independently collected boarding-house images.

## Phase 5 frontend

Use Node.js 22 or a newer LTS release. From the repository root:

```sh
cd frontend
npm ci
npm run dev
```

Open the address Vite prints. The public landing page links to the workspace
and the interactive scanner demo. Add personal items directly or load optional
sample inventory from the dashboard or Settings. Personal records and preferences
in guest mode persist in this browser through local storage. Sample records are
labeled and can be reset separately. Configure Supabase for account sync using
the Phase 7 setup below.

The scanner uses the Phase 6 `OnnxDetectionService`. Dates come from entries
you supply. The workspace chooses a local or cloud `InventoryRepository` based on
the current session.

```sh
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

Set `PLAYWRIGHT_CHROMIUM_PATH` to use an existing Chromium executable. The
production build is generated in `frontend/dist/`. When serving it on a static
host, configure a fallback to `index.html` for direct visits to application routes.

## Phase 6 browser inference

Run the frontend and open `/scan`. Choose the kitchen sample or an image file
and press **Detect objects**. The first scan loads the model and WASM; later
scans reuse the session. The confidence threshold starts at 25%. Review boxes,
correct classes or quantities, remove mistakes, and save the items you want.
Add brand and product dates in Inventory. Uploaded image data is processed
locally in a worker. The current gallery contains the Phase 5 mixed kitchen
illustration. Add approved standalone food, skincare, and daily-essentials
photos to `frontend/src/domain/onnx/samples.ts` as they become available.

Use HTTPS or localhost for browser model hash verification. Standard Vite
builds bundle version-matched worker and WASM assets and copy `public/models/`.
Serve `*.wasm` as `application/wasm` and keep static asset routes out of the SPA
fallback. With `VITE_KOSTMATE_WEBGPU=1`, supported browsers can try WebGPU, with
a WASM retry if creation or inference fails. WASM is the default.

The model and matching contract are in `frontend/public/models/`. To verify
the artifact locally with the Phase 3 Python dependencies installed:

```sh
python -m scripts.verify_browser_model frontend/public/models/kostmate-yolo26n.onnx \
  --output /tmp/kostmate-yolo26n.metadata.json
```

Add `--phase3-metadata /path/to/model_metadata.json` to verify a separate
Phase 3 report when available. The browser checks the committed metadata and
artifact SHA-256 before creating its session.

The browser tests distinguish mocked UI flows from actual model inference.
To reproduce the numerical comparisons, set `KOSTMATE_BROWSER_RESULT` and
`KOSTMATE_PARITY_DIR` when running the Chromium suite, then pass the model,
image, and resulting JSON to `python -m scripts.compare_browser_inference`:

```sh
cd frontend
KOSTMATE_BROWSER_RESULT=/tmp/kostmate-browser.json KOSTMATE_PARITY_DIR=/tmp/kostmate-parity npm run test:e2e
cd ..
python -m scripts.compare_browser_inference frontend/public/models/kostmate-yolo26n.onnx \
  frontend/public/images/kitchen.webp /tmp/kostmate-browser.json /tmp/kostmate-comparison.json
```

Browser outputs and timings are documented in
[the Phase 6 verification report](reports/phase6/README.md). Desktop and mobile
runtime performance depend on device and browser. Browser image decoding may
differ from OpenCV for embedded color profiles, orientation metadata, and
transparent or animated images. Images with transparency are composited
against padding color; inference uses one decoded frame.

The model embeds an Ultralytics AGPL-3.0 license. The model notice and applicable
upstream license text are included in `frontend/public/models/`. ONNX Runtime
Web's MIT notice is under `frontend/public/`. Confirm public distribution terms
for the model, application, and dataset sources before hosting the build.

## Phase 7 Supabase accounts and persistence

The guest workspace and interactive scanner run with the Supabase variables
unset. With a project configured, users can register, verify email, sign in,
reset their password, and sync inventory, shopping, preferences, and recent
activity. The scanner runs on the device in either mode.

### Supabase Dashboard checklist

1. Create a Supabase project and keep its database password private. In **SQL
   Editor**, run the contents of the [Phase 7 migration](supabase/migrations/20261210000000_phase7_workspace.sql)
   once in the new project. Use the same versioned file if you manage the
   project with the Supabase CLI.
2. In **Authentication → Providers → Email**, enable the email provider, new
   user signups, and **Confirm email**. Keep the confirmation and password
   recovery templates' `{{ .ConfirmationURL }}` links. If you need to send test
   mail outside the project's allowed recipients, configure custom SMTP in
   **Authentication → Email**.
3. In **Authentication → URL Configuration**, set **Site URL** to
   `http://localhost:5173` for local testing. Add
   `http://localhost:5173/auth/callback` and
   `http://localhost:5173/reset-password` to **Redirect URLs**. If you open Vite
   through `127.0.0.1` or a different port, add the exact corresponding URLs
   for that origin too.
4. Copy the **Project URL** from the project's **Connect** dialog and the
   **Publishable key** from **Settings → API Keys**. Copy
   [frontend/.env.example](frontend/.env.example) to `frontend/.env.local` and
   set `VITE_SUPABASE_URL` and `VITE_SUPABASE_PUBLISHABLE_KEY`. For an older
   project, set `VITE_SUPABASE_ANON_KEY` instead of the publishable key. The
   browser bundle exposes all Vite variables used by the app. Keep secret keys,
   service-role keys, and database credentials out of these variables.
5. From `frontend/`, run `npm ci` and `npm run dev -- --port 5173 --strictPort`.
   Register at `/register`, open the email link, and create an inventory item.
   Sign in from a second browser context to confirm it syncs. Sign out and check
   the separate guest inventory, then use `/forgot-password` to verify delivery
   and password reset. For an isolation smoke test, sign in as a second test
   account and confirm its workspace starts empty.
6. When you deploy later, set the Vercel build root to `frontend`, add the same
   two public environment variables, and configure the SPA rewrite so direct
   visits to `/auth/callback` and `/reset-password` reach the application. Set
   Supabase **Site URL** to the production HTTPS origin and allowlist its two
   exact redirect URLs. Add exact preview URLs only for specific previews
   where you intend to test authentication.

### Schema and access control

```mermaid
erDiagram
  AUTH_USER ||--o| PROFILE : owns
  AUTH_USER ||--o{ INVENTORY_ITEM : owns
  AUTH_USER ||--o{ SHOPPING_ITEM : owns
  AUTH_USER ||--o{ INVENTORY_ACTIVITY : owns
  AUTH_USER ||--o{ GUEST_INVENTORY_IMPORT : owns
  AUTH_USER {
    uuid id PK
  }
  PROFILE {
    uuid user_id PK, FK
    text display_name
    int warning_days
    text inventory_view
    bigint revision
  }
  INVENTORY_ITEM {
    uuid user_id PK, FK
    text id PK
    text detection_origin
    date purchased_on
    date expires_on
    date opened_on
    int pao_months
    text image_ref
    timestamptz created_at
    timestamptz updated_at
  }
  SHOPPING_ITEM {
    uuid user_id PK, FK
    text id PK
    text source_item_id
    bool checked
    bool purchased
  }
  INVENTORY_ACTIVITY {
    uuid user_id PK, FK
    text id PK
    text message
    timestamptz at
  }
  GUEST_INVENTORY_IMPORT {
    uuid user_id PK, FK
    text id PK
    timestamptz imported_at
  }
```

Each table has separate SELECT, INSERT, UPDATE, and DELETE policies binding
ownership to `auth.uid()`. Authenticated clients have direct read access to
their own rows. The write RPC verifies the session owner, locks the workspace
revision, and applies incremental changes in one transaction. A stale write
reports a conflict and refreshes the workspace so the user can review before
retrying. Unauthenticated clients have no workspace table or RPC access. Shopping
source IDs are historical references so entries can survive removal of the
original inventory item. Purchase, expiry, and opening dates are date-only.
Unknown expiry stays empty.

Account data refreshes when the window regains focus or from **Account →
Refresh cloud data**. Cloud writes require connectivity. If a request fails,
refresh before retrying to see whether the change reached the server. The app
has no offline write queue.

After sign-in, the dashboard and Account page offer to copy eligible guest
inventory. The confirmation shows the item count. It copies only personal
inventory fields, including original detection provenance, and leaves guest
storage intact. Samples, photos, shopping, and guest preferences stay in the
guest workspace. Existing cloud rows win on ID collisions. Per-account import
receipts prevent retries from restoring an item after it was imported and later
deleted. Review the guest items before confirming on a shared browser.

Scanner images stay in the browser. Attached inventory photos are stored
locally on the current device under the account or guest workspace. They do
not sync across browsers and may be lost if browser storage is cleared. The
schema reserves an optional image reference for future private storage.

### Test coverage

- `cd frontend && npm test && npm run build && npm run test:e2e` runs frontend
  tests, the production build, and Chromium tests. The account tests mock
  Supabase HTTP responses. The Phase 6 browser inference tests load the
  committed ONNX model and execute it locally.
- `supabase/tests/run-api-tests.sh` starts disposable PostgreSQL and PostgREST
  containers with two independent JWT users. It verifies ownership, RLS,
  field constraints, atomic import, idempotence, and concurrent saves through the
  database API. The containers and test users are removed after the test.
- `python -m unittest discover -s tests` runs the existing dataset and Computer
  Vision regression fixtures. See Phase 6 above for artifact verification.

Hosted Supabase Auth and email delivery need a project configured through the
Dashboard checklist.
