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

## Resume the interrupted YOLO26n run

Use the existing run `v2-v1-benchmark-02-historical` and its recorded benchmark
SHA-256 `f19a2394aaa257d7f367ddcf0bd9cf8e25cf1c30c10bc2b21f78950cb42ca82e`.
The reported audit retained 4,204 training, 887 validation, and 818 benchmark test
images. The Drive run `phase8b/benchmark_experiments/v2-v1-benchmark-02-historical/v2n_finetuned`
reported 12 completed rows, with `last.pt`, `best.pt` and the periodic
`epoch0.pt`, `epoch5.pt` and `epoch10.pt` checkpoints. The target remains 100 epochs.

### Inspect now on a CPU runtime

1. Open the latest [notebook 07](../../notebooks/07_v2_benchmark_experiment.ipynb).
   Update an existing clean checkout to `main` if Stage A reports it is stale.
   Run **A**. It mounts Drive and locates the existing bundle. Skip **B**.
2. In the first **C** code cell, set `run_cpu_inspection = True` and run it.
   Leave the original benchmark name and digest in place. Inspection reads
   your trusted checkpoint on CPU. It checks archive integrity, checkpoint
   version, optimizer and EMA state, original configuration, experiment name,
   and the matching `results.csv` prefix. It prints the selected checkpoint,
   its SHA-256, the saved epoch and the next human-numbered epoch. Keep the
   optional `expected_last_pt_sha256` blank unless you already recorded a
   trusted `last.pt` hash. A valid `last.pt` at index 11 resumes at epoch 13.
   Inspection leaves the source files and benchmark untouched.

### Resume when a GPU is available

Run **A** and the first **C** code cell in the GPU runtime. Then enable both
`run_training` and `resume_training` in the second **C** code cell. The resume
verifies the existing benchmark's development receipt and copies only train
and validation, with progress every 250 image/label pairs. It uses the original
saved configuration, optimizer, learning-rate schedule, scaler and early-stopping
state when present. The original `results.csv` is copied. If `last.pt` is
unusable, select the latest valid optimizer checkpoint whose epoch is supported
by the CSV. Any rolled-back CSV rows are retained as a separate pre-resume
history copy. The original Drive experiment remains intact.

The notebook saves each newly completed epoch under the same benchmark run in
`resume_backups/v2n_finetuned/<attempt>`. The source backup stays read-only. A
failed step leaves the previous verified recovery checkpoint available. Native
Ultralytics may strip optimizer state locally at the end. The recovery backup
keeps the last optimizer-backed `last.pt` from the epoch callback. After a second
interruption, use the latest validated recovery folder as `resume_source_override`.
For future validation, point `completed_yolo26n_resume` at the finished recovery
folder. Steps D and E remain optional and disabled during resume.

### Optional private Kaggle GPU

1. Create a **private** Kaggle Dataset with the existing bundle's
   `benchmark.json`, `development/`, and `reports/`, preserving their layout under
   `bundle/`. Leave out `benchmark_holdout/` and any other evaluation images.
   Attach a second **private** Kaggle Dataset with a complete copy of the saved
   `v2n_finetuned/` experiment, including weights, reports and `results.csv`.
2. Open notebook 07 in a private Kaggle Notebook with a GPU accelerator.
   In A set `use_kaggle = True` and point `kaggle_bundle` and
   `kaggle_checkpoint_backup` at the mounted private input folders. Use the pinned
   dependencies from the repository. The checkout and dependency installation
   need network access unless you supply them in your environment.
3. Run **A**, skip **B**, and follow the same two **C** cells. Source mounts under
   `/kaggle/input` remain read-only. The notebook writes the recovery to
   `/kaggle/working/KostMate-private/phase8b/benchmark_experiments/<run>/resume_backups/`.
   Save or download that recovery folder privately before discarding the runtime.
   Reattach it as a private checkpoint input on the next attempt if needed.

## Persistent backups for resumed and new runs

The original epoch-12 YOLO26n checkpoint is still the starting point when no
newer verified version exists. The completed 60-epoch YOLO26n and interrupted
80-epoch YOLO26s checkpoints from the crashed Kaggle session are reported lost.
The benchmark directory and its pinned digest stay the same. `/kaggle/working`
can hold an active run and staging files during one session.

### Dedicated private Kaggle Dataset

1. In Kaggle, create a **new private Dataset** for checkpoint versions. Use a
   different slug from the benchmark and the epoch-12 Dataset. Seed it with a
   single file named `checkpoint-target.json` containing exactly this JSON:

   ```json
   {"purpose": "kostmate_checkpoint_backups", "schema": 1}
   ```

   Keep the Dataset private, restrict access, and use one training writer at a
   time. Create a Kaggle API access token in your account settings and add it
   to Kaggle Notebook Secrets as `KAGGLE_API_TOKEN`. Grant that notebook access.
2. Run **A**, skip **B**, and run the checkpoint settings cell in **C**. In the
   **External backup verification and recovery (CPU)** cell choose `kaggle`, set
   `kaggle_backup_dataset = "owner/dataset-slug"` and `backup_action = "preflight"`.
   The CPU probe uploads a tiny ZIP using the same `.zip.bin` name as a checkpoint.
   Kaggle must list the opaque file and return its exact bytes. The private target,
   marker, exact version and SHA-256 must verify before a Kaggle training
   cell will run. A GPU is unnecessary for the probe or read-back.
3. When you choose to train, enable `run_training` in **C**. For the surviving
   `v2n_finetuned` epoch-12 backup also enable `resume_training`. Each run
   automatically publishes at epochs divisible by five and at normal
   completion, including early stopping. The completion package uses the snapshot
   saved before Ultralytics strips optimizer state. The remote version includes
   optimizer-backed `last.pt`, `best.pt`, `results.csv`, training settings, runtime and
   benchmark provenance, and SHA-256 and resume receipts. It excludes data images,
   credentials, previews, logs and redundant periodic weight files.
4. Keep the printed version identifiers and SHA-256 receipts. A submission without
   a clear response is polled and read back instead of immediately submitted again.
   Upload and read retries are bounded. If persistence cannot be verified, the
   training callback stops rather than continuing without a remote backup.
   Older Dataset versions are kept. Use a dedicated Dataset with enough storage
   for both checkpoints per version and allow for Kaggle's account rate and version
   limits. The probe uses one version. A full 100-epoch run can use up to 21 training
   versions including completion. An unverified latest version is safe to leave
   in place while you restore an earlier verified version.
5. In a new session, choose `train_model` for either `v2n_finetuned` or
   `v2s_comparison`, then use `backup_action = "restore"`. Supply
   `kaggle_recovery_version` for a known version or leave it blank to search tagged
   backups and scan the last 15 versions for that model. The CPU cell reads back the artifact and checks the
   archive, file hashes and pinned benchmark. An incomplete version sets the
   resume source and pins the restored `last.pt` digest. A completion version
   supplies `best.pt` for validation. If training will continue, run a preflight
   again in the current session before resuming. After resuming YOLO26n, start a
   fresh YOLO26s run only if no verified YOLO26s checkpoint is available.

### Verified S3 alternative

If the Kaggle probe cannot pass, provision a dedicated private AWS S3 bucket with
all four **Block Public Access** controls enabled. Grant the notebook identity
`GetBucketPublicAccessBlock` and `PutObject`/`GetObject` on its dedicated prefix,
with no permission to delete checkpoints. Keep AWS credentials in notebook
Secrets as `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and, for temporary
credentials, `AWS_SESSION_TOKEN`. Select `backup_backend = "s3"`, set `s3_bucket`,
`s3_region`, and the chosen prefix, then run the same CPU preflight. The adapter
uses unique keys, prevents replacement, and retrieves each object by authenticated
`GetObject` to check the SHA-256. Use the saved key with `s3_recovery_key` to restore,
or find it in the private prefix using the S3 console. This path still needs
network access to S3 from the training runtime. A failed probe blocks training in
Kaggle until a verified external store is available.

## Recover from the epoch-15 Kaggle verification failure

The interrupted YOLO26n run reported 15 completed epochs and a 45.4 MiB archive.
The live diagnostic confirmed that version 4 reached READY and Kaggle expanded
the checkpoint ZIP into files. Versions 2 and 3 were JSON probes. Preserve
the extracted version, the surviving trainer directory, and any downloaded copies.
Use the version 4 procedure below if the local directory is unavailable.
The original epoch-12 checkpoints and benchmark remain separate. Skip B.

1. Open Notebook 07 and run A and the settings cell in C. Use the CPU backup
   cell with `backup_action = "diagnose"` and the same private Dataset slug.
   Optionally set `kaggle_recovery_version` to inspect one specific version.
   The cell lists each requested version's files, processing status where
   available, and the checkpoint receipt. A listed receipt alone is not a
   verified attachment. Use `restore` to download and verify its archive.
2. If the epoch-15 ZIP still exists, set `backup_action = "retry"` and enter
   its path in `local_checkpoint_archive`. The cell verifies the existing
   archive and reuses its identity. It checks matching remote versions before
   it submits another version. The local ZIP stays in place throughout.
3. If the old release removed the temporary ZIP, use `backup_action = "package"`
   and set `local_checkpoint_dir` to the surviving **trainer** `v2n_finetuned`
   directory. For a resumed Kaggle run, look under
   `/kaggle/working/kostmate-runs/<benchmark>/resume/<attempt>/v2n_finetuned`.
   It must contain `weights/last.pt`, `weights/best.pt`, `results.csv` and the
   `reports/` provenance. An earlier recovery directory can contain epoch 14
   because the old hook attempted upload first. The CPU package cell validates
   the checkpoint and prints the archive path and SHA-256. Use that path for
   `retry`, or download it before leaving Kaggle. If only an earlier valid
   checkpoint survives, use its recorded epoch.
4. Run C's CPU inspection with `resume_source_override` pointing to the verified
   epoch-15 directory, or use `restore` to set the source from the verified remote
   version. If 15 completed rows match `last.pt`, training starts at epoch 16 of
   100 when explicitly enabled later. Keep the epoch-12 source as a fallback.

Automatic publication transfers the recovery ZIP as an opaque `.zip.bin` file
and reads the exact requested version. The local archive remains a regular ZIP.
Each failed poll logs the version, phase and sanitized cause. Polling defaults to
30 attempts with an initial 10-second wait that grows to a maximum of 60 seconds.
Adjust `kaggle_poll_attempts`, `kaggle_initial_wait_seconds` and
`kaggle_max_wait_seconds` in C's CPU cell. A version seen in a Dataset listing
still needs validated byte-for-byte read-back. Failed uploads leave the verified
local archive and its `.local.json` SHA-256 receipt in `checkpoint-archives/`,
alongside the trainer or under the run folder for CPU packaging.

### Explicit manual backup mode

Use `manual_backup_mode = True` in the training cell only in an interactive
session where you can download files while the cell waits. Every five completed
epochs and at normal completion, the notebook pauses with a verified local ZIP.
Download it from the link or the Kaggle file pane to off-runtime storage. Check
the downloaded file's SHA-256 and enter it to continue. If you cannot download
it, keep the cell paused or stop and retain the archive before ending the
runtime. Kaggle session loss can still erase any local-only copy. The notebook
records manual artifacts as locally verified and does not mark them externally
verified. Automatic Kaggle and S3 publication remain available when their probe
passes.

### Recover Kaggle Dataset version 4 on CPU

1. Run **A** and the first **C** code cell in Notebook 07. Skip **B**. Keep
   `train_model = "v2n_finetuned"` and the existing benchmark SHA-256.
2. In **C · External backup diagnostics and recovery (CPU)** set
   `backup_backend = "kaggle"`, your same private `kaggle_backup_dataset`,
   `kaggle_recovery_version = 4`, and `backup_action = "recover_extracted"`.
   Keep `legacy_completed_epoch = 15` and the prefilled original ZIP receipt.
   It records `recovery-v2n_finetuned-e015-1bdc18012a3f4a57aad41dfe8febf927.zip`,
   47,585,309 bytes, and SHA-256
   `5491d816deadcbc0412b411f49978bce408e889b7477b147b28e3d0bb3046580`.
3. Run the CPU cell. It checks the exact version and outer receipt, then checks
   each extracted file against `bundle-receipt.json`. It checks the benchmark
   and training configuration, the 15 completed history rows, model identity,
   and optimizer-backed `last.pt` and `best.pt`. A successful recovery prints a
   local path and pins the restored `last.pt`. Its report says
   `verification = "extracted_files_sha256"` and
   `original_archive_bytes_verified = false`. The matching outer receipt is
   historical metadata. The extracted version cannot prove the original ZIP
   byte stream. A valid run resumes at **epoch 16 of 100** when training is
   enabled separately.
4. To test opaque transport in your private Dataset, set
   `backup_action = "preflight"` and rerun the CPU cell. It uploads a tiny ZIP
   sent as `.zip.bin`, then requires that exact file and SHA-256 on versioned
   download. A JSON-only probe does not establish whether Kaggle will unpack
   archives. If the opaque probe fails, use the diagnostics or manual workflow
   before enabling automatic training.
5. To republish the recovered files, set `local_checkpoint_dir` to the path
   from step 3 and use `backup_action = "package"`. This creates a **new** ZIP
   and a new digest. Set `local_checkpoint_archive` to that ZIP and switch to
   `backup_action = "retry"`. The uploader sends it as `.zip.bin` and verifies
   the exact new remote version and bytes. Keep version 4. If you still have
   the original ZIP, compare it to the recorded size and digest and retry that
   file directly.
