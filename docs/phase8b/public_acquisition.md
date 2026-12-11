# Phase 8B.1 · Automated public acquisition

## Candidates checked on 2026-12-11

Roboflow's public pages and API were reachable. The numbers below are **release
image counts** and **project-wide box counts**, from separate API responses.
The actual intersection of released photos and usable boxes is measured
during acquisition. The selected versions are available as object detection
YOLOv8 exports. A blank augmentation configuration means the provider
reported no version-level augmentation. Source-photo lineage, backgrounds,
annotation completeness, packaging diversity and V1 overlap still require
inspection.

| Verified source | Version | Published license | Images in release and relevant project boxes | Intake decision |
| --- | --- | --- | --- | --- |
| [Milk · Mateo Ojeda](https://universe.roboflow.com/mateo-ojeda/milk-zum2p) | 1 | CC BY 4.0 | 200 images. Milk 200 boxes. No published augmentation or preprocessing for this version. | Prioritize milk. Review packages and backgrounds. |
| [Egg · Chicken Farm](https://universe.roboflow.com/chicken-farm/egg-7e5hx) | 1, also lists 2 | CC BY 4.0 | 546 images in v1. Egg 2,658 project boxes. Auto-orient and stretch. | Inspect egg-by-egg completeness and birds/production backgrounds versus household scenes. |
| [Lipstick · Passcheckers](https://universe.roboflow.com/passcheckers/lipstick-vanyi) | 1 | CC BY 4.0 | 288 images. Lipstick 1,080 boxes. Auto-orient and stretch. | Inspect sets, trays and adjacent products. |
| [Toothbrush · practicas-preprofesionales](https://universe.roboflow.com/practicas-preprofesionales/toothbrush-wovr9) | 1 | CC BY 4.0 | 200 images. Toothbrush 200 boxes. No published preprocessing. | Combine with COCO/Open Images when rights permit and prioritize distinct product groups. |
| [Indian Grocery Object Detection · agentsk47](https://universe.roboflow.com/agentsk47/indian-grocery-object-detection-mfsnx) | 1 | CC BY 4.0 | 403 images. Tresemme shampoo 54 and Nivea Soft moisturizing cream 34 boxes. Ten labeled products. Auto-orient and stretch. | Map exactly those two supported products. Brand availability is narrow and conditioner is excluded. |
| [Sunscreen · MyProject](https://universe.roboflow.com/myproject-ygzyy/sunscreen-inubv) | 1 | CC BY 4.0 | 300 images. Sunscreen 300 boxes. Auto-orient and stretch to 512. | Verify visual diversity and package semantics before acceptance. |
| [Bread · IPCV Assignment](https://universe.roboflow.com/ipcv-assignment/bread-e3jws) | 3 | CC BY 4.0 | 300 images. Maltese-Bread 354, Baguette 362, Ciabatta 208 boxes. Auto-orient and stretch. | Use a modest sample across subtypes and scenes. |
| [Rice · projectwachi](https://universe.roboflow.com/projectwachi/rice-youlh) | 1 | CC BY 4.0 | 200 images. Rice 201 boxes. Auto-orient and stretch. | Hold cooked dishes or unclear meanings during batch review. |
| [Apple · apple-rdxuk](https://universe.roboflow.com/apple-rdxuk/apple-stiic) | 1 | Public Domain listing | 37 images and 43 apple boxes. No published preprocessing. | Hold pending underlying author and terms verification. Start with COCO/Open Images for apple. |
| [Shampoo · serah](https://universe.roboflow.com/serah-c7myc/shampoo-jhwd8) | 1 | CC BY 4.0 | 2,518 version images and 1,578 project shampoo boxes. Release declares three variants with rotate, brightness and noise. | Excluded from the default shortlist. |

Use the respective project/owner as attribution along with the underlying
photo or license evidence where required. The catalog stages the checked
versions and exact mappings. It does not mark them approved. Serum remains
a gap. The Universe search returned a branded serum bar and unrelated
projects. Use custom photos for serum/moisturizer differentiation and
broader shampoo packaging. [Collection guide](collection_and_annotations.md)

### Other repositories

- **COCO 2017**, COCO Consortium and credited photographers. The published
  detector configuration confirms apple, banana and toothbrush and reports
  118,287 training and 5,000 validation images. The adapter takes the
  official validation instances JSON, converts COCO XYWH boxes to frozen
  YOLO IDs, and selects photos only from explicit per-image license IDs.
  Image IDs, original Flickr references and license records are retained.
  The actual target subset counts are pending. COCO annotation terms and
  each image's rights must be checked separately. Train/val refers to the
  upstream release. Accepted imports are training-only within KostMate.
  [COCO API](https://github.com/cocodataset/cocoapi) ·
  [Published class configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml) ·
  [COCO terms](https://cocodataset.org/#termsofuse)
- **Open Images V7 box task**, Google and credited photographers. The
  published 600-class detector configuration contains Apple, Egg (Food),
  Milk, Lipstick, Toothbrush, Bread and Banana. The adapter reads the
  official boxable MID table and published validation boxes and photo
  metadata. It selects explicit per-photo license URLs, retains attribution
  fields, and quarantines target group boxes, depictions and rotated
  metadata cases. Image and box counts for a rights-cleared subset remain
  pending. Treat Milk and lipstick as proposals until the sample review
  confirms compatible packaging semantics. [Publisher repository](https://github.com/openimages/dataset) ·
  [Download and license documentation](https://storage.googleapis.com/openimages/web/download_v7.html) ·
  [Published class configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/open-images-v7.yaml)
- **LVIS v1**, Gupta, Dollár, Girshick and the LVIS project. The published
  reader taxonomy includes apple, egg, milk, shampoo and toothbrush. The
  official project reports 159,623 annotated images and offers
  large-vocabulary instance segmentation JSON. Confirm targeted counts,
  licenses for annotations and underlying images, and exact box semantics
  before reuse. LVIS uses COCO photographs, so duplicate risk with COCO is
  high. It is an alternate investigation source and has no automated
  intake here. [LVIS official API and citation](https://github.com/lvis-dataset/lvis-api) ·
  [Published class configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/lvis.yaml)
- **Grocery Store Dataset**, Klasson and collaborators. The publisher's
  README describes 5,125 smartphone images, 81 fine classes, apple
  varieties and milk carton examples. It is image-level classification.
  It can inform a collection plan. Its labels do not supply object boxes.
  [Owner dataset README](https://github.com/marcusklasson/GroceryStoreDataset)

The Cloud run acquired metadata, not training images. Three reviewed CC BY
4.0 Roboflow version API requests yielded signed YOLO export links for milk,
egg, and lipstick. Cloud's proxy rejected the subsequent archive requests.
COCO annotation storage and Open Images metadata/image storage were blocked
from Cloud. The acquisition code supports these providers in Colab.
Dataset assets, release licenses, subset counts and visual quality still need
to be checked in the notebook run.

## Exact Colab run order

1. Open [the updated notebook](../../notebooks/06_dataset_improvement_v2.ipynb).
   Run A in a fresh CPU session to mount Drive and update the checkout. A
   previously restored approved V1 tree is reused when C runs. For
   Roboflow, add `ROBOFLOW_API_KEY` under Colab Secrets and grant notebook
   access. B1 refreshes metadata. Use its optional Universe search to
   investigate further candidates.
2. Review release terms and select IDs in B2. A manageable pilot starts with
   `rf_milk_v1`, `rf_egg_v1`, `rf_lipstick_v1`,
   `rf_toothbrush_v1`, and `rf_packaging_v1`. If choosing COCO, set the
   verified image `license_ids`. If choosing Open Images, supply the
   verified per-image `license_urls`. Add new reviewed Universe versions
   under `extra_sources` with the same configuration fields and exact
   label mappings. If you obtained official files separately, use
   `local_instances` or `local_metadata`. For a manual Roboflow export,
   provide `local_archive` and its recorded `archive_sha256` in the
   source choice, and still use live metadata to verify the release.
3. B2 caches raw archives, selected individual photos, and resumable
   partials in `MyDrive/KostMate/phase8b/intake/public_cache`. Resume
   by rerunning the same source IDs. A server with a matching strong ETag
   and Range support allows byte continuation. Other replies restart
   safely. ZIP members, CRC, available space and cached SHA-256 are
   checked. Read the failures before increasing quotas.
4. In B3, review the license register once per source via
   `rights_updates` and `rights_reviewer`. Use the batch selector to
   view and record class-specific decisions and findings. The sheets
   sample different duplicate groups and scenes. Review backgrounds,
   objects without boxes, pack semantics, multiple instances and noise.
   Inspect `distribution.csv`, `object_sizes.csv`, `cross_source_candidates.csv`, and each source's
   `risk_summary.json` and `excluded.csv`. Severe or heavily repeated
   material should be rejected or privately relabeled. Save individual
   problem IDs in B4's optional exclusion list. Accepting a class stratum
   records the selected sample and its actual size.
5. In B4 set `apply_public = True` to create or refresh accepted intake
   rows. A mixed-class image requires every represented class decision.
   Accepted public batches are training-only and labelled as sampled review.
   Files, hashes, rights and approval records are bound in an admission
   receipt verified by the V2 builder. Unreviewed rows remain draft.
   A version or sample change resets the applicable decisions. Keep the
   public work in Drive for backups. Include V1 license approvals in C
   using its draft source records and per-source `reviewed_v1_sources`
   where needed.
6. Put the eight unique **original** Phase 8A photos in
   `intake/phase8a_diagnostic/images` or place a ZIP containing that
   `images/` layout in `phase8b/phase8a_diagnostic.zip` and enable its
   extractor in B4. For independent test photos, annotate with a trusted
   tool such as a private CVAT instance, using the
   [frozen class order](collection_and_annotations.md#frozen-annotation-vocabulary).
   Save paired YOLO files under `intake/custom_test/images` and
   `intake/custom_test/labels`, or use a ZIP with those inner folders.
   Name photos `session__photo.jpg` and labels `session__photo.txt`.
   A small optional `custom_test/session_products.csv` with columns
   `session,product_groups` associates whole sessions with known shared
   physical products. Use matching session and product IDs in development
   records when applicable. Register custom consent once, complete individual
   test review and supply the review receipt in B4. This generates the
   intake rows without per-image CSV editing. Only intentionally reviewed
   negatives can have empty labels.
7. Run D to seal the independent test images. Record the digest separately
   and use it in E. The builder checks overlap across V1, accepted public,
   custom development, diagnostics, and the sealed test. Run F to keep
   development and locked evaluation in separate backups. Existing V1,
   baseline weights, and the previous independent seal remain untouched.

The new acquisition gate operates on private data only. It does not train,
deploy or modify the existing application.
