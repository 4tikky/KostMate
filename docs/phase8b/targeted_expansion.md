# Phase 8B.2 · Targeted dataset expansion

The owner reported 200 accepted rows in Drive from `rf_bread_v3`,
`rf_milk_v1`, `rf_packaging_v1`, and `rf_toothbrush_v1`. Leave those
sources out of the acquisition list. The expansion appends reviewed rows.
Existing accepted images, labels, intake records, source rights, and admission
receipts are preserved. Acquiring under an already admitted source ID is
blocked so a retry cannot alter its images or labels. Use a new source ID
for a new release or a revised draft of an admitted source.

## Selected candidates

I verified public Roboflow project and version metadata for the sources below
on 2026-12-11. Every listed Roboflow version is an object detection release,
reports CC BY 4.0 and no configured release augmentation, and returned a signed
YOLOv8 export URL. Image counts are for the selected release. Box counts are
project-wide provider counts. They do not establish the contents of the
downloaded split, training usefulness, photographer rights, or near-duplicate
prevalence. Many releases disclose stretch preprocessing.

| Target and planned cap | Exact source ID | Verified provider evidence and review focus |
| --- | --- | --- |
| Apple · 70 | `coco_apple_train2017` | COCO 2017 train, COCO contributors and photographers. The published detection taxonomy contains apple and lists 118,287 training images. Use the official boxes and only reviewed image license IDs. Apple subset size must be measured. [COCO terms](https://cocodataset.org/#termsofuse) · [Published 2017 configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml) |
| Apple · 30 | `rf_red_apple_marani_v1` | mahdi marani, v1, 160 images, 158 project Red apple boxes. Check close-ups, indoor backgrounds, low-variety shots and V1 overlap. [Release](https://universe.roboflow.com/mahdi-marani/red-apple-jl8of/dataset/1) |
| Egg · 55 | `rf_egg_msdl_v5` | MSDL, v5, 153 images, 1,059 project egg boxes. V5 reports neither augmentation nor preprocessing. Verify one box per visible egg and reject production-line scenes that add little household context. [Release](https://universe.roboflow.com/msdl/egg-pc5q7/dataset/5) |
| Egg · 25 | `rf_egg_aap_v1` | AAPProject, v1, 200 images, 592 project egg boxes. The chicken category is excluded. Prefer kitchen, hand, carton and tabletop scenes during review. [Release](https://universe.roboflow.com/aapproject/chicken-and-eggs/dataset/1) |
| Serum · up to 60 | `rf_serum_glowface_v3` | glowface, v3, 456 images across seven product labels, 127 project boxes for the explicitly named Sunday Riley vitamin C serum. This is one confirmed product line. The export is a useful pilot. Collect other brands and dropper/pump/carton types for broader coverage. [Release](https://universe.roboflow.com/glowface/skincare-btmzu/dataset/3) |
| Lipstick · 45 + 15 | `rf_lipstick_create_v1`, `rf_lipstick_adinda_v1` | create space v1 has 127 images and 183 project lipstick boxes. Adinda Salsabila v1 has 26 images and 34 boxes. Check actual lipstick versus tint, gloss, boxes, and misleading cosmetics. [Create space release](https://universe.roboflow.com/create-space/lipstick-sk2se/dataset/1) · [Adinda release](https://universe.roboflow.com/adinda-salsabila/lipstick-detection/dataset/1) |
| Sunscreen · 35 + 25 | `rf_sunscreen_deteksi_v3`, `rf_sunscreen_honasa_v2` | deteksiskincare v3 has 89 images and named products including Wardah, Hanasui, Skintific and Somethinc. Honasasuncream v2 has 528 images and an explicit released-label remap. Only a small allowlist of product labels is mapped. The sampler spreads selections across raw labels. Explicit sunscreen products remain sunscreen when their package uses the word “serum.” [deteksiskincare release](https://universe.roboflow.com/deteksiskincare/skincare-detection/dataset/3) · [Honasasuncream release](https://universe.roboflow.com/p-4ufev/honasa-sunscreen/dataset/2) |
| Rice · 20 + 20 | `rf_rice_bags_v4`, `rf_rice_ingredient_v1` | Laxmis Workspace v4 has 34 images, with 33 project rice-bag boxes. IngredientModel v1 has 150 images and 153 project Rice boxes. Its release explicitly remaps Rice to rice. Check that packaging is identifiable and that ingredient examples represent uncooked rice. [Rice bag release](https://universe.roboflow.com/laxmis-workspace-z40pb/rice-bag-detection/dataset/4) · [IngredientModel release](https://universe.roboflow.com/ingredientmodel/rice-gjt9o/dataset/1) |

The 400 images are a total cap. A smaller, diverse batch is preferable to a
quota filled with repeated frames or uncertain labels. Inspect the contact
sheets for distinct settings, close and medium framing, packaging, repeats,
all visible instances, and annotation quality. The acquisition adds a
session cap where filename lineage is available and shows raw source labels on
new contact sheets. These heuristics cannot establish original-photo status.

### Exact egg investigation

The Chicken Farm v1 project API returned `Egg` as the project label,
546 images for the release, and a YOLO export URL. This does not establish the
actual contents of the Drive ZIP or its `data.yaml` class tokens. The old
acquisition error could cover zero images under the recognized layout,
a mismatch against the exact class mapping, missing or invalid labels, known
augmentation, or unreadable image bytes. The original failed archive and
Colab outputs were unavailable in Cloud, so the exact cause remains open.

In the existing Colab intake, run **B1a** with `diagnose_egg_v1 = True`. The
read-only audit uses `public_cache/rf_egg_v1/yolo` or validates and extracts
the cached `export.zip` if needed. It writes `public_review/rf_egg_v1-diagnostic.json`
and a per-image CSV with the old adapter's layout and mapping results,
label issues, and decode results. It also reports the outcomes using the
new adapter's support for both common YOLO layouts and safe case-only class
matching. The old rights and box-quality gates stay in place. If the cache is
missing, restore or provide the original archive in Colab before diagnosing.
The new screening report records rejection reasons even when a run produces
zero drafts.

### Live access boundary

Roboflow metadata and signed export-link requests succeeded for the selected
versions. Attempts to open the archive hosts returned Cloud proxy
`CONNECT HTTP 403`. COCO's official annotation endpoint was blocked from
Cloud as well. No image archives or photos were downloaded for this
expansion, and no actual new boxes were visually reviewed. The previous
`rf_rice_v1` project returned a signed link during this check, which does not
establish that its archive is reachable in Colab. The new rice candidates
have separate source IDs and do not retry or overwrite that release.

## Resume in the existing Colab notebook

1. Open [the V2 notebook](../../notebooks/06_dataset_improvement_v2.ipynb).
   Rerun **A** in a fresh CPU session to load the current code with the same
   Drive intake folder. Leave the original cache, drafts, rights records,
   receipts, and review CSVs in place.
2. Run **B1** to refresh release metadata, then run **B1a** to diagnose the
   original egg failure. Review the sources and terms above. In **B2**, set
   `use_phase82_shortlist = True` to select exactly these IDs. You can also
   enter a subset in `selected_source_ids` and run a small batch first.
   Supply the COCO image license IDs you reviewed or temporarily leave the
   COCO ID out. The COCO source can instead use the official
   `instances_train2017.json` via `local_instances`.

   ```python
   selected_source_ids = [
       "coco_apple_train2017", "rf_red_apple_marani_v1",
       "rf_egg_msdl_v5", "rf_egg_aap_v1",
       "rf_serum_glowface_v3",
       "rf_lipstick_create_v1", "rf_lipstick_adinda_v1",
       "rf_sunscreen_deteksi_v3", "rf_sunscreen_honasa_v2",
       "rf_rice_bags_v4", "rf_rice_ingredient_v1",
   ]
   ```

3. Use **B3** to inspect new contact sheets and record rights and batch
   decisions. See `public_review/review_changes.csv` for the affected batch
   ID, old and new fingerprints, and the archived decision. Only changed
   batches reopen. Cross-source grouping is recalculated against existing
   drafts. Newly proposed rows linked to a previously accepted batch that
   needs re-review are held until you re-review that batch. Old admitted
   rows and rights remain intact and unrelated decisions remain in place.
   Pending prior batches also remain visible when B3 is rerun.
4. Use **B4** with `apply_public = True` to append newly cleared training
   rows. Check `previous_intake_preserved`, `converted_to_train_intake` and
   `held_for_overlap_review`. The optional exclusion IDs affect pending
   additions only. Keep the eight unique Phase 8A diagnostic photos, the existing
   test seal, and approved V1 unchanged. Resume **C–F** when a verified
   V2 candidate is needed and stop before training.

## Retry of the reported Colab ZIP failures

The supplied Colab run produced 192 new candidates. Three exports stopped
at the duplicate-entry guard, and the Deteksi Skincare export yielded two
candidates. The failed ZIPs and Deteksi images are in the existing Drive
intake. They were unavailable in the Cloud checkout, so the duplicate
equality results and cause of the low yield still need the Colab replay.

1. Open the [updated V2 notebook](../../notebooks/06_dataset_improvement_v2.ipynb)
   in a fresh kernel. Run **A** and **B1** with the same private Drive intake
   and Roboflow Secret. Skip full **B2**. In **B2a**, set
   `run_failed_zip_retry = True`. This retries only
   `rf_serum_glowface_v3`, `rf_sunscreen_honasa_v2`, and
   `rf_rice_bags_v4`. A matching cached ZIP is reused before any archive
   transfer.
2. Look in each source's `public_cache/<source-id>/archive_checks/`.
   Its JSON records the original SHA-256, each duplicate's entry index,
   byte length and SHA-256, and the derived filename and SHA-256 when
   available. The Roboflow-only exception applies to byte-identical regular
   `data.yaml` duplicates. Other duplicates, conflicting manifests,
   traversal, symlinks, CRC failures, and unsafe or missing declared split
   paths fail the retry. Conflicting contents are reported by hash and the
   original remains in place. Class mapping uses the validated extracted
   manifest, and invalid annotation class IDs are quarantined by screening.
3. In **B2b**, set `run_sunscreen_diagnosis = True`. Read
   `public_review/screening_diagnostics/rf_sunscreen_deteksi_v3/screening.json`
   and the accompanying `excluded.csv`. The JSON includes declared classes,
   configured and effective mappings, unmapped box counts, annotation
   issues, decoding failures, known augmentation and selection filters,
   exact duplicates, group counts, the cap, and a comparison with the saved
   drafts. Rows left after the cap are counted separately from rejections.
   The replay leaves the drafts and its gates unchanged.
4. Run **B3** with `review_source_ids = draft_source_ids`. **B2a** fills that
   list from all completed expansion drafts in Drive, so the existing
   candidates and recovered sources appear together. If an actual overlap
   reopens a prior batch, review the affected stratum listed in
   `review_changes.csv`. Existing admissions and unrelated decisions are
   preserved. Proceed to **B4** only to append cleared training rows.

## Deteksi v3 mapping-only retry

The owner reported that B2b inspected 89 images and 50 exported labels, and
that 87 rows had no mapped boxes. Only the old Skintific sunscreen mist
label matched, yielding two drafts with no reported annotation or decode
failures. The screening JSON and cached images remain in the private Drive
intake. The local regression fixtures exercise the revised policy. They
cannot establish the actual Deteksi candidate count after retry.

Open the [updated notebook](../../notebooks/06_dataset_improvement_v2.ipynb),
run **A** with the same Drive intake, then run **B2c** once. It reuses
`public_cache/rf_sunscreen_deteksi_v3/export.zip` and checks its SHA-256
against the original source record. It compares every exact label and class ID
in `public_review/screening_diagnostics/rf_sunscreen_deteksi_v3/screening.json`
against the cached `data.yaml`. No Roboflow download is needed. If the report
is stale or missing, rerun **B2b** on that intake first.

The [Deteksi-only reference catalog](../../configs/deteksi_sunscreen_products.csv)
recognizes full product names even when export punctuation or casing differs.
It includes identifiable sunscreen gels, creams, sticks, sprays, mists,
UV-protection milk and sunscreen serums. As examples, the verified product label
Wardah UV Shield Active Protection Serum SPF 50 remains sunscreen, and Skin
Aqua UV Moisture Milk maps to sunscreen. Neither product is inferred from the
word “serum” or “milk” alone. SPF loose powder is excluded. Truncated,
unmatched or ambiguous product labels remain pending. To confirm one in
**B2c**, set `confirmed_sunscreen_labels` with its exact exported label, brand
and packaging or manufacturer evidence. The cap is 35, with priority for
less-represented brands and products and the existing three-per-session cap.

- `public_review/deteksi_mapping_retry/proposed_mapping.csv` lists every
  exported class ID and exact label, its catalog match, brand, target and
  mapping, exclusion or pending decision.
- `public_review/deteksi_mapping_retry/retry_summary.json` records effective
  mappings, the two original drafts as a reference count, the revised count,
  candidates by brand, excluded and pending labels, and affected review
  fingerprints.
- `public_drafts/rf_sunscreen_deteksi_v3/revisions/<revision>/` contains the
  revised draft and its screening report. The original draft and raw ZIP are
  left in place.

After the retry, **B3** can review the active Deteksi draft alongside the
already successful sources. Re-review the affected fingerprints listed in
the summary. The release-level rights decision is preserved because the
archive and source-level grant are unchanged. The retry does not write
accepted intake rows or rerun the other acquisitions.
