# Independent web-photo evaluation

Assign a custodian who has not seen the models' predictions. Keep originals,
label projects, source evidence, and sealed manifests in private storage
separate from the historical benchmark, training, and diagnostic projects.
Run the comparison only after eligibility, selection, annotation, and the
evaluation protocol are frozen. The historical benchmark and the prior
24-image export parity collection remain separate diagnostic/reference sets.

## Lock the collection plan

Record the repository commit, collection date range, publisher and query
list, page limits, sort order, and sampling seed **20261215**. Save returned
publisher IDs and raw metadata locally because catalog rankings change.
Start with a target of 60 unique photographs and at least three distinct
groups per class. Prioritize six groups each for apple, milk, egg, sunscreen,
serum, and toothbrush, at least 12 mixed-class scenes, and at least six hard
negatives. One image may satisfy multiple coverage goals. Report any shortfalls
before opening the results. Repeated photos from the same product or capture
series count as one group.

| Class | Search leads |
| --- | --- |
| Apple | single red apple on white background, apples on a kitchen table |
| Banana | bunch of bananas on a kitchen counter, loose banana in grocery basket |
| Bread | sliced loaf in bread bag, loaf on countertop |
| Egg | multiple exposed eggs in carton, single egg on counter |
| Lipstick | labeled lipstick tube, open lipstick with retail package |
| Milk | labeled milk carton on shelf, milk bottle on table |
| Moisturizer | labeled face moisturizer jar, moisturizing cream tube |
| Rice | labeled uncooked rice bag, uncooked rice with identifiable packaging |
| Serum | labeled face serum dropper bottle, skincare serum package |
| Shampoo | labeled shampoo bottle on shelf, shampoo with different packaging |
| Sunscreen | labeled sunscreen tube and spray, sunscreen stick on table |
| Toothbrush | manual toothbrush on bathroom counter, retail packaged toothbrush |
| Mixed and negatives | unpacked groceries with toiletries; juice cartons, conditioner, empty droppers |

Use Wikimedia Commons and Openverse, and use Flickr only with publisher
verification. Treat query hits as leads. Favor varied lighting, sizes,
packaging, natural settings, multiple instances, and class lookalikes. Inspect
the actual image and label text without model assistance. Record any query
changes and the same acceptance rules for the entire collection. If a stratum
has more eligible groups than needed, sort by publisher asset ID and sample with
the recorded seed before any model output is seen.

## Collect, screen, and seal

1. In [Notebook 06](../../notebooks/06_dataset_improvement_v2.ipynb), restore
   approved V1 and use C1 with a fresh private run, `external_pool = "test"`,
   and `use_clip = False`. The [acquisition guide](../../docs/phase8b/external_acquisition.md)
   covers query controls and exact publisher URL intake. For each image retain
   the publisher page, original URL, asset ID, creator, license ID and URL,
   attribution, original image SHA-256, reviewer and date. Keep a private
   evidence snapshot. Accept only clear image-level rights and record rejected
   IDs with reasons.
2. In C2 retain per-image rights decisions and group related shots by source
   series, capture session, and physical product. Run duplicate overlaps against
   every V1 split, the actual V2 training and historical benchmark images, and
   all previously inspected diagnostic originals, including the Phase 8A photos
   and the 24 export/parity cases. Notebook 06 screens approved V1 and registered
   intake. Add any missing reference images to a **private copy** of intake
   under `diagnostic` with labels and scene left blank. Keep these reference
   rows out of the candidate set. Check exact matches, near-match candidates,
   source lineage, mirrored/cropped versions, and product/session links. Resolve
   uncertain overlaps before selection. If a reference set is unavailable,
   qualify the result as diagnostic and leave independent status pending.
3. Use the [manual-only test annotation tool](../../docs/phase8b/custom_annotation.md)
   and the [frozen class and box rules](../../docs/phase8b/collection_and_annotations.md#frozen-annotation-vocabulary).
   Annotate every visible target, including mixed scenes. Independently review
   all labels and deliberate empty negatives. Use B6 preflight to check rights,
   reference overlap and class coverage. Record the final image and label hashes,
   source/lineage and annotation receipts, counts by class and group, and excluded
   cases before viewing model outputs. Use Stage D to save a new version of the
   test seal and record its SHA-256 separately. Keep any existing seal.
4. Freeze the model/receipt hashes, the shared confidence threshold **0.25**,
   and the lab's one-to-one matching rule at IoU **0.50**. Apply the same fixed
   rule to the same images for all three models. Compare per-class correct,
   wrong-class, extra and missed boxes, with denominators and missing coverage
   reported. The four runtime parity thresholds belong to the parity report.
   Review the independent results as a separate report without using them for
   threshold tuning or model selection.

## Import the reviewed labels into the lab

For each sealed image, convert the reviewed YOLO box
`class_id cx cy width height` to a JSON box
`{"classId": class_id, "bounds": {"x": cx - width / 2, "y": cy - height / 2, "width": width, "height": height}}`.
Use the original photo SHA-256 as `imageSha256`, the publisher page as
`source`, and `external_candidate` as the lab's input scope. Keep the
independent seal and full licensed source manifest with the resulting JSON/CSV
exports. The import scope alone carries no independence guarantee.
