# Boarding-house collection and annotation protocol

## Capture checklist

For the custom pilot, start with the smaller collection and local annotation tool in
[Phase 8B.3](custom_annotation.md). The broader collection goals below remain useful
when planning follow-up coverage.

- Start with 120 single-object development photos, 30 same-category
  multi-object photos, 50 mixed-category development photos and 60 independent
  test photos. Count independent capture groups and packages before increasing
  the image totals. Record true negatives separately as development or
  test images. Start with a small number covering several unsupported
  lookalikes and empty settings, then adapt as false positives are measured.
- Seek at least 12 independent training groups per class, including new
  scene/brand diversity, at least two validation groups per class and three
  locked test groups per class where feasible. Start with lipstick, shampoo,
  toothbrush and serum in light of their low V1 group counts. Include isolated
  apple and egg scenes, dairy packaging and skincare lookalikes even though
  their V1 raw totals were higher. The numbers are targets and the pipeline
  reports shortfalls.
- Use several boarding houses or rooms and multiple capture dates, devices
  and people. Capture near, typical shelf-distance and small objects. Vary
  lighting, glare, background, camera angle, scale, occlusion and quantity.
  Avoid bursts of almost-identical images. Include both simple backgrounds
  and natural clutter, unboxed products, packaging and mixed-category scenes.
- In mixed scenes, use food, skincare and toiletries in the same camera
  frame. Pair milk with sunscreen and shampoo with lipstick in some
  development scenes and use new products in test. Include visible eggs and
  apples in multiples plus partial occlusion. Gather unsupported packages
  with similar shapes as negatives.
- Obtain the photographer's permission and permission to photograph private
  spaces. Remove visible identifying information, people and location
  metadata from working copies where appropriate. Keep originals, private
  permission records and source reference IDs separately. Preview-related
  copies and manifests stay in private project storage.
- Assign session, original and product identifiers at capture. Use a unique
  session per meaningful capture block, and a single original ID for derived
  variants of a shot. Use the same physical unit/group ID if the same
  identifiable package, pack, batch or repeated scene inventory is deliberately
  photographed again. Leave no shared product, scene or session between test
  and development. Reserve every previously inspected diagnostic image as
  diagnostic. Keep a separate collector or custodian for the final set.

## Frozen annotation vocabulary

| ID | Class | Boundary examples |
| ---: | --- | --- |
| 0 | apple | Whole or clearly identifiable apple. Exclude apple flavor text or decorative pictures. |
| 1 | banana | One identifiable fruit per visible instance. Avoid a single box around a whole bunch as a substitute. |
| 2 | bread | Loaf or identifiable bread unit, including its labeled retail package when it obscures the product. |
| 3 | egg | One box per exposed egg. A closed, clearly identifiable retail carton is one visible package unit. |
| 4 | lipstick | Product visibly or clearly labeled as lipstick. Review unlabeled similar tubes. |
| 5 | milk | Identifiable milk packaging or container with reliable evidence. Exclude unrelated white cartons and sunscreen. |
| 6 | moisturizer | Labeled or reliably identifiable moisturizer. Review combination products. |
| 7 | rice | Identifiable unprepared rice or its retail package. Never box an ambiguous dish by assumption. |
| 8 | serum | Clearly supported serum label or corroboration. Defer jars and droppers with uncertain content. |
| 9 | shampoo | Product label or reliable evidence identifying shampoo. Separate conditioner and body wash. |
| 10 | sunscreen | Product label or reliable evidence for sunscreen. Review cosmetic multiples and combination products. |
| 11 | toothbrush | One identifiable brush, including a visibly identifiable individually packaged brush. |

## Bounding boxes and review

1. Confirm orientation and annotate in the rendered upright image. Export
   YOLO rows `class_id center_x center_y width height` normalized to the
   oriented image in the range [0, 1]. Clip boxes to the image. Keep the
   tight visible extent and label recognizable partly occluded objects.
   Reject room-scale, zero-area and multi-class boxes.
2. Box each visible identifiable instance separately, including repeated
   items. For a closed unit with invisible contents, box the single
   identifiable package and log its packaging type. Never estimate count
   from invisible contents. Avoid an outer carton box around a set of already
   individually labeled visible products. If a blob cannot be split
   unambiguously into individual items, send it for review before using the
   image. Record ambiguous groups or excluded examples in audit notes.
3. Review all twelve classes in every photo, especially an image acquired
   from a single-category source. Check small objects and duplicates. A
   negative has a deliberately empty label file and a recorded completeness
   review. An unlabeled photo or one with unresolved supported instances
   does not qualify as a negative.
4. Use a second review for ambiguous classes, mixed scenes, crowded scenes,
   and all test images. Record whose review, the date, any exclusions and
   evidence for difficult decisions outside the photo itself. In the private
   manifest use `annotation_review` to point to the completed review,
   including brand/packaging or counts where appropriate. For indistinguishable
   or merged classes quarantine the image instead of guessing.
5. Keep audience boundaries. The locked test ought to include unfamiliar
   products and settings while retaining the same annotation rules. Keep
   labels and previews with the custodian. Estimate instance counting only
   for visible units, and report grouped and packaged-unit behavior separately.
