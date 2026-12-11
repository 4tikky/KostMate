# Additional public data candidates

Source review on 2026-12-10 used documentation and repository metadata. No
images or annotation archives were downloaded for this review. Source URLs can
be opened in Colab if Cloud egress blocks them. Totals below describe the
upstream releases where a documented count was available. The selected target
histograms, per-image rights, and overlap with V1 remain to be measured.

| Candidate and owner | Version and format | Count and class distribution | Rights and attribution | Photographs and overlap |
| --- | --- | --- | --- | --- |
| [MS COCO](https://cocodataset.org/#download), COCO Consortium and credited photographers | 2017 `instances_train2017.json` / `instances_val2017.json`. COCO box and instance segmentation JSON. Apple, banana and toothbrush confirmed in the published mapping. | 118,287 training and 5,000 validation images in the release. Counts for the three classes and the subset meeting rights and original-image criteria are pending. | Use [COCO terms](https://cocodataset.org/#termsofuse) for annotations and each image's license ID, author and link for images. The code license does not apply to the images. Archive author and license evidence under each accepted image ID. The COCO web origin was blocked in Cloud. The [official API README](https://github.com/cocodataset/cocoapi) and [published reader configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml) were reachable. | Start with actual scene photographs in the image release. Review crops, stylized images, and bounding boxes. Flickr originals can be reused by other projects. Compare originals across all V1 and custom splits. |
| [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html), Google/Open Images authors and individual photographers | V7 object detection boxes are CSV with class MIDs and normalized corners. Start with candidate lookups for apple, banana, bread, egg, milk packaging and toothbrush in the official boxable label table. Include only exact semantics confirmed in sample images. | V7 per-target boxable class names, image totals for the bounding-box task, and class counts are pending an official metadata check. Do not use classification-only counts as detection coverage. | Publisher describes CC BY terms for annotations and per-image licenses for photographs. Confirm the applicable versions and each image's rights and attribution in the [official download documentation](https://storage.googleapis.com/openimages/web/download_v7.html). The Google Storage host returned proxy 403 here. The [publisher repository](https://github.com/openimages/dataset) was reachable and points to the official metadata. | Seek original indoor photos with varied object scale. Group by source photo ID, inspect group-of flags and check for COCO, Flickr, V1 and diagnostic-image overlap. Treat the presence of target boxes as incomplete until visually reviewed. |
| [SKU-110K](https://github.com/eg4000/SKU110K_CVPR19), Goldman, Herzig, Eisenschtat, Goldberger and Hassner | CVPR 2019, official fixed archive. Generic product boxes in dense retail shelves, with no reliable KostMate product-class mapping. | Release totals and box counts need the paper/archive metadata before using them. No per-KostMate-class distribution exists in the generic boxes. | The [owner README](https://github.com/eg4000/SKU110K_CVPR19#dataset) restricts dataset use to the recipient and academic/non-commercial purposes. Do not include in a distributable V2. Obtain compatible rights before any use beyond the stated scope. | Shelf photos can inform a diagnostic protocol for dense scenes. Training use would require rights and exhaustive manual relabeling. Compare visually against V1 supermarket and refrigerator photos if ever considered. |
| [Freiburg Groceries](https://github.com/PhilJd/freiburg_groceries_dataset), Freiburg authors and contributors | 2016 research release. Image-level grocery classification on 256×256 RGB images. Look for milk, rice and bread only after verifying the actual categories and permitted use. | Owner README reports 5,000 images and 25 classes. Per-target class counts, original photo availability and box distributions are pending. It supplies no usable object-box count in the reviewed README. | Dataset licensing and photo attribution were unverified. Exclude from acquisition until documented. A checkout of the classifier code does not establish photo rights. | Potential packaging reference after verification. Small class crops or staging backgrounds may amplify the V1 bias. Match photos against V1 before considering any hand annotation. |

## Recommended acquisition order

1. Start with a narrow COCO 2017 subset for independent apple, banana and
   toothbrush sources. Download the official annotation file in Colab after
   checking its terms and archive provenance. The notebook can turn the JSON
   into image references and draft boxes after you specify approved
   `license_id` values. The draft subset is deliberately small. Verify
   individual source attribution, obtain only selected image bytes, and
   review the entire scene for all twelve classes before staging.
2. Use Open Images only after confirming the official MID, version, box
   flags, targeted coverage, source photo ID and rights in Colab. Use the
   [official download tools](https://github.com/openimages/dataset) for the
   chosen image IDs and preserve original photos and annotations. Convert
   reviewed boxes to the frozen YOLO IDs. Retain source annotations and
   conversion review beside the private intake manifest.
3. Collect eggs, milk packages, rice, bread, moisturizer, serum, shampoo,
   sunscreen and lipstick locally if no suitable licensed originals pass
   review. Screenshot, cutout, catalogue, and image-level-only sources need
   special scrutiny and do not count as independent real-world evaluation.
   Public source images never enter the locked independent test set.

When a release cannot be inspected, keep its class counts and rights pending.
Track downloaded versus accepted counts per signed-off license and class in
the private release folder. An accessible download URL does not establish
reuse permission.

For the current verified Universe versions, source counts and the automated
approval workflow, see the [Phase 8B.1 acquisition inventory](public_acquisition.md).
