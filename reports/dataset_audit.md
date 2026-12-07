# KostMate Phase 1 dataset audit

Audited 0 of 5 candidate sources. Image, annotation, and duplicate measurements are unavailable.

| Dataset | Status | Images | Valid boxes | Access result |
|---|---|---:|---:|---|
| supermarket_items | not_acquired | — | — | Universe curl (56) and API ProxyError (CONNECT HTTP 403) |
| grocery_items | not_acquired | — | — | Universe curl (56) and API ProxyError (CONNECT HTTP 403) |
| skincare_detection | not_acquired | — | — | Universe curl (56) and API ProxyError (CONNECT HTTP 403) |
| cosmetic_products | not_acquired | — | — | Universe curl (56) and API ProxyError (CONNECT HTTP 403) |
| personal_care | not_acquired | — | — | Universe curl (56) and API ProxyError (CONNECT HTTP 403) |

## Interpretation

The summary CSV records source URLs, license and version evidence, split counts and annotation counts. A blank field is unavailable. Unique files are counted by SHA-256. Annotated images have at least one structurally valid box. Instances include valid boxes paired to unreadable files, which are flagged.

Near matches use 64-bit difference hashes (including horizontal flips), Hamming distance ≤ 5, and connected components across all available sources. Review near matches and probable augmentation lineages manually. Crops, rotations and other strong edits can evade detection. Check each group for split leakage before any future split.

The box-size CSV uses normalized width, height and area. Per-class counts use the exact published class ID.

Structural validation does not establish semantic accuracy, label completeness, or license. Use the sample index and manual-review protocol to verify labels, omissions and domain fit. Class mappings remain pending per raw class until a reviewer records a decision. Empty labels may be intentional.

See [feasibility and source alternatives](feasibility_recommendation.md) and [the review protocol](../docs/manual_review.md).
