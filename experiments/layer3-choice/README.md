# Experiment: layer 3 feature choice (suggesting the defect type)

Status: **built and smoke-tested on the laptop (untrained weights, one product); rule to confirm before the run.**

## Question

Layer 3 suggests a defect's type once layer 1 has outlined it: features of a zoomed crop around the outline, averaged inside it, compared with each type's average of the person's saved examples (nearest prototype, updated on every save). The look (`../layer3-look/README.md`) showed the crop clearly beats the whole photo; the whole photo is dropped (my decision 2026-11-16: "drop the whole photo setup ... cropping is working the best"). Which features, on all 10 products: **WideResNet** (layer 2 computes it anyway, so free in the app) or **DINOv2**?

## Setup

- **All 10 tuning products, 2,623 defects**, keys (product, photo, region) and types identical to layer 1's results.
- **Describing a defect:** one pass per defect and feature source on the zoomed crop (layer 1's box rule: 1.4 × the outline's longer side, at least 256 px), features averaged inside the outline (`../layer3-look/look3.py`). WideResNet-50 layers 2+3 at 256 px, DINOv2 ViT-S/14 at 448 px (layer 2's input sizes, both a 32 × 32 grid).
- **Two outlines:** VisA's own (the decision), and grown by 2 px all round (side check: mean IoU 0.61 with VisA's outline over all 2,623 defects, a bit sloppier than layer 1's outlines after 5 clicks, plain mIoU@5 0.69).
- **Simulated labelling:** per product, 50 draws of a person who saved **k = 1, 3, 5, 10** labelled defects of each type, from k different photos; every defect on the other photos gets the closest type average (cosine). No photo on both sides; both feature sources get the same draws. A type needs more than k photos (at k = 10, 7 rare types drop out; at k ≤ 5 only candle "Other", 1 photo).
- **Unit and ranges:** each defect's share of draws suggested right; 95% ranges resample whole photos (paired between the feature sources).
- **Controls (added in the pre-run review):** the same pipeline with each product's types shuffled (must land at chance, or a test defect is among the saved ones), and the type from the outline's area alone, no image (how much of the score size explains). Every draw also asserts that no photo is on both sides.

## Pre-run review (2026-11-16, my request: "make sure everything is grounded in truth ... not falsly bolstered by anything like leakage")

Checked, and how each is guarded:

| Risk | Guard |
|---|---|
| A test defect, or another defect from its photo, among the saved examples | Saved photos are removed from the test side in every draw; now asserted in every draw (`look3.episodes`); types-shuffled control |
| Photo names repeat across products ("000") | Draws run per product; every key and resample uses product + photo; types keyed by product + type (Small Scratches exists on three products) |
| Keys or types off | (product, photo, region) asserted unique, and identical with types to layer 1's results |
| One feature source getting easier draws | Same draws for both (fixed seed, same defect table, asserted); the comparison asserts equal test counts per defect |
| The common type hiding the rare ones | Decision on the balanced share (each type counts once), shown with chance; plain share shown with "always the most common type" per product |
| Ranges too narrow | Defects on one photo resampled together |
| Defect size doing the work, not appearance | Size-only control |

Limits this run can't remove (they apply to both feature sources equally, so the choice stays level; the absolute numbers are a best case):

- **Outlines:** VisA's are cleaner than layer 1's; the grown-outline check covers outlines that are too big, not wrongly shaped ones. Real layer 1 outlines come with the app and the classmate study.
- **The crop was picked on pcb4 and macaroni1,** two of these 10 products (the look). It was picked for both feature sources, so it can't favour one.
- **"k labels of every type"** is kinder than real use, where rare types get labels slowly and a type nobody has saved yet can't be suggested at all.
- **The ranges cover which defects are tested, not which photos were available to save from** (the draws are averaged out).
- **Unseen products:** Fryum and Pipe fryum stay held out for the final test.

## Measures

| Measure | Meaning |
|---|---|
| Right type per type (balanced) | Share suggested right within each type, averaged over all types of all products (each type counts once, so common types can't hide rare ones); against chance (1 / number of types) |
| Right type | Share of defects whose first suggestion is their true type; against **always the most common type** (what a model that never looks scores: 57–63% on six products, 27–41% on chewing gum, cashew, capsules, pcb2) |
| By product, by layer 1 tier, every type | Where it works and where the person will correct it most |
| Learning curve | Right type (balanced) at 1, 3, 5, 10 saved labels per type: how many labels before the app can pre-select a type |
| Seconds per defect | Laptop CPU, one crop pass |

## Decision rule (proposed by Claude, confirmed by me 2026-11-16 before the run: "1.yes 2.sure 3.yes")

1. **A feature source qualifies** if its right type per type (balanced) is at least 70% at **5 saved labels per type**, VisA's outline, all 10 products (the 70% bar, Wickens & Dixon 2007, as for layer 2).
2. **Non-inferiority, as before:** WideResNet wins if it is at most 5 points below DINOv2 (lower end of the 95% range of WideResNet minus DINOv2 above −5); otherwise DINOv2. If neither qualifies, the app shows the sorted type list and pre-selects nothing.
3. **Not part of the choice, an app setting from the same run:** pre-select a type only on products where the chosen features clear 70% (per product table); elsewhere show the sorted list only.

## Prediction (mine, written before the run, 2026-11-16)

"i think dino crop wins on all 10 products".

## How to run (laptop)

`python ../layer1-head-to-head/run.py fetch` once (already done on the laptop), then run `layer3_choice.ipynb` (about 20–30 minutes on a laptop CPU). Writes `results.md`, `defects.csv`, `confusion.csv`, `timing.csv`, `scores.csv` and `docs/figures/layer3_choice_*.png`.
