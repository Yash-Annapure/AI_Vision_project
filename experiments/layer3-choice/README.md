# Experiment: layer 3 feature choice (suggesting the defect type)

Status: **decided 2026-11-16: DINOv2, pre-selecting per type (result and decision below).**

## Question

Layer 3 suggests a defect's type once layer 1 has outlined it: features of a zoomed crop around the outline, averaged inside it, compared with each type's average of the person's saved examples (nearest prototype, updated on every save). The look (`../layer3-look/README.md`) showed the crop clearly beats the whole photo; the whole photo is dropped (my decision 2026-11-16: "drop the whole photo setup ... cropping is working the best"). Which features, on all 10 products: **WideResNet** (layer 2 already loads it, so no second model in the app; layer 3 still needs its own pass on the crop, since layer 2 reads whole-photo tiles) or **DINOv2**?

## Setup

- **All 10 tuning products, 2,623 defects**, keys (product, photo, region) and types identical to layer 1's results.
- **Describing a defect:** one pass per defect and feature source on the zoomed crop (layer 1's box rule: 1.4 × the outline's longer side, at least 256 px), features averaged inside the outline (`../layer3-look/look3.py`). WideResNet-50 layers 2+3 at 256 px, DINOv2 ViT-S/14 at 448 px (layer 2's input sizes, both a 32 × 32 grid). Cached in `data/layer3_features.pkl` (gitignored).
- **Two outlines:** VisA's own (the decision), and grown by 2 px all round (side check: mean IoU 0.61 with VisA's outline over all 2,623 defects, a bit sloppier than layer 1's outlines after 5 clicks, plain mIoU@5 0.69).
- **The queue (decision setting; my decision 2026-11-16: "yes replace it with the queue, build it"):** the person's work replayed, test-then-train (Gama et al. 2013; online few-shot as in Ren et al., ICLR 2021). Per product, 50 random orders of its defect photos and of the defects on each photo; each defect is suggested the type whose average over everything saved so far is closest, then its true type is saved. Common types collect examples fast, rare ones slowly; a type nobody has saved yet can't be suggested; an earlier defect on the same photo does help, as in the app. Both feature sources get the same orders.
- **Side result:** the look's kinder setting, k = 1, 3, 5, 10 labelled defects of every type already saved (50 draws, no photo on both sides).
- **Unit and ranges:** each defect's share of orders (or draws) suggested right; 95% ranges resample whole photos (paired between the feature sources).
- **Controls:** the same queue with each product's types shuffled (must land near chance, or a suggestion sees its own label), and the type from the outline's area alone, no image (how much of the score size explains).

## Measures

| Measure | Meaning |
|---|---|
| Shown suggestions right, per type (balanced) | Of the suggestions the person sees (the defect's type had a saved example), the share right within each type, averaged over all types of all products (each type counts once); against chance = 1 / the types the app could suggest at that moment (early in the queue few types are saved, so guessing is easier than 1 / all types) |
| Shown suggestions right | Share of shown suggestions that are right; against **always the most-saved type** (the type saved most often so far: what a model that never looks would suggest) |
| First on photo | The same, only for the first defect outlined on each photo (no help from an earlier label on the same photo) |
| No suggestion possible | Share of defects that were the first of their type in the queue |
| The queue over time | Shown suggestions right per window of 10 photos, next to the most-saved type in the same window |
| Reaches 70% (per product) | From which photo on every later window stays at 70% or more (sustained: a lucky early window, when few types compete, doesn't count): when the app could start pre-selecting a type |
| By saved examples of its type, by layer 1 tier, every type | Where it works and where the person will correct it most |
| Seconds per defect | Laptop CPU, one crop pass |

## Decision rule (structure confirmed by me 2026-11-16: "1.yes 2.sure 3.yes"; measured on the queue since "yes replace it with the queue")

1. **A feature source qualifies** if its shown suggestions are right at least 70% of the time per type (balanced), over the whole queue, VisA's outline, all 10 products (the 70% bar, Wickens & Dixon 2007, as for layer 2).
2. **Non-inferiority, as before:** WideResNet wins if it is at most 5 points below DINOv2 (lower end of the 95% range of WideResNet minus DINOv2 above −5); otherwise DINOv2. If neither qualifies, the app shows the sorted type list and pre-selects nothing.
3. **Not part of the choice, an app setting from the same run:** pre-select a type on a product only once its shown suggestions reach 70% sustained (the per-product "reaches 70%"); before that, the sorted list only.

The first version of this rule was measured on "5 labels of every type saved". It was replaced by the queue before any result existed: the run on the old setting was stopped while it was still computing features and wrote nothing.

## Prediction (mine, written before the run, 2026-11-16)

"i think dino crop wins on all 10 products".

## Pre-run review (2026-11-16, my request: "make sure everything is grounded in truth ... not falsly bolstered by anything like leakage")

| Risk | Guard |
|---|---|
| A defect suggested with its own label already saved | The queue suggests before saving; every step asserts that only earlier labels are in the averages; types-shuffled control |
| Side result: a test defect, or another defect from its photo, among the saved examples | Saved photos are removed from the test side in every draw, asserted (`look3.episodes`) |
| Early queue looks easy (few types compete) | Chance and the non-looking baseline are computed per suggestion (1 / types suggestible then; the most-saved type then); "reaches 70%" must be sustained |
| Photo names repeat across products ("000") | Queues run per product; every key and resample uses product + photo; types keyed by product + type (Small Scratches exists on three products) |
| Keys or types off | (product, photo, region) asserted unique, and identical with types to layer 1's results |
| One feature source getting easier orders | Same orders for both (they depend on the defect table only; checked in the self-test); the comparison asserts equal test counts per defect |
| The common type hiding the rare ones | Decision on the balanced share (each type counts once) |
| Ranges too narrow | Defects on one photo resampled together |
| Defect size doing the work, not appearance | Size-only control |
| Same-photo help inflating the score | Reported separately ("first on photo") |

Limits this run can't remove (equal for both feature sources, so the choice stays level; the absolute numbers are a best case):

- **The simulated person always saves the right type.** A real person sometimes accepts a wrong suggestion, which spoils that type's average (Margatina & Aletras 2023 on the limits of simulated annotators); the classmate study measures it.
- **Outlines:** VisA's are cleaner than layer 1's; the grown-outline check covers outlines that are too big, not wrongly shaped ones.
- **The crop was picked on pcb4 and macaroni1,** two of these 10 products (the look), for both feature sources.
- **Queue order is random;** the app's queue puts the most suspicious photos first with a random share (option 5), which may bring common, obvious types earlier.
- **Unseen products:** Fryum and Pipe fryum stay held out for the final test.

## Result (laptop CPU, 2026-11-16)

Full tables in `results.md` (re-run from the feature cache: identical); figures `docs/figures/layer3_choice_queue.png`, `layer3_choice_products.png`, `layer3_choice_types.png`, `layer3_choice_klabels.png`. 10 products, 2,623 defects, 57 types, 50 queue orders per product; keys and types identical to layer 1's results.

| The queue, VisA outline, all 10 products | WideResNet | DINOv2 | Baseline |
|---|---|---|---|
| Shown suggestions right, per type (balanced; bar 70%) | 80% [79, 82] | **87% [86, 89]** | chance 19% |
| Shown suggestions right | 82% [80, 84] | 89% [88, 91] | always the most-saved type 51% |
| Only the first defect on each photo, per type | 79% | 86% | chance 18% |
| Outline grown by 2 px, per type | 80% | 87% | |
| With 1 saved example of its type | 59% | 77% | most-saved type 11% |
| Reaches 70% sustained | 9 of 10 products from photo 1 (pcb1 not sustained) | all 10 from photo 1 | |
| Seconds per defect (laptop CPU) | 0.16 | 0.35 | |

- **Rule outcome: DINOv2.** Both clear the 70% bar; WideResNet minus DINOv2 = −6.8 points [−8.0, −5.0], beyond the 5-point margin.
- **Controls pass:** types shuffled 18% against 18% chance (no sign of leakage); the outline's size alone 45%, far below either feature source.
- **Real use turned out no harder than "k labels of every type" overall** (DINOv2 87% on the queue vs 85% with 5 labels of every type; I expected the queue to be harder): most suggestions come once the type has 10 or more saved examples (2,068 of 2,566 shown suggestions per order). Real use is harder only at the start of each type (1 saved example: DINOv2 77%, WideResNet 59%) and for the 1–6% of a product's defects that are the first of their type (no suggestion possible).
- **Steady over the queue:** DINOv2 88–90% right in every window of 10 photos, against about 50% for the most-saved type; the cold start (no suggestion possible) is 18% in the first 10 photos, 2% in the next 10, then 0.
- **Per product:** DINOv2 higher on all 10 (+2 to +10 points), clearly (range above 0) on 7; on candle (range lopsided by the 2-defect "Other" type), chewing gum and pcb4 the range reaches 0. pcb4 is the weakest product for both (per type 74% / 76%).
- **Weak types (DINOv2):** pcb4 Burnt 50%, Extra 51%, Damage 61%; candle Chunk of Wax Missing and Wax Melded 68%; every other type 71% or more. WideResNet is slightly better on exactly those pcb4 types (Extra 60%, Burnt 56%, Damage 66%).
- **By layer 1 tier:** layer 3 names layer 1's weak types as well as its strong ones (DINOv2 89% weak, 88% strong); PCB Missing 81–98%.
- **Against my prediction** ("dino crop wins on all 10 products"): DINOv2 wins the rule, and is higher on every product; clearly so on 7 of 10.
- **Decision (mine, 2026-11-16): DINOv2, pre-select per type.** "confirm dino, pre-select per type": instead of rule step 3's per-product switch, the app pre-selects a type only while that type's own suggestions have been right at least 70% of the time; otherwise the sorted list only (because a few types, such as pcb4 Burnt and Extra, are wrong about half the time on products that clear the bar overall).

## How to run (laptop)

`python ../layer1-head-to-head/run.py fetch` once (already done on the laptop), then run `layer3_choice.ipynb` (about 20–30 minutes on a laptop CPU the first time; seconds once the features are cached). Writes `results.md`, `queue_*.csv`, `klabels_*.csv`, `timing.csv` and `docs/figures/layer3_choice_*.png`.
