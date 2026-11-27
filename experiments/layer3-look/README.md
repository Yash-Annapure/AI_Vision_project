# Look: can a defect's type be told from its outline? (layer 3)

Status: **run on the laptop (CPU), 2026-11-16; result below.** A hands-on look before layer 3's experiment, not the decision.

## Question

Layer 3's approach is decided (2026-11-16, `docs/layer2_limitations.md`): once layer 1 has outlined a defect, suggest its type by comparing the features inside the outline with each type's average of the saved examples (nearest prototype), updated on every save. Before building the experiment: do the types separate at all, which feature source (WideResNet, already loaded by layer 2, or DINOv2), and does reading a zoomed crop beat reading the whole photo?

## Setup

- **Products:** pcb4 (7 types, including layer 1's weakest, Missing) and macaroni1 (6 types, including small scratches vs small cracks). VisA's own outlines.
- **Describing a defect:** the feature model runs on the whole photo, or on a zoomed square crop around the outline (layer 1's box rule: 1.4 × the outline's longer side, at least 256 px); the features are averaged inside the outline, each cell weighted by how much of it the outline covers. Both feature sources at layer 2's input sizes (WideResNet-50 layers 2+3 at 256 px, DINOv2 ViT-S/14 at 448 px; both a 32 × 32 grid), via `../layer2-look/look2.py`.
- **Suggesting:** 50 draws, each a person who saved 5 labelled defects per type from 5 different photos; every defect on the other photos gets the closest type average (cosine). No photo on both sides; all variants share the same draws. Types on fewer than 6 photos are left out.
- **Keys:** (product, photo, region), unique, and identical (with types) to layer 1's results.
- **Measures:** right type (first suggestion) against **always the most common type**; right type per type (balanced) against chance (1 / types).

## How to run

`python ../layer1-head-to-head/run.py fetch` once (defect photos, about 200 MB kept), then run `layer3_look.ipynb` (a few minutes on a laptop CPU). Writes `results.md`, `regions.csv`, `predictions.csv` and `docs/figures/layer3_look_*.png`.

## Result (laptop CPU, 2026-11-16)

Full table in `results.md`; figures `docs/figures/layer3_look_map.png` (do the types form groups), `layer3_look_accuracy.png`, `layer3_look_confusion.png`. 760 defects; keys and types identical to layer 1's results. Mean of 50 draws, [ ] = middle 95% of the draws.

| 5 saved labels per type | pcb4 right type | pcb4 balanced | macaroni1 right type | macaroni1 balanced |
|---|---|---|---|---|
| Always the most common type / chance per type | 56% | 14% | 57% | 17% |
| WideResNet, whole photo | 73% [63, 83] | 48% [36, 60] | 38% [26, 48] | 52% [44, 60] |
| WideResNet, crop | 83% [75, 90] | 74% [66, 82] | 70% [54, 84] | 79% [73, 87] |
| DINOv2, whole photo | 80% [69, 87] | 65% [57, 74] | 69% [58, 78] | 78% [71, 84] |
| **DINOv2, crop** | **88% [82, 91]** | **74% [66, 81]** | **90% [85, 94]** | **91% [87, 95]** |

- **Crop beats whole photo, clearly, for both feature sources on both products** (balanced +9 to +27 points): the zoomed window around the outline is what makes the type visible, as with layer 1's zoom. WideResNet on the whole photo is worse than always guessing the most common type on macaroni1 (38% vs 57%).
- **DINOv2 on the crop is the best variant:** it clears the 70% line on both measures on both products. WideResNet on the crop ties on pcb4 (balanced 74%) but trails on macaroni1 (79% vs 91%; right type 70%, barely above the baseline in its worst draws).
- **Mix-ups:** pcb4 Extra (41%) and Damage (55%) are the weak types, confused with Wrong Place and Burnt; **Missing, layer 1's weakest type to outline, is named right 93% of the time.** macaroni1 Small Cracks 80% (taken for chips and scratches), Similar Colour Spot 79% (taken for scratches).
- **Time (laptop CPU, whole photo and crop together):** WideResNet 0.18–0.20 s per defect, DINOv2 0.40–0.44 s; the app needs only the crop pass, once per saved outline.
- **Limits of the look:** two products, VisA's own outlines, 5 saved labels per type only; the confusion figure shows the best variant, picked after looking; pcb4 Burnt has 3 test defects per draw.
