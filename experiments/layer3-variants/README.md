# Experiment: layer 3 variants and the "maybe a new type?" flag (offline)

Status: **built and self-tested; rule and prediction to confirm before the run.**

## Question

Layer 3 is decided (DINOv2 on a zoomed crop, closest type average, `../layer3-choice/README.md`). From the research of 2026-11-26 (`report_notes.md`), my decision: "do 1 and 2, test 3 offline".

1. **Test 3:** can a free change to how the type is picked beat the current average (weak types: pcb4 Burnt 50%, Extra 51%, Damage 61%)?
2. **The flag (item 1):** can "far from every saved type" catch a defect whose type nobody has saved yet, without flagging known types often? Without it, such a defect gets a wrong suggestion, possibly pre-selected (found 2026-11-26).

## Setup

- **Data:** the cached DINOv2 features of all 2,623 defects (VisA outline) from the decided run (`data/layer3_features.pkl`); no model runs, minutes on the laptop.
- **The same replayed work queue:** 50 orders per product, the same random draws as the decided run, so `mean` must reproduce its numbers (checked).
- **Variants:** `mean` (the app now: each type's average of saved examples); `centered` (SimpleShot, Wang et al. 2019: subtract the mean of everything saved so far on the product, normalise again, then the closest average); `nearest` (the single closest saved example).
- **The flag:** the closeness of a defect to its suggested type; threshold = the closeness below which at most 5 in 100 suggestions of saved types fall, set on five products (candle, cashew, macaroni1, pcb1, pcb3) and checked on the other five (capsules, chewing gum, macaroni2, pcb2, pcb4).
- **Keys:** every table keyed by (product, photo, region); the comparison refuses to run unless every variant saw exactly the same suggestions.

## Measures

| Measure | Meaning |
|---|---|
| Shown suggestions right, per type (balanced) | As in the decided run: share right within each type, averaged over all types of all products |
| Difference to `mean` | Paired, 95% range resampling whole photos |
| Weak types | pcb4 Burnt, Extra, Damage; candle Chunk of Wax Missing, Wax Melded |
| Flag: caught | Share of first-of-type defects (another type was suggested) flagged "maybe a new type?" |
| Flag: false | Share of suggestions of saved types flagged |

## Decision rule (proposed by Claude, to confirm)

1. **Variant:** adopt `centered` or `nearest` only if its balanced share is clearly above `mean`'s (lower end of the paired 95% range above 0); if both are, the larger gain; otherwise keep `mean` (the simplest).
2. **Flag:** measured with the adopted variant. It goes into the app if, on the five check products, it catches at least half of the first-of-type defects while flagging at most 1 in 10 suggestions of saved types; the app's threshold is then set the same way on all 10 products. Otherwise no flag, and the gap goes into the report as a limitation.

## Prediction (mine, before the run)

To fill in.

## How to run (laptop)

`python variants.py` (self-test), then `layer3_variants.ipynb` (needs `data/layer3_features.pkl` from the decided run).
