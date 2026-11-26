# Experiment: layer 3 variants and the "maybe a new type?" flag (offline)

Status: **decided 2026-11-26: keep the type average; the "maybe a new type?" flag is on in the app (threshold 0.659).**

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

## Decision rule (proposed by Claude, confirmed by me 2026-11-26 before the run: "confirm the rule")

1. **Variant:** adopt `centered` or `nearest` only if its balanced share is clearly above `mean`'s (lower end of the paired 95% range above 0); if both are, the larger gain; otherwise keep `mean` (the simplest).
2. **Flag:** measured with the adopted variant. It goes into the app if, on the five check products, it catches at least half of the first-of-type defects while flagging at most 1 in 10 suggestions of saved types; the app's threshold is then set the same way on all 10 products. Otherwise no flag, and the gap goes into the report as a limitation.

## Prediction (mine, before the run, 2026-11-26)

"i think centered wins by 2%".

## Result (laptop, 2026-11-26)

Full tables in `results.md`; figures `docs/figures/layer3_variants.png`, `layer3_variants_flag.png`. `mean` reproduces the decided run exactly (87.28%). The run took 75 s.

| All 10 products | mean (now) | centered | nearest |
|---|---|---|---|
| Shown suggestions right, per type | **87.3%** | 86.9% | 84.8% |
| Difference to mean (95% range) | | −0.4 [−0.9, +0.1] | −2.5 [−3.5, −1.1] |
| Shown suggestions right (overall) | 89.4% | 84.3% | 91.1% |
| Flag on the check products: new types caught / saved types flagged | **58% / 4%** | 26% / 3% | 72% / 4% |

- **Rule outcome: keep mean; the flag goes into the app.** Neither variant is clearly better per type. The flag (with mean) catches 58% of first-of-type defects on the check products (bar 50%) while flagging 4% of suggestions of saved types (at most 10%); the app's threshold, set the same way on all 10 products, is a closeness of 0.659.
- **Centered** helps pcb4 Burnt (60% vs 50%, 9 defects) but costs 5 points overall, because it pulls suggestions away from the common types.
- **Nearest** is the opposite trade: better on common types (91.1% overall), worse on rare ones (per type −2.5); its closeness also separates new types better (72% caught). Combining "pick by mean, flag by nearest" was not tested (an idea after seeing the results: future work).
- **Against my prediction** ("centered wins by 2%"): centered is 0.4 points lower per type, within noise, and 5 points lower overall.
- **Decision (mine, 2026-11-26):** "yes keep the type avg and switch the flag on". The app uses the threshold set on all 10 products (`app/backend/ai.py`, NEW_TYPE_SIM = 0.659).

## How to run (laptop)

`python variants.py` (self-test), then `layer3_variants.ipynb` (needs `data/layer3_features.pkl` from the decided run).
