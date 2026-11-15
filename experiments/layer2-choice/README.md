# Experiment: layer 2 model choice (pointing)

Status: **built and smoke-tested on the laptop; rule and prediction to confirm before the data-lab run.**

## Question

Layer 2's job is decided: it **points** (flags the photo, glows where something looks off, shows the golden sample) and the person outlines with layer 1; no automatically offered outlines (`../layer2-handover2/README.md`, decided 2026-11-15). Which model does that job better on all 10 products: PatchCore tiled or AnomalyDINO tiled?

## Setup

- **All 10 tuning products**, both variants exactly as in the look (`../layer2-look/look2.py`): 200 good photos for the memory, 50 for the thresholds (pixel: MVTec AD 2 rule; image: false-alarm budget 5 per 100), 50 to check, and every defect photo. The notebook first checks both variants reproduce the look's scores on its three products.
- **Person-view measures** (as in the look): a photo is flagged by the image threshold; only flagged photos show highlights; a defect is **caught** if its photo is flagged and a highlight touches it.
- **By layer 1 tier:** each defect's type gets its tier from layer 1's coverage map (strong / middle / weak / rare type).
- **Keys:** every table keyed by (product, photo, region, variant); the summary refuses to run on duplicates.

## Measures

| Measure | Meaning |
|---|---|
| Photos handled correctly (balanced) | Mean of "defect photo flagged and a defect caught" and "good photo not flagged": the 7-of-10 bar |
| Defects caught | Share of defects the person is pointed at (flagged and touched); also by layer 1 tier |
| Good photos flagged | False alarms (the budget promised about 5%; the look showed it isn't kept with 50 threshold photos: reported, not part of the decision) |
| Highlighted area | Share of a flagged photo lit up (clutter) |
| Seconds per photo | GPU, relative only |

## Decision rule (confirmed by me 2026-11-15, before the run: "confirm the rule")

1. **A variant qualifies** if it handles at least 70% of photos correctly (balanced): layer 2's success bar (Wickens & Dixon 2007).
2. **Non-inferiority, as before:** PatchCore tiled wins if its share of defects caught is at most 5 points below AnomalyDINO tiled's (lower end of the 95% range of the paired difference on the same defects, resampling whole photos); otherwise AnomalyDINO tiled. If neither qualifies, layer 2 isn't worth having yet.

## Prediction (mine, written before the run, 2026-11-15)

1. **Which variant wins:** "dino wins".
2. **Both clear 70% on all 10 products:** "both clear 70%".
3. **Tier caught most:** "considering dino's performance it will catcth the mid to hard tiers the most".

## How to run (data lab)

`git pull`, open `layer2_choice.ipynb` with the *Python (ai-vision)* kernel, run all cells (about 20–40 minutes; the good photos are already there from handover v2). Push `results.md`, the three CSVs and `docs/figures/layer2_choice_*.png`.

## Result

_Filled in after the run._
