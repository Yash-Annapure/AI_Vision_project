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

## Result (data lab, 2026-11-15)

Full tables in `results.md` (regenerated from the CSVs on the laptop: identical, keys unique); figures `docs/figures/layer2_choice_products.png`, `layer2_choice_tiers.png`. 10 products, 2,623 defects, 1,500 photos per variant.

| All 10 products | PatchCore tiled | AnomalyDINO tiled |
|---|---|---|
| Photos handled correctly (balanced; bar 70%) | 82% | 84% |
| Defects caught | 76% [74, 78] | 78% [76, 79] |
| Good photos flagged (budget 5%) | 10% [7, 12] | 7% [5, 9] |
| Highlighted area on flagged photos | 5.5% | 8.7% |
| Flagged, nothing highlighted | 6 photos | 0 |
| Seconds per photo (GPU) | 0.03 | 0.13 |
| Caught by layer 1 tier: strong / middle / weak / rare | 80 / 77 / 69 / 74% | 82 / 87 / 65 / 61% |

- **Rule outcome: PatchCore tiled.** Both meet the 70% bar; defects caught, PatchCore minus AnomalyDINO = −1.6 points [−4.7, +1.4]: the lower end stays inside the 5-point margin (just: −4.7), so the lighter model wins.
- **The two fail on different products:** capsules AnomalyDINO 81% vs PatchCore 44% caught; macaroni2 PatchCore 47% vs AnomalyDINO 15% (AnomalyDINO flags only 10% of macaroni2's defect photos). Also AnomalyDINO better on chewing gum and pcb3/pcb4, PatchCore on cashew.
- **By tier:** AnomalyDINO clearly better on middle types (87% vs 77%); PatchCore better on weak (69% vs 65%) and rare types (74% vs 61%); strong about equal.
- **Still open:** neither keeps the 5% false-alarm budget with 50 threshold photos (10% and 7%).
- **Decision (mine, 2026-11-15): PatchCore tiled.** My reason: "its lighter and faster, we can try and see if we can DINO in the next layer" (DINOv2 as a candidate for layer 3).
- **Against my prediction:** (1) "dino wins": AnomalyDINO caught 1.6 points more, but within the margin, so the rule picks PatchCore; (2) "both clear 70%": right (82%, 84%); (3) "dino will catch the mid to hard tiers the most": right for middle (its best tier, 87%), not for weak (65%, its lowest, below PatchCore's 69%).
