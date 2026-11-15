# Experiment: layer 2 -> layer 1 handover v2

Status: **built; smoke test and review before the prediction and rule are written; then the data-lab run.**

## Why a v2

v1 (`../layer2-handover/`) tested only layer 1's weakest cases and failed the 70% bar (offered outlines 7% / 4% near-correct). Three causes: one click rarely gives a ready outline there (even a perfect click: 25%), layer 2's spot was on or next to the defect only ~40% of the time, and the offer rule didn't filter (the click sits at the hottest point, so the outline sits in the hot core by construction). My request (2026-11-15): test easy defects too, never repeat the label-matching mistake, and use what we learned to raise the numbers.

## Question

With a better prompt and an offer rule based on independent evidence, does the handover reach the 70% bar, and on which kinds of defects does it hand over ready outlines?

## Setup

- **All 10 tuning products**, all defect types; results by layer 1's tier for that type (layer 1 coverage map, tolerant mIoU@5: strong 0.90 or more, middle 0.75–0.90, weak under 0.75, rare type = fewer than 15 defects).
- **Layer 2:** PatchCore tiled only (my choice: the two variants tied in v1, the tie rule picks the lighter one, and it keeps the run short), same rules as the look; checked against the look's scores on its three products.
- **Spots:** as v1, up to 10 peaks per flagged photo, at least 64 px apart.
- **Two prompts, on the same spots:**
  - *click* (v1): one click at the spot, grow window with the growth cap, smallest of SAM's 3 masks;
  - *box + points* (new): a box around the spot's hot region (it sets the zoom window like the app's box tool), a positive point at the spot, two negative points at the coldest places of a ring just outside the hot region; of SAM's 3 masks, the one that best isolates the hot area (CLIP-SAM cascaded prompts; ClipSAM: box + points together; SAA-style mask selection; sources in `report_notes.md`).
- **Offer evidence, independent of where the click sits:** SAM's predicted IoU, SAM's stability score, and anomaly contrast (mean anomaly inside the outline divided by the mean in a ring around it). The old hot-core rule is kept for comparison.
- **No tuning on the test photos:** each product's photos alternate between a calibration half and a test half. For each prompt, the signal and cut-off are chosen on the calibration half (at least 70% near-correct, as many near-correct offers as possible, at least 20 offers: selective prediction) and judged once on the test half.
- **Keys:** every table keyed by (product, photo, region) or (product, photo, prompt, spot); the summary refuses to run if a key repeats (photo names repeat across products: the v1 lesson).

## Measures (test half)

| Measure | Meaning |
|---|---|
| Offered outlines that are near-correct | Of everything offered, how much was right (the trust number, against the 70% bar) |
| Defects handed a near-correct outline | Share of defects the person gets a near-correct outline for before any click, overall and by tier |
| Perfect click | Layer 1 from the ideal click, by tier: the best one click can do |
| False offers per good photo | Outlines offered on good photos |
| Old rule | v1's hot-core rule on the same outlines, for comparison |

Near-correct = tolerant IoU 0.75 or more (1 px of edge forgiven).

## Decision rule (confirmed by me 2026-11-15, before the run: "yes confirm the rule")

1. **Offered outlines go into the app** if, for the chosen prompt, at least 70% of its offered outlines on the test half are near-correct (the same bar as before). Otherwise glow only.
2. **Prompt (non-inferiority, as in v1):** the simpler *click* wins if its share of test defects handed a near-correct outline is at most 5 points below *box + points* (lower end of the 95% range of the paired difference); otherwise *box + points*. Both must meet step 1.
3. The tier table shows where it helps; it is not part of the decision (the app doesn't know a defect's type when it offers an outline).

## Prediction (mine, written before the run, 2026-11-15)

1. **Does the chosen offer rule reach 70% on the test half?** "yes i think it will hold that threshold".
2. **Box + points vs click:** "i think box+points wins".
3. **Which tier benefits most:** "layer 1 will benifit the most with detections" (no tier named).

## How to run (data lab)

`git pull`, open `layer2_handover2.ipynb` with the *Python (ai-vision)* kernel, run all cells (good photos for 7 more products download once, about 10 minutes; the run takes about 1–1.5 hours). Push `results.md`, the three CSVs and `docs/figures/layer2_handover2_*.png`.

## Result

_Filled in after the run._
