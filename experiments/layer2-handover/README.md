# Experiment: layer 2 -> layer 1 handover

Status: **built and smoke-tested on the laptop; plan written, prediction and rule to confirm before the data-lab run.**

## Question

When layer 2 hands its hottest spot to layer 1 as the first click, how often is the person handed a near-correct outline before clicking anything, and does one simple rule tell good outlines from bad ones?

## The design (decided 2026-11-13)

Each layer does one job, and the help goes one way only:

1. **Layer 2 finds:** flags the photo and marks its hottest spots.
2. **Layer 1 draws:** an outline from each spot.
3. **The person decides:** accept / adjust (clicks to layer 1) / reject.

An outline is **offered** only if it sits on the hot spot; otherwise the person sees just the glow. No loop back from layer 1 to layer 2 (two layers checking each other can agree on the same mistake).

## Setup

- **Products and photos:** the look's three (pcb4 "Missing", macaroni1 and chewinggum "Small Cracks": layer 1's weak cases), the same good photos (200 memory / 50 thresholds / 50 check) and all defect photos.
- **Layer 2:** the look's two best variants, PatchCore tiled and AnomalyDINO tiled (`../layer2-look/look2.py`), same thresholds. The notebook first checks that they reproduce the look's scores.
- **Spots:** on a flagged photo, up to 3 local peaks of the glow above the pixel threshold, at least 64 px apart.
- **Layer 1:** SAM 2.1 tiny's first outline from the spot: grow window 256 → 512 → whole photo (the growth cap), smallest of the 3 masks (`../layer1-zoom/README.md`).
- **Offer rule ("sits on the hot spot"):** at least half of the outline lies where the glow is at least half as hot as at the spot.
- **Reference:** layer 1's first outline from a perfect click (the defect's deepest point), same window rule.

## Measures

| Measure | Meaning |
|---|---|
| Defects with a near-correct offered outline | The person is handed an outline of this defect with tolerant IoU 0.75 or more (1 px of edge forgiven) before any click; also for the weak type |
| Perfect click: near-correct first outline | The same from the ideal click: the best start layer 2 could hand over |
| Offered outlines that are near-correct | Of everything offered, how much was right: the trust number |
| Near-correct outlines that were offered | How many good outlines the rule lets through |
| Spot inside a defect | Layer 2 points at the right place at all |
| Offers per good photo | False offers |
| Layer 1 passes per flagged photo | Cost (about 1.6 s per pass on a laptop CPU) |

## Proposed rule (to confirm before the run)

1. **The offer rule goes into the app** if, for the chosen variant, at least 70% of offered outlines are near-correct (below about 70% an aid does more harm than good: Wickens & Dixon 2007, the same bar as layer 2's success rule). Otherwise the app offers no outline (glow only) until the rule is improved.
2. **Layer 2's variant:** the one that hands over a near-correct outline for more weak-type defects, as long as it meets step 1; if the two are within each other's 95% range, the lighter and faster one (PatchCore tiled).

## Prediction (mine)

_To be written before the run._

## Not included

The look's open issues stay open for now: the false-alarm budget isn't kept with 50 threshold photos (more good photos or a steadier photo score), and the glow is too wide to show on its own (the offered outline replaces it when the rule passes). Three products only: a check of the design on layer 1's weak cases, not the full layer 2 evaluation.

## How to run (data lab)

`git pull`, open `layer2_handover.ipynb` with the *Python (ai-vision)* kernel, run all cells (about 20–40 minutes; the good photos are already there from the look). Push `results.md`, the three CSVs and `docs/figures/layer2_handover_*.png`.

## Result

_Filled in after the run._
