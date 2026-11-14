# Experiment: layer 2 -> layer 1 handover

Status: **built, reviewed and smoke-tested on the laptop; plan written, prediction and rule to confirm before the data-lab run.**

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
- **Spots:** on a flagged photo, up to 10 local peaks of the glow above the pixel threshold, at least 64 px apart. (First planned as 3; the review found that 34% of chewing gum's, 63% of macaroni1's and 72% of pcb4's defects sit on photos with more than 3 defects, so 3 would have undercounted the handover. Clutter is reported as offers per flagged defect photo.)
- **Layer 1:** SAM 2.1 tiny's first outline from the spot: grow window 256 → 512 → whole photo (the growth cap), smallest of the 3 masks (`../layer1-zoom/README.md`).
- **Offer rule ("sits on the hot spot"):** at least half of the outline lies in the spot's hot core: the pixels at least halfway from the good-photo level (the pixel threshold) up to the spot's peak. Measured from the good-photo level, not from zero, because anomaly maps never go down to zero (from zero, "half the peak" would cover most of the photo and the rule would pass almost anything; found in the review). Both halves are fixed before the run, not tuned.
- **Reference:** layer 1's first outline from a perfect click (the defect's deepest point), same window rule.

## Measures

| Measure | Meaning |
|---|---|
| Defects with a near-correct offered outline | The person is handed an outline of this defect with tolerant IoU 0.75 or more (1 px of edge forgiven) before any click; also for the weak type |
| Defect photos with a near-correct offered outline | The same per photo: at least one offered outline on the photo is near-correct |
| Offers per flagged defect photo | How many outlines a flagged photo shows (clutter) |
| Perfect click: near-correct first outline | The same from the ideal click: the best start layer 2 could hand over. It needs no flag (the person clicks), while the handover needs layer 2 to flag the photo and place a spot, so the gap is everything starting from layer 2 costs |
| Offered outlines that are near-correct | Of everything offered, how much was right: the trust number |
| Near-correct outlines that were offered | How many good outlines the rule lets through |
| Spot on or next to the defect | Layer 2 points at the right place at all: a spot on the defect or within 16 px (a thin crack is only 3–5 px wide, so "exactly inside" would undercount) |
| Offers per good photo | False offers |
| Layer 1 passes per flagged photo | Cost (about 1.6 s per pass on a laptop CPU) |

## Decision rule (confirmed 2026-11-14, before I saw any result)

1. **The offer rule goes into the app** if at least 70% of offered outlines are near-correct (below about 70% an aid does more harm than good: Wickens & Dixon 2007, the same bar as layer 2's success rule). If not: "we can try to tweak it a lil to push it over that threshold" (mine); a tweak made after the results is labelled as such and checked on photos it wasn't tuned on.
2. **Layer 2's variant (non-inferiority):** PatchCore tiled wins if, on the hard defects, its share handed a near-correct outline is at most **5 percentage points** below AnomalyDINO tiled's (lower end of the 95% range of the paired difference on the same defects, resampling whole photos); otherwise AnomalyDINO tiled. Both must meet step 1.
   - *Why the cheaper one gets the benefit of the doubt:* the standard methods for a tie all choose the simpler / cheaper model: the one-standard-error rule (Breiman et al. 1984; Hastie, Tibshirani & Friedman), non-inferiority testing with a margin fixed beforehand (clinical trials), and efficiency as an evaluation criterion (Green AI, Schwartz et al. 2020). It is also my layer 1 reason: "decent performance with minimal processing time". PatchCore tiled is about 4× faster and keeps 1% of the patches. That DINOv2 might also serve layer 3 doesn't count yet (layer 3 isn't decided).
   - *Why 5 points* (I asked; "yeah makes sense to me"): with 154 hard defects a share's 95% range is about ±5 to ±8 points, so a smaller margin couldn't be checked (the cheaper model could never be shown "not worse"); 5 points is about 8 of 154 hard defects the person would outline by hand, against layer 2 running about 4× faster on every photo; and it matches layer 1's speed-friendly check margin (0.05).
3. `handover.summarize` applies 1–2 mechanically (`decide`); I confirm or overrule after reading the results.

**Timing note:** the notebook was run on the data lab before the prediction and this rule were written; I hadn't seen any result (the run takes about an hour, and the results stay on the server until pushed).

## Prediction (mine, written before the run, 2026-11-14)

1. **Near-correct outline handed over before any click:** "combined with layer 1 and layer 2 very often i'd say more than 60-70% of the time".
2. **The 70% bar for offered outlines:** "i hope it will but i think it will fall just short, to clear % that we may have to think of other changes".
3. **Which variant wins:** "dino just comes out on top is my guess, cause its a recent model and its more well rounded than PatchCore" (after reading the look's candidates and results).

## Not included

The look's open issues stay open for now: the false-alarm budget isn't kept with 50 threshold photos (more good photos or a steadier photo score), and the glow is too wide to show on its own (the offered outline replaces it when the rule passes). Three products only: a check of the design on layer 1's weak cases, not the full layer 2 evaluation.

## How to run (data lab)

`git pull`, open `layer2_handover.ipynb` with the *Python (ai-vision)* kernel, run all cells (about 30–60 minutes; the good photos are already there from the look). Push `results.md`, the three CSVs and `docs/figures/layer2_handover_*.png`.

## Result (data lab, 2026-11-14)

Full table and the rule's outcome in `results.md`; figures `docs/figures/layer2_handover_vs_perfect.png`, `layer2_handover_rule.png`, `layer2_handover_pictures.png`. The check passed (layer 2 reproduced the look's scores).

| All 3 products | PatchCore tiled | AnomalyDINO tiled | Perfect click (reference) |
|---|---|---|---|
| Defect photos flagged | 86% | 81% | (needs no flag) |
| Spot on or next to the defect | 40% | 41% | |
| Defects handed a near-correct outline | 7% | 7% | 25% |
| Hard (weak-type) defects: same | 1% | 1% | 5% |
| Defect photos with at least one near-correct offered outline | 21% | 22% | |
| Offered outlines that are near-correct (bar: 70%) | **7%** [5, 8] | **4%** [3, 5] | |
| Near-correct outlines that were offered | 94% | 95% | |
| Offers per good photo / per flagged defect photo | 0.48 / 3.6 | 0.69 / 7.2 | |

Near-correct = tolerant IoU 0.75 or more after one click.

- **Rule outcome: no variant meets the 70% bar**, so the app offers no outlines (glow only). Step 2: hard defects handed a near-correct outline, PatchCore minus AnomalyDINO = +0.0 points [−1.9, +2.0], a tie.
- **Even a perfect click gives a near-correct outline only 25% of the time on these products** (0% on pcb4 "Missing" and macaroni1 "Small Cracks", 14% on chewing-gum cracks): layer 1 needs several clicks on its weak cases, so a single handed-over click can't produce a ready outline there, whoever places it.
- **Layer 2's hottest spot is on or next to the defect for only about 40% of defects;** the rest are false hotspots (Figure 3: the brown blob on the chewing gum, a spot beside the macaroni crack).
- **The offer rule doesn't select:** it lets through almost every good outline (94–95%) but also almost every bad one (Figure 2: offered outlines mostly near 0). The click is placed at the hottest point, so the outline sits in the hot core almost by construction; the rule needs evidence that is independent of the spot.
- **Against my prediction:** (1) near-correct outline handed over "more than 60–70% of the time": 7% of defects (21–22% of defect photos); (2) "fall just short" of 70%: far short (4–7%); (3) "dino comes out on top": a tie on the handover measure.
- **Scope:** only layer 1's weakest cases, on purpose. On easy types (colour spots, melt, bent parts) a single click is often near-correct, so offering outlines might work there; not tested.

*Correction made while reading (2026-11-14):* the pooled "defect photos with a near-correct offered outline" first read 44% / 51%; photo names repeat across products and the pooled row matched by name alone. Fixed (21% / 22%); the same bug was fixed in the look's pooled "handled correctly".
