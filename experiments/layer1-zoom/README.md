# Experiment: layer 1 zoom (window around the click)

Status: **done. Decision: zoom with grow_smallest_v2** (v1, then v2 with a fix found in the v1 gallery). Each result section was filled in only after its run.

## Question

Does SAM 2.1 tiny draw better outlines when it looks at a window around the click instead of the whole photo? Which window rule and which first-mask choice work best, below what defect size is zoom worth it, and how much extra waiting does it cost?

## Prediction (written before the run, 2026-11-12)

What I had seen when writing this: the head-to-head results and the look at four defects (first click only), where grow + smallest was best or tied on all four.

- **Zoom vs no zoom after 5 clicks:** zoom will beat no zoom, by a margin of 0.05–0.1 (my best guess).
- **Which arm wins:** no guess (I first asked what an arm is).
- **Defect size:** zoom will help all the way down to the smallest, speckle-sized defects.
- **Extra wait:** 2–3 seconds.

## Why

From the head-to-head: SAM draws its masks on a 256×256 grid, so on a VisA photo (1,274–1,562 px wide) one grid cell is 5–6 photo pixels. The median defect is about 21 px across, only about 4 cells. Every model levels off at mIoU 0.65–0.70, and 77–85% of defects never reach 90%. On a 256 px window one cell is about 1 photo pixel, and most of the object around the defect is cut away. The technique comes from interactive segmentation (f-BRS "Zoom-In", RITM, FocalClick) and from SAM's own crops for small masks; sources in `report_notes.md`.

## Setup

- **Model:** SAM 2.1 tiny (the layer 1 decision). Same weights, code (`../layer1-head-to-head/run.py`), defects (2,623 regions on 998 photos; Fryum and Pipe fryum held out) and click simulation as the head-to-head.
- **Baseline:** the head-to-head's no-zoom results for tiny (smallest and most confident first mask), not rerun.
- **Window:** a square cut from the full-size photo, which the model enlarges to its 1,024 px input. At least 256 px (one mask cell ≈ 1 photo pixel), at most the whole photo.

## What is compared: 2 window rules × 2 mask choices = 4 arms

1. **Grow rule:** start with a 256 px window centred on the click. If the chosen mask doesn't keep about 14% of the window free on every side (its box at most window ÷ 1.4), not counting window edges that are also photo edges, double the window and try again, up to the whole photo. Changed after the look: stopping as soon as the mask didn't touch the edge stopped too early on a big defect.
2. **Box rule** (as f-BRS, RITM, FocalClick): click on the whole photo first, take the chosen mask's box (plus the click), and use a window 1.4 × its longer side, centred on the box.

**First-mask choice:** *smallest* of the 3 masks or *most confident*. The same choice drives the window rule (the grow rule's stop test, the box rule's box). The look showed the smallest mask winning on small defects and the most confident one on a big defect.

**Later clicks:** the same simulation as the head-to-head (deepest point of the biggest mistake, previous mask fed back, up to 20 clicks, stop at 90% after 5), inside the window. If a positive click lands outside the window (part of the defect was cut off), the window becomes 1.4 × the box around the mask and the positive clicks (RITM's rule), and the model reads it with all clicks inside it. IoU is always measured on the full photo.

**Check before the run:** `zoom.py` with the window switched off ("none") must reproduce the head-to-head's stored IoU sequences on the same defects, so any gain comes from the zoom and not from a difference in the code.

## Measures

| Measure | Meaning |
|---|---|
| mIoU@1 / 3 / 5 | Average outline quality after that many clicks, as in the head-to-head. **mIoU@5 is the main measure** |
| NoC@90, NoF@90 | Clicks to reach 90% overlap; share that never does. May separate again if edges get sharper |
| Wait after the first click | Model passes the person waits for after clicking. No zoom: 0 (the photo is read when it opens). Box rule: 1 (the window; the whole photo was read at open). Grow rule: 1 or more. One pass takes about 1.62 s on the laptop CPU for any window size (the model always resizes to 1,024 px), so wait = passes × 1.62 s, and no new laptop timing is needed |
| Passes in 5 clicks | Including new windows after cut-off parts |
| Gain by size | mIoU@5 per size band minus no zoom. Shows where zoom stops helping, which defines "small" |

## Statistics

Each arm against no zoom (smallest first mask), defect by defect: the mIoU@5 difference with a 95% bootstrap range (resampling whole images, 5,000 times), a Wilcoxon test with Holm correction across the 4 arms, and win/loss/tie counts.

## Decision rule (fixed 2026-11-12, before the run)

1. An arm qualifies if its mIoU@5 is at least **0.03** above no zoom, significantly (Holm p < 0.05), with a median wait after the first click of at most **1 pass** (about 1.6 s on the laptop).
2. Of the qualifying arms, the highest gain wins. None qualifies → no zoom.
3. **"Small":** the app zooms only for the defect sizes where the winning arm's gain is positive (section 3 of the results). It is set on the 10 tuning products and then checked on the held-out Fryum family in the final unseen-product test, so it isn't judged on the data it came from.
4. `zoom.py summarize` applies steps 1–2 mechanically. I confirm or overrule it after reading the results, and write down why.

## Not included (and why)

- Other models: layer 1 is decided (SAM 2.1 tiny).
- Random click positions: the head-to-head already measured tolerance to imprecise clicks.
- Other start sizes or ratios: 256 px and 1.4 come from the mask grid and the literature; one setting.
- A new laptop timing run: the wait follows from the number of passes.

## How to run

Notebook `layer1_zoom.ipynb` next to this file; it calls `zoom.py`. **Data lab:** `git pull`, kernel *Python (ai-vision)*, `MACHINE = "datalab"`, run every step: setup, check, look, quality (roughly 1–2 hours), summary, figures, gallery. **Laptop:** setup, check and look (it has 30 photos), and summary and figures once the result files are in the repo.

## Result (v1, 2026-11-12)

Full tables in `results.md` (sections 1–5), figures `docs/figures/zoom_*.png` (notebook step 6).

| Arm | mIoU@5 [95% range] | Gain over no zoom | Median wait after the 1st click |
|---|---|---|---|
| no zoom (smallest) | 0.553 [0.525, 0.579] | n/a | 0 |
| grow_smallest | 0.687 [0.673, 0.701] | +0.135 | 1 pass |
| box_smallest | 0.683 [0.668, 0.697] | +0.130 | 1 pass |
| box_score | 0.652 [0.635, 0.668] | +0.099 | 1 pass |
| grow_score | 0.637 [0.615, 0.659] | +0.084 | 1 pass |

mIoU@5 = average outline quality after 5 clicks (1.0 = perfect). Wait = model passes after the first click, about 1.6 s each on the laptop.

- **All four arms beat no zoom** (Holm p < 1e-129) and pass the rule. The rule's pick: grow_smallest.
- **Size:** the gain is +0.29 below 0.01% of the photo and shrinks to about 0 from 0.3% up, so big defects aren't harmed on average (Figure 3).
- **Still hard:** 61% of defects never reach 90% within 20 clicks.
- **Side checks (added after the results):** grow_smallest minus box_smallest = +0.005 [−0.001, +0.010], a tie. On the 8 head-to-head failure cases: grow_smallest 0.58, box_smallest 0.40, no zoom 0.18.
- **Against my prediction:** zoom wins (right), by 0.135 (more than my 0.05–0.1; the two "score" arms fell inside it). It helps down to the smallest defects (right; the gain is biggest there). The extra wait is lower than my 2–3 s (median one pass, about 1.6 s).
- **Gallery (step 7):** the biggest gains are PCB4 dirt dots (0.00–0.03 → 0.91–0.97). The biggest losses end level with no zoom by click 20, but two of them (pcb1 "Missing") were collapses: a new window cut after several clicks rebuilt the mask with the first-click choice, and the smallest of 3 masks was a fragment (0.95 → 0.10 in one click). This happened at 38 of 115 new windows for grow_smallest and 28 of 71 for box_smallest.
- **My question, combine grow and box (grow for small, box for big)?** Answered by the data: on defects over 1% of the photo both lose more than 0.3 on 7 defects, and a perfect size switch (true size) gives 0.687, i.e. nothing.
- **Decision: deferred.** I chose to fix the collapse first (v2 below) and decide after.

## v2: one mask when a new window is cut (written 2026-11-12, before the v2 run)

**Why:** the collapse found in the gallery (above).

**Change:** when a new window is cut after the first click (so there are always several clicks), the model returns its single mask from all the clicks, instead of 3 masks and the first-click choice again. That follows SAM's own guidance: 3 masks for one unclear click, 1 mask for several. Nothing before the first new window changes (checked in notebook step 8a and in the "Check" column of results section 6).

**Arms:** grow_smallest_v2 and box_smallest_v2 on the same 2,623 defects. v1 and no zoom come from the v1 run.

**Left out:** my idea of allowing new windows only in the first 1–2 clicks (also with misclicks in mind). Claude's reasons against making it an arm: the collapse came from the mask choice, not from when the window was cut; freezing the window would drop later clicks outside it, so a big defect could never be finished; and the simulation has no misclicks (in the app, undo covers them). I went with the mask fix only, so the result shows what that one change does.

**Is this tuning on the test set?** No. The 2,623 defects are the tuning products. The test set (Fryum, Pipe fryum) stays untouched until the final unseen-product test. But the fix was found on these defects, so v2's score here is a little flattering. It is one fix decided before the run (no variants tried), and the final test checks the chosen setup once.

**Prediction (mine):** grow will come out ahead of box after the fix. Change in collapses and mIoU@5: no guess given.

**Decision rule (fixed before the v2 run):**
1. For each window rule, v2 replaces v1 if it has fewer collapses (IoU fell by more than 0.3 at a new window) and its mIoU@5 is not significantly lower than v1's (paired Wilcoxon, Holm over the 2 rules, p < 0.05).
2. The original rule (gain of at least 0.03 over no zoom, significant, median wait at most 1 pass, highest gain wins) is applied to the kept version of each rule.
3. `zoom.py summarize` (section 6) applies 1–2 mechanically. I confirm or overrule it and write down why.

**How to run:** notebook step 8 (8a laptop check, 8b data lab run, about half of step 4's time), then step 5, the first cell of step 6, and Figure 7.

## Result (v2, 2026-11-12)

Full tables in `results.md` (sections 1, 3, 6, 7), Figure 7 `docs/figures/zoom_v2.png`.

| | grow, v1 → v2 | box, v1 → v2 |
|---|---|---|
| mIoU@5 | 0.687 → 0.688 | 0.683 → 0.683 |
| Collapses in clicks 2–5 (count in mIoU@5) | 26 → 6 | 19 → 4 |
| Collapses in clicks 6–20 (long sessions only) | 12 → 31 | 9 → 8 |
| Check: identical before the first new window | 0.0000 | 0.0000 |

Collapse = a click where a new window was cut and the outline fell by more than 0.3.

- **The fix worked where it was aimed:** early collapses fell by about three quarters for both rules (pcb1 "Missing": v1 0.95 → 0.10 at click 5, v2 0.95 → 0.97). For grow, some collapses moved later instead of disappearing. Claude's reading (not tested): a new window still throws the previous mask away and rebuilds from the clicks alone, which sometimes fails with 10–20 mixed clicks on bigger PCB "Missing" and dirt defects. They don't affect mIoU@5, hit about 1% of defects, and the app's undo reverses them. Left as a known limitation: a v3 tuned on the same defects would edge toward fitting the tuning set.
- **Rule:** v2 replaces v1 for both window rules; the original rule then picks **grow_smallest_v2**. Directly against box_smallest_v2: +0.005 [−0.000, +0.010], a near-tie.
- **8 failure cases:** grow_smallest_v2 0.58, box_smallest_v2 0.40, no zoom 0.18 (mIoU@5).
- **Against my prediction ("grow will come out ahead"):** right by the rule, by a hair.
- **"Small" (decision rule step 3):** grow_smallest_v2's gain is clear up to 0.3% of the photo (about 67 px across) and indistinguishable from zero above it: 0.3–1% −0.004 [−0.021, +0.011], over 1% +0.016 [−0.009, +0.042] (results section 3). Nowhere is it a clear loss. The app can't know the size before the first mask, and the grow window already widens for big defects, so the app always zooms. Checked on the held-out Fryum family in the final unseen-product test.
- **Growth cap (decided after the results, results section 8):** the 118 defects (4.5%) whose window grew past 512 px gain nothing from zoom (−0.002 [−0.029, +0.023]). Capping growth at 512 px and then going straight to the whole photo (read in the background when the photo opens) is exactly the no-zoom path for them (checked: 17 defects that already grew to the whole photo match no zoom, difference 0.00000). Result, computed exactly from the stored runs: same mIoU@5 (0.688; +0.000 [−0.001, +0.001] vs uncapped), and no defect waits 3+ passes after the first click any more (4.5% → 0%; worst case 2 passes, about 3.2 s on the laptop).
- **Why 61% never reach 90% (section 7):** IoU is harsh on small and thin shapes. An outline only 1 px too big all round gives IoU below 0.90 for any defect under 37 px across (if square), and 66.9% of our defects are that small. Under 37 px, 76.5% never reach 90% (median best IoU 0.82); 37 px or more, 31.1% (0.91). Scratches and cracks: 95.1% (0.71), since 1 px extra on each side of a 3 px scratch gives 0.60. VisA's hand-drawn outlines are unlikely to be exact to the pixel, so this is largely edge tolerance, not model failure. Boundary IoU (Cheng et al., CVPR 2021) is a metric designed for this.

**Decision (mine, 2026-11-13): zoom with grow_smallest_v2.** My reason: "it's more reliable". Where the data backs that: the hard thin defects (0.58 vs 0.40 on the failure cases) and the first clicks; box_smallest_v2 has fewer late collapses (8 vs 31) and a steadier one-pass wait.

**Decision (mine, 2026-11-13): always zoom, with the growth cap.** My reason: the longer wait is rare, the cap cuts it, and "2 secs for getting a minute detail is understandable".

**Layer 1 setup:** SAM 2.1 tiny, always zoomed. Grow window: 256 px start, doubling to 512 px until the mask leaves about 14% room, otherwise the whole photo (read in the background when the photo opens). The smallest of the 3 first-click masks is kept. When a positive click lands outside the window, a new box window is cut and SAM gives one mask from all clicks.
