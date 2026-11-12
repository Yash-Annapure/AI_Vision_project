# Experiment: layer 1 zoom (window around the click)

Status: **rule written, not run yet.** The result section is filled in only after the run.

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

## Result

_Filled in after the run._
