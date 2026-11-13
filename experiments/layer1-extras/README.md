# Experiment: layer 1 extras (looks first)

Status: **done.** Filters and cleanup dropped, the box became an optional app tool, and the data-lab run measured plain and tolerant IoU on every defect. Each plan and prediction was written here before its run.

## Question

Layer 1 is decided: SAM 2.1 tiny, always zoomed (grow_smallest_v2 with the growth cap, `../layer1-zoom/README.md`). Can anything cheap still lift it?

## Why

- After zoom, faint defects are the main weakness: in every size band the lowest-contrast third trails the highest by about 0.2–0.35 mIoU@5 (zoom results section 9).
- Two thirds of the defects can't reach 90% plain IoU with even 1 px of edge disagreement, and VisA's outlines are hand-drawn (zoom results section 7).
- The step-10 failure cases are first-click mix-ups: the model outlines the eye-catching neighbour or the whole object.

## Candidates (from the research in `report_notes.md`, 2026-11-13)

1. **Filters on the model's view of the zoom window:** a contrast boost (CLAHE on the lightness) and a sharper enlargement (Lanczos instead of SAM's bilinear resize). Only what the model sees changes.
2. **Box prompt:** the person drags a box instead of clicking; the box also sets the zoom window.
3. **Cleanup:** keep only the mask pieces touching a positive click.

Plus a fairer measure next to plain IoU: **tolerant IoU** (`run.tiou`), which forgives mistakes within 1 px of the other outline. A mask 1 px too big or too small all round scores 1.0; anything further off still counts. Thin-crack studies score with a tolerance too (3 px in DeepCrack-style evaluations); 1 px is strict. Both numbers are always reported.

## Looks (laptop, `layer1_extras.ipynb`)

- **Look A:** the 12 faintest defects on the laptop, window as is vs contrast boost vs sharper enlargement. A filter joins the follow-up run only if it is clearly better on most of them and visibly better in the pictures.
- **Look B:** plain vs tolerant IoU on the laptop's defects, as a preview of what the tolerant measure shows.
- Box and cleanup looks: next.

### Look results (laptop, 2026-11-13)

**Look A, filters on the 12 faintest laptop defects** (chosen zoom setup, `docs/figures/extras_filters_look.png`):

| View | IoU 1st click | IoU after 5 | Tolerant IoU after 5 | Better than as is | Worse |
|---|---|---|---|---|---|
| as is | 0.239 | 0.476 | 0.661 | | |
| contrast boost | 0.272 | 0.491 | 0.700 | 5 of 12 | 5 of 12 |
| sharper enlargement | 0.252 | 0.503 | 0.714 | 6 of 12 | 3 of 12 |

Better/worse = IoU after 5 clicks differs from "as is" by more than 0.01.

- **Contrast boost:** big swings both ways. It rescues one chewing-gum crack (0.01 → 0.44) and hurts the macaroni chip (0.43 → 0.20), where the picture shows the boosted surface texture outlined. Without the one rescue its average change is negative (−0.02).
- **Sharper enlargement:** mostly small changes, two real gains (macaroni2 scratch 0.30 → 0.49, chewing-gum crack 0.48 → 0.63), worst loss −0.06 (pcb1 bent). The closer of the two, but 6 of 12 is not "most", and most pictures look the same.
- **Against the bar set before the look** ("clearly better on most of them and visibly better in the pictures"): neither filter passes. **Decision (2026-11-13): no filter on the model's view;** contrast and sharpness become display-only controls for the person in the app (`docs/app_notes.md`).

**Look B, plain vs tolerant IoU on all 58 laptop defects** (chosen zoom setup, window as is, `docs/figures/extras_tolerant_look.png`):

| Defects | n | Plain IoU after 5 | Tolerant IoU after 5 | Plain ≥ 0.90 | Tolerant ≥ 0.90 |
|---|---|---|---|---|---|
| all | 58 | 0.718 | 0.852 | 21% | 60% |
| under 37 px (if square) | 30 | 0.614 | 0.807 | 17% | 50% |
| 37 px or more | 28 | 0.829 | 0.901 | 25% | 71% |

Most outlines are in the right place and off by about a pixel at the edge: forgiving 1 px nearly triples the share at 90% or more. The few dots near the diagonal at low values (Figure 2) are real mistakes, not edge disagreement.

**Looks C and D, box instead of the first click, and the cleanup** (all 58 laptop defects, chosen zoom setup; `docs/figures/extras_box_look.png`, `docs/figures/extras_cleanup_look.png`):

| Start | IoU after 1 | IoU after 5 | Tolerant after 5 | Plain ≥ 0.90 after 5 | Wait 2+ passes | Better than click | Worse |
|---|---|---|---|---|---|---|---|
| click | 0.421 | 0.718 | 0.852 | 21% | 26% | | |
| click + cleanup | 0.420 | 0.717 | 0.851 | 19% | 26% | 8 | 6 |
| box | 0.528 | 0.697 | 0.840 | 16% | 0% | 19 | 30 |
| box + cleanup | 0.528 | 0.697 | 0.840 | 16% | 0% | 19 | 30 |

IoU after 5 by size: under 37 px click 0.614, box 0.567; 37 px or more click 0.829, box 0.836. "After 5" for the box = the box plus 4 clicks.

- **Box:** a much better start (+0.11 after the first interaction) and no window growth (0% wait 2+ passes), and in the pictures it fixes the click's wrong-object failures (chewing-gum crack 0.39 → 0.51, macaroni chip 0.43 → 0.62, gum edge 0.01 → 0.23, cashew edge 0.42 → 0.69 after 5). But after 5 interactions it is behind overall (19 better, 30 worse), worst on small blob-like defects, where SAM fills the loose box (macaroni2 scratch 0.73 → 0.39) and the box, kept as a prompt for every later click, holds the mask to its shape.
- **Cleanup:** no gain (8 better, 6 worse, −0.001 on average). The pictures show it sometimes drops a real piece of a fragmented defect mask (pcb4 dirt 0.92 → 0.82). With a box it changes nothing (the mask stays inside the box).
- **Against the bar** ("a clear gain after 5 interactions on most defects, or a failure type clearly fixed in the pictures"): cleanup fails both; the box fails the first and passes the second.
- **Decision (mine, 2026-11-13):** drop the cleanup; keep the box as an optional tool in the app regardless (clicking stays the default, `docs/app_notes.md`); take a quick look at the box used only for the first mask "to just see what it does", then move on to the data-lab run.

**Look E, the box only for the first mask** (same 58 defects and boxes; `docs/figures/extras_box_once_look.png`):

| Start | IoU after 1 | IoU after 5 | Tolerant after 5 | Better than click | Worse |
|---|---|---|---|---|---|
| click | 0.421 | 0.718 | 0.852 | | |
| box kept as a prompt | 0.528 | 0.697 | 0.840 | 19 | 30 |
| box only at the start | 0.528 | 0.685 | 0.810 | 21 | 25 |

Box only at the start vs box kept: they differ on 47 of 58 defects (27 better, 20 worse), with big swings both ways. The pictures show the box works as a **fence**. Dropping it frees the shape where the mask had filled the box (macaroni2 scratches 0.41 → 0.69, 0.47 → 0.69, breakage 0.70 → 0.89), but without the fence later clicks let the mask spill onto the surroundings (macaroni2 scratch 0.39 → 0.07, macaroni chip 0.62 → 0.36, cashew edge 0.69 → 0.23). Neither version beats clicking after 5 interactions; keeping the box is the steadier of the two (fewer spills, higher tolerant IoU). For the app's box tool: the box stays as a prompt for the later clicks.

## Data-lab run: plain and tolerant IoU on every defect (plan written before the run)

After the looks, only the measurement goes to the data lab (the filters and the cleanup are out, the box is an app tool). `extras.py quality` reruns no zoom and the chosen zoom (grow_smallest_v2) on all 2,623 defects with the same clicks as the stored runs and records the tolerant IoU of every mask; the chosen setup with the growth cap is built from the two. The plain IoU must reproduce the stored zoom runs (checked in `results.md`). No decision depends on it: it is the fairer measure for the report, shown next to plain IoU.

**Prediction (mine, 2026-11-13, before the run):** "under tolerant measure the gain will grow from 7% plain IOU to at least 50-60% tolerant IoU". What I had seen: Look B (58 laptop defects: 21% → 60% at 90%) and the plain shares from the stored runs (all defects 17.3%, under 37 px 7.8%). Reading: the share of defects reaching 90% after 5 clicks rises to at least 50–60% under the tolerant measure, and zoom's gain grows under it.

**Result (2026-11-13, `results.md`, Figure 6 `docs/figures/extras_tolerant_all.png`).** Check: the plain IoU reproduces the stored zoom runs (largest difference 0.00000).

| Setup | Plain mIoU@5 | Tolerant mIoU@5 | Plain ≥ 0.90 | Tolerant ≥ 0.90 |
|---|---|---|---|---|
| no zoom | 0.553 | 0.649 | 11.7% | 36.1% |
| chosen (zoom with the growth cap) | 0.688 | 0.830 | 17.3% | 63.9% |

mIoU@5 = average outline quality after 5 clicks (1.0 = perfect); ≥ 0.90 = share of defects at 90% overlap or more after 5 clicks.

- **Most of "never reaches 90%" is the last pixel of a hand-drawn edge.** With 1 px forgiven, the share at 90% goes from 17.3% to 63.9%. Small defects gain most: under 37 px 7.8% → 65.8%, now level with bigger ones (37 px or more 36.6% → 60.0%). Scratches and cracks 1.1% → 44.8%, other types 23.5% → 71.0%.
- **Zoom's gain grows under the tolerant measure:** +0.135 [+0.115, +0.157] plain, +0.181 [+0.154, +0.211] tolerant. Under plain IoU, part of zoom's improvement on small defects was hidden by the 1 px edge penalty.
- **Against my prediction** ("from 7% plain IOU to at least 50-60% tolerant", and the gain will grow): right on both. Under 37 px it went from 7.8% to 65.8%; all defects 17.3% → 63.9%, above my 50–60%; zoom's gain grew from +0.135 to +0.181.
- **For the report:** plain IoU stays the main measure (it is what the decisions used); tolerant IoU is shown next to it as the fairer view of how close the outlines really are.
