# Experiment: layer 1 extras (looks first)

Status: **looks only.** The rule and my prediction are written here before any data-lab run.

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

## Rule, prediction, result

_Written before the data-lab run._
