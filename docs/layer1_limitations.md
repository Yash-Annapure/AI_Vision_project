# Layer 1: where it is weak, and what layer 2 is for

*Scope note (2026-11-27):* written while the app was an industrial-defect tool. Since the pivot to a general-purpose platform (`docs/app_notes.md`), layer 1 also offers Bigger / Smaller for whole objects; the findings below stay valid for the industrial test case (VisA), and layer 1 hasn't been measured on everyday images yet.

Layer 1 = SAM 2.1 tiny, always zoomed (grow_smallest_v2 with the growth cap). Every number below traces to a results file. mIoU@5 = average outline quality after 5 clicks (1.0 = perfect); tolerant IoU forgives mistakes within 1 px of the hand-drawn edge (`experiments/layer1-extras/README.md`).

## Where it is strong

About 70% of defects get a near-correct outline within 5 clicks (tolerant mIoU@5 0.75 or more): colour spots of every kind (0.93–0.99, even at about 8 px), PCB melt marks (0.95–0.96, 433 defects), bent or extra components (0.95–0.98), holes, bubbles, leaks, misshapes, chunks missing (`experiments/layer1-extras/results.md` section 4, Figure 7).

## Where it is weak

| # | Limitation | Evidence | Why |
|---|---|---|---|
| 1 | **Absences: "Missing" components on PCBs** | Tolerant mIoU@5 0.50–0.69; pcb4 Missing: 0% reach 0.90. Plain and tolerant IoU are nearly equal, so these are wrong outlines, not edge noise (extras results section 4) | The defect is where a part *should* be. SAM outlines objects, and there is no object, only bare board |
| 2 | **Thin, faint scratches and cracks, mostly on food** | Tolerant mIoU@5 0.54–0.74 (macaroni1 small cracks 0.14); scratches and cracks: 1% reach plain 0.90, 45% tolerant (extras results sections 3–4). After zoom, contrast is the main remaining factor: in every size band the faintest third trails the clearest by about 0.2–0.35 (zoom results section 9) | Faint against the surface texture; boosting contrast for the model boosts the texture too (extras look A) |
| 3 | **First-click mix-ups** | The worst first clicks outline the eye-catching neighbour (macaroni chip, a printed "7") or the whole object (head-to-head step 10, `docs/figures/layer1_failures_sam2.1-tiny.png`) | One click is ambiguous; SAM picks the most object-like thing near it |
| 4 | **The last pixel of the edge on tiny defects** | 66.9% of defects are under 37 px, where 1 px of disagreement all round keeps plain IoU below 0.90; with 1 px forgiven, the share at 0.90 goes from 17% to 64% (zoom results section 7, extras results section 1) | Hand-drawn outlines aren't pixel-exact; mostly a limit of the measure, not of the model |
| 5 | **Rare late collapses** | 31 collapses at clicks 6–20 in the whole run (about 1% of defects) (zoom results section 6) | A new window rebuilds the mask from clicks alone |
| 6 | **Waiting** | One model pass after the click, about 1.6 s on a laptop CPU; at most 2 with the growth cap (zoom results section 8) | Each zoom window is a new pass of the image encoder |
| 7 | **Only tested on the 10 tuning products** | Fryum and Pipe fryum are held out for the final unseen-product test | No result yet on an unseen product |

## What covers each limitation

| # | Covered by | Status |
|---|---|---|
| 1 | **Layer 2** highlights areas that differ from good parts; an absence is a big difference from a good board | Decided role; to be tested |
| 2 | **Layer 2** highlight points the person at faint defects (only partly: faint for layer 2 too); **app** contrast and sharpness view controls for the person | Highlight to be tested; view controls decided (`docs/app_notes.md`) |
| 3 | **App** box tool; **layer 2** highlight may steer SAM away from the neighbour | Box decided (`docs/app_notes.md`); steering to be tested |
| 4 | Report tolerant IoU next to plain IoU | Done (extras results) |
| 5 | **App** undo button | Decided (`docs/app_notes.md`) |
| 6 | Whole photo read in the background when a photo opens; growth cap | Decided (`docs/app_notes.md`) |
| 7 | Final unseen-product test | Planned |

## Layer 2, as decided on 2026-11-13

- **Role:** when a photo opens, layer 2 compares it with photos of good parts and **highlights areas that look different**: a visual glow, no defect name at that moment ("a highlighted area would do the job better as its a visual indicator").
- **Offered outline only when it's good enough:** layer 2 (via layer 1) offers its own outline of a highlighted area, with accept / adjust / reject, "IF and only IF its accurate enough to the point if they wanted to make an adjustment in it its easier to do so, otherwise the inspector has to do 2 jobs". Below that bar: the highlight only, and the person outlines with clicks or the box.
- **When nothing is found:** "No anomalies found. Small or faint defects can still be missed."
- **Catch rather than stay quiet:** a missed defect is worse than a false alarm (decided earlier, `report_notes.md`).
- **Open (Claude's suggestions, to confirm or test):** a "not a defect" button on glow-only highlights too; layer 2's own grid is coarse (typically 30–50 photo px per cell, to check), so tiny defects may need the zoom idea again; expect layer 2 to help absences (1) more than faint scratches (2), measured with the same per-type coverage map; the defect name comes back in layer 3, after the outline; layer 2 needs good-part photos per product (VisA has hundreds).
- **Next:** a success number for layer 2, a hands-on look at anomaly heatmaps on layer 1's weak cases, then a head-to-head of the candidates (PatchCore vs AnomalyDINO) with a rule and prediction written first. Layer 3 follows the same approach once layer 2's weak spots are known.
