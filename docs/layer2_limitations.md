# Layer 2: where it is weak, and what layer 3 is for

*Scope note (2026-11-27):* written while the app was an industrial-defect tool. Since the pivot to a general-purpose platform (`docs/app_notes.md`), layer 2 is an optional inspection module and layer 3 suggests any user-defined label; the findings below stay valid for the industrial test case (VisA).

Layer 2 = PatchCore tiled (WideResNet-50 features on 2×2 tiles, a memory of good patches per product). It points: flags the photo, glows where something differs from good parts, shows a golden sample; the person outlines with layer 1. Every number below traces to a results file. "Caught" = the photo is flagged and the glow touches the defect.

## Where it is strong

Handles 82% of photos correctly (balanced; bar 70%) and catches 76% of defects on all 10 products. Best on candle, chewing gum and the PCBs (78–90% caught). It catches layer 1's weakest family, PCB "Missing" components, well (pcb4: 100% of its weak type) (`experiments/layer2-choice/results.md`).

## Where it is weak

| # | Limitation | Evidence | Why |
|---|---|---|---|
| 1 | **It doesn't say what the defect is** | By design: glow only, no name (`docs/app_notes.md`) | It only learned what good parts look like; it knows "different", not "what" |
| 2 | **Misses about a quarter of defects, worst on two products** | Caught 76% overall, layer 1's weak types 69%; capsules 44% (balanced 72%), macaroni2 47% (balanced 60%, **below the 70% bar**) (choice results) | Capsules: WideResNet features miss what DINOv2 features catch (AnomalyDINO 81%); macaroni2: busy surface texture, both models near guessing (AUROC 0.75) |
| 3 | **More false alarms than promised** | 10% of good photos flagged against a 5% budget (choice results) | Threshold set on only 50 good photos |
| 4 | **The glow is coarse** | About three quarters of its hottest spots sit on no defect; no rule for offering its own outline reached 70% (best 48%) (`experiments/layer2-handover2/README.md`) | 256 px input and local averaging: a cell covers many photo pixels |
| 5 | **Flagged, but nothing lit up** | 6 photos (capsules 4, macaroni2 2) (choice results) | The image score passes its threshold while no pixel passes the pixel threshold |
| 6 | **It learns only what normal looks like** | A dismissal adds that area to its memory of good parts; the person's saved defect labels feed nothing (`docs/app_notes.md`) | Trained on good photos only, by design |
| 7 | **Only tested on the 10 tuning products** | Fryum and Pipe fryum held out | No result yet on an unseen product |

## What covers each limitation

| # | Covered by | Status |
|---|---|---|
| 1 | **Layer 3** suggests the defect type once the outline exists | Decided 2026-11-16: DINOv2 on a zoomed crop, 87% right per type on the replayed queue; pre-selected per type when reliable (`experiments/layer3-choice/README.md`) |
| 2 | The person's own look stays the main search; queue keeps a random share (option 5) | Decided; a per-product warning where layer 2 is below the bar (macaroni2) is open |
| 3 | More threshold photos in the app; drift check (option 6) | Open; drift check decided |
| 4 | The person outlines with layer 1 | Decided; offered outlines are future work (a model trained on the tool's own labels) |
| 5 | App message: flagged, look over the whole photo | Open |
| 6 | **Layer 3** learns from every saved label | Decided 2026-11-16: each saved label updates its type's average at once |
| 7 | Final unseen-product test | Planned |

## Layer 3, proposed by Claude, approach confirmed by me 2026-11-16 ("yeah sure that works"): names the type only

Research and sources: `report_notes.md` (2026-11-15).

- **Job:** after layer 1 outlines a defect, suggest its type, and get better with every label the person saves.
- **Method (training-free, from the research):** describe the outlined area with image features averaged inside the outline (region representation, CVPR 2024), compare it with the average of each type's saved examples (nearest class prototype, the standard few-shot method), sort the type list by closeness. Saving a label updates that type's average at once, so there's no retraining. A distance threshold can offer "maybe a new type?" (open-set baseline; the threshold is its known weak point with few labels).
- **Zoomed, like layer 1:** features from a crop around the outline, not the whole photo, because most defects are smaller than one feature cell of a whole-photo pass.
- **Features to compare:** WideResNet-50 (already loaded by layer 2, so no second model; corrected 2026-11-16: layer 2 reads whole-image tiles, so layer 3 still needs its own pass on the crop) vs DINOv2 ViT-S/14 (the candidate from the layer 2 choice).
- **Traps found in the data:** on six products one type makes up 57–63% of the defects (Melt on pcb1/pcb3, Dirt on pcb4, Small Scratches on macaroni1/2, Foreign Particles on candle; 27–41% on the other four), so "always the most common type" already scores up to about 60%: accuracy must be read per type (balanced) and against that baseline, per product (corrected 2026-11-16 in the pre-run review: first written as "each product"). With 4 types on pcb1–3, any "top 3" is right 75% of the time by chance, so a top-3 measure means nothing there.
- **Anchoring:** suggestions speed labelling up but people follow them, wrong ones too, so pre-select a type only where the suggestion is reliable; accepted-unchanged logging is already decided.
