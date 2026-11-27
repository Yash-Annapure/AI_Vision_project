# Look: objects proposed from label names (Grounding DINO + SAM)

Status: **run on the data lab 2026-11-27; added to the app as "Find my labels".**

## Question

Before deciding whether the app should propose objects from the project's label names (decision 2026-11-27: "yes do all 3", item 3 after a hands-on look): what does **Grounding DINO** (IDEA-Research, Apache 2.0) find when given the label names as text, on everyday photos and on defect photos, and how fast is it on a CPU? Each box goes through **SAM 2.1 tiny** as a box prompt, exactly like the app's box tool.

## Setup

- **Everyday photos:** 6 COCO val2017 photos with 2–4 labels each, no crowd regions, chosen at random (seed 0); asked for the labels in their own ground truth.
- **Defect photos:** the first defect photo of pcb4, macaroni1, capsules, candle, cashew and chewing gum; asked for that product's VisA defect names.
- **Grounding DINO tiny,** its usual thresholds (box 0.35, text 0.25). **Found:** a ground-truth object with a proposal of the same label at IoU ≥ 0.5. **Proposals right:** proposals matching one, one-to-one as detection is usually scored (by confidence; a second box on the same object counts as wrong).
- **Kinder than real use on the everyday photos:** each COCO photo is asked only for the labels actually in it; in the app the model gets the project's whole label list, so expect more wrong boxes there. The defect photos get the product's whole list (as in the app).
- **Timing:** Grounding DINO per photo on the GPU, and on 8 CPU threads (about a laptop; the data lab's CPU is faster, so a laptop will be slower).

This is a look on 12 photos, not a measurement; the cross-domain check measures properly if the proposer is adopted.

## How to run (data lab)

`git pull`, open `proposals_look.ipynb` with the *Python (ai-vision)* kernel, run all (installs `transformers` if missing; the COCO annotation file, about 240 MB, downloads once into `data/coco/`). Push `results.md`, `results.csv` and `docs/figures/proposals_look_*.png`.

## Result (data lab, 2026-11-27)

Table in `results.md`, per photo in `results.csv`; figures `docs/figures/proposals_look_everyday.png` and `proposals_look_defects.png`.

| | Objects | Found | Proposals | Proposals right | Seconds per photo, GPU / 8 CPU threads |
|---|---|---|---|---|---|
| Everyday photos (COCO, 6) | 21 | 18 (86%) | 21 | 18 (86%) | 0.13 / 3.6 |
| Defect photos (VisA, 6) | 13 | 1 (8%) | 6 | 1 (17%) | 0.13 / 3.4 |

- **Everyday photos: it finds most objects from the label names alone,** before anything is labelled. Missed: a dining table filling the whole photo, and two small people in the background. Wrong: one extra chair box and a person box at a photo's edge. On the kinder setup (each photo asked only for its own labels), so expect more wrong boxes with a project's whole label list.
- **Defect photos: no use.** It boxes the whole item and names it with a defect word: the whole board "wrong place", the whole tray "misshape", the whole cashew "burnt", two candles "candle". The only hit is the chewing gum "chunk", the one large defect. Matching was lenient here (a returned word that is part of a label name counts), so the result is not a matching artefact.
- **It returns words from the prompt, not label names:** "candle" when several defect names contain "candle". In the app each word would have to be mapped back to one label, and long, similar names make that ambiguous.
- **Speed:** about 0.13 s per photo on the GPU and 3.4–3.6 s on 8 CPU threads of the data lab (a laptop is slower), run once per photo when asked.

## Decision (mine, 2026-11-27)

"yeah sure add it but i don't want too much overhead with it make sure of that, also its expected now that the scope is shifted it needs to be a solid general annotation tool not a product or usecase specific like we were building so its not surprising". Built as the app's "Find my labels" button (`docs/app_notes.md`): loaded only on the first press, outlines from SAM's whole-image reading made when the image opened; on the laptop CPU 33 s for the first press (download and loading, once), then about 7 s per press.
