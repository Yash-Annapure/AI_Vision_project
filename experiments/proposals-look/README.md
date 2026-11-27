# Look: objects proposed from label names (Grounding DINO + SAM)

Status: **built and self-tested on the laptop; to run on the data lab** (my decision 2026-11-27: "data lab").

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

## Result

To fill in after the run.
