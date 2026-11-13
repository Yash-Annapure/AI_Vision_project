# Layer 2 look (hands-on, before choosing layer 2's model)

Status: **built and smoke-tested on the laptop (untrained weights, stand-in photos); to run on the data lab.** A look, not a decision: it feeds the head-to-head rule and my prediction.

## Question

On layer 1's weakest cases, what do the two layer 2 candidates highlight, at normal resolution and tiled? Do the golden sample and "why flagged" help the person?

## Why these products

From `docs/layer1_limitations.md` (layer 1's tolerant mIoU@5 on the type): **pcb4** "Missing" 0.53 (an absence, nothing for SAM to outline), **macaroni1** "Small Cracks" 0.14 and **chewinggum** "Small Cracks" 0.62 (thin and faint).

## Candidates (minimal versions in `look2.py`)

Both remember patches of good photos; a test patch's score is its distance to the nearest remembered patch.

| | PatchCore (Roth et al., CVPR 2022) | AnomalyDINO (Damm et al., WACV 2025) |
|---|---|---|
| Features | WideResNet-50 layers 2+3, 3×3 local averaging, at 256 px | DINOv2 ViT-S/14 patch tokens, at 448 px |
| Memory | 1% greedy coreset | all patches |
| Distance | Euclidean | cosine |
| Photo score | highest patch score | mean of the top 1% patch scores |

Each also **tiled** (2×2 overlapping tiles, one memory per tile position: the tiled-ensemble idea, Rolih et al., CVPRW 2024). Left out on purpose: AnomalyDINO's background masking and rotations (option 4, not chosen), PatchCore's final feature projection and score reweighting. The image AUROC in the notebook is a sanity check against the published numbers; the head-to-head either keeps these versions or switches to anomalib.

Weights through timm from Hugging Face (`wide_resnet50_2.tv_in1k`, `vit_small_patch14_dinov2.lvd142m`), already installed on both machines.

## Data and thresholds

- Good photos per product, fetched by the notebook (VisA archive, CC BY 4.0): 200 for the memory, 50 for the thresholds, 50 to check false alarms, all disjoint. Defect photos: all of the product's (from the head-to-head download). Fryum and Pipe fryum stay untouched.
- **Pixel threshold** (the highlight): mean + 3 standard deviations of the pixel scores on the 50 threshold photos (MVTec AD 2 rule).
- **Image threshold** (the photo is flagged): a false-alarm budget of 5 per 100 good photos (option 3).

## What the notebook shows

1. Table per product and variant: image AUROC, good photos flagged, good photos with a highlight, defects caught (any highlighted pixel inside), weak type caught, photos handled correctly (balanced, against the 7-of-10 bar), seconds per photo.
2. Figure 1 (`docs/figures/layer2_look_highlights.png`): six weak-case defects, all four variants.
3. Figure 2 (`docs/figures/layer2_look_golden_why.png`): golden sample and the three closest good patches, for the variant that caught the most weak-type defects.

## How to run (data lab)

`git pull`, open `layer2_look.ipynb` with the *Python (ai-vision)* kernel, run all cells (the good photos download once, a few minutes; building and checking 3 products × 4 variants takes roughly 15–30 minutes). Afterwards push only the two figures and paste the step 3 table into the chat.
