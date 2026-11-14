# Layer 2 look (hands-on, before choosing layer 2's model)

Status: **built, reviewed and smoke-tested on the laptop (untrained weights, stand-in photos); to run on the data lab.** A look, not a decision: it feeds the head-to-head rule and my prediction.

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

Each also **tiled** (2×2 overlapping tiles, one memory per tile position: the tiled-ensemble idea, Rolih et al., CVPRW 2024). Left out on purpose: AnomalyDINO's background masking and rotations (option 4, not chosen), PatchCore's final feature projection and score reweighting. The head-to-head either keeps these versions or switches to anomalib.

**Level comparison:** every variant sees exactly the same photos and gets its thresholds by the same rules. Both methods run at their published input size (256 and 448 px), which gives both the same 32 × 32 patch grid, and both maps get the same smoothing in photo terms: a Gaussian of half a patch (PatchCore's published σ = 4 at 8 px patches, so 7 px for AnomalyDINO's 14 px patches). Tiling changes both the same way.

Weights through timm from Hugging Face (`wide_resnet50_2.tv_in1k`, `vit_small_patch14_dinov2.lvd142m`), already installed on both machines.

## Data and thresholds

- Good photos per product, fetched by the notebook (VisA archive, CC BY 4.0): 200 for the memory, 50 for the thresholds, 50 to check false alarms, all disjoint. Defect photos: all of the product's (from the head-to-head download). Fryum and Pipe fryum stay untouched.
- **Pixel threshold** (the highlight): mean + 3 standard deviations of the pixel scores on the 50 threshold photos (MVTec AD 2 rule).
- **Image threshold** (the photo is flagged): a false-alarm budget of 5 per 100 good photos (option 3).

## What the person sees, and so what is measured

A photo is **flagged** when its score passes the image threshold; only flagged photos show highlights; an unflagged photo shows "No anomalies found" (`docs/app_notes.md`). So a defect counts as **caught** only if its photo is flagged *and* a highlight touches it. "The map touches it" is kept as a separate diagnostic (if it is much higher than caught, the image threshold is what misses).

## What the notebook shows

1. `results.md` and three CSVs (`regions.csv`, `photos.csv`, `timing.csv`), per product and variant: image AUROC (ballpark only against the papers: smaller memory and check set than the official split), good photos flagged and defect photos flagged (with 95% ranges: 50 good photos can show a 5% rate as 0% or 10%), defects caught and weak type caught, map touches defect, median share of a caught defect covered, highlighted area on flagged photos, flagged photos with nothing highlighted, photos handled correctly (balanced, against the 7-of-10 bar), seconds per photo (GPU, after a warm-up; relative only).
2. Figure 1 (`docs/figures/layer2_look_numbers.png`): weak type caught vs good photos flagged, per product and variant.
3. Figure 2 (`docs/figures/layer2_look_highlights.png`): six weak-case defects, all four variants (orange highlight only on flagged photos).
4. Figure 3 (`docs/figures/layer2_look_golden_why.png`): golden sample and the three closest good patches, for the variant that caught the most weak-type defects.

## Result (data lab, 2026-11-13)

Full table in `results.md`; figures `docs/figures/layer2_look_numbers.png`, `layer2_look_highlights.png`, `layer2_look_golden_why.png`.

| Variant (all 3 products) | Good photos flagged | Defects caught | Weak type caught | Highlighted area (flagged photos) | Handled correctly (balanced) | s per photo (GPU) |
|---|---|---|---|---|---|---|
| PatchCore | 19% [13, 26] | 77% | 85% | 9.5% | 79% | 0.01 |
| PatchCore tiled | 13% [8, 19] | 82% | 92% | 7.5% | 86% | 0.03 |
| AnomalyDINO | 8% [5, 13] | 79% | 81% | 13.0% | 84% | 0.03 |
| AnomalyDINO tiled | 10% [6, 16] | 86% | 99% | 12.4% | 85% | 0.13 |

*Correction (2026-11-14):* the pooled "handled correctly" first read 91 / 94 / 96 / 95%. Photo names repeat across products ("defect/000"), and the pooled row matched photos by name alone, so a hit in one product counted for the same-named photo in the others. Fixed in `look2.summarize` and `results.md` regenerated from the CSVs; the per-product rows were never affected.

- **Telling defect photos from good ones works on pcb4 and chewing gum** (image AUROC 0.96–0.99, in the papers' ballpark), weaker on macaroni1 (0.82–0.89).
- **The false-alarm budget is not kept:** promised about 5%, observed 6–42%; worst PatchCore on pcb4 (42% [29, 56]). 50 good photos are too few to set a 95th-percentile threshold reliably, and the highest-patch photo score is jumpy.
- **The highlights are far too big:** 3–18% of a flagged photo is highlighted, and caught defects are covered 100% (median), so "caught" mostly means a large blob touches the defect (Figure 2: the orange region covers most of the crop on pcb4 and chewing gum). The MVTec AD 2 pixel rule (mean + 3 standard deviations of good-photo pixels) is too low for these maps; the MVTec AD 2 authors call it a baseline.
- **Tiling helps the small cracks:** macaroni1 small cracks caught 22% → 52% (PatchCore) and 52% → 96% (AnomalyDINO), and PatchCore's pcb4 false alarms drop 42% → 18%; about 3–4 times slower, still 0.03–0.13 s per photo on the GPU.
- **Golden sample:** on pcb4 the good photo shows the component exactly where it is missing (Figure 3), which makes the absence obvious; on macaroni and chewing gum the crop doesn't line up (pieces lie in different positions), so the app needs the whole good photo side by side there.
- **Why flagged:** works mechanically, but on macaroni and chewing gum the strongest point in the crop is a false hotspot beside the defect, so the three patches explain the wrong spot.
- No photo was flagged without any highlight (0 everywhere).

## How to run (data lab)

`git pull`, open `layer2_look.ipynb` with the *Python (ai-vision)* kernel, run all cells (the good photos download once, a few minutes; building and checking 3 products × 4 variants takes roughly 15–30 minutes). Afterwards push `experiments/layer2-look/results.md`, the three CSVs and `docs/figures/layer2_look_*.png`.
