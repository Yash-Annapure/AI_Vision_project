---
pretty_name: AI-assisted annotation timed test (everyday photos and VisA defects)
license: other
task_categories:
  - image-segmentation
  - object-detection
tags:
  - instance-segmentation
  - coco-format
  - annotation
  - human-in-the-loop
size_categories:
  - n<1K
---

# AI-assisted annotation timed test: everyday photos and VisA defects

Two small instance-segmentation datasets annotated with an AI-assisted annotation web app (SRH Hochschule Heidelberg, AI-Vision course, November 2026), during a timed test that compared manual polygon drawing with AI assistance on the same person.

| File | Images | Objects | Labels | Source images |
|---|---|---|---|---|
| `everyday_20_coco.zip` | 20 | 58 | 43 (free names: person, car, chair, clock…) | COCO val2017 |
| `visa_heldout_10_coco.zip` | 10 | 12 | 1 (`defect`) | VisA, products fryum and pipe_fryum |

## Format

Each zip is a COCO instance-segmentation export: `images/{train,valid,test}/` and `annotations/instances_{train,valid,test}.json` with polygons (outer outlines), boxes and pixel areas, split 70/20/10 by image.

## How the annotations were made

- **Everyday photos:** the rule was every object one can name of at least about 32 × 32 px, each object on its own, things rather than surfaces. Half the images were annotated by hand (polygon tool only), half with AI assistance: SAM 2.1 for click-to-outline, YOLOE for suggested objects with names, DINOv2 for label suggestions. Every outline was accepted or drawn by the annotator.
- **VisA defects:** the rule was every defect, pixel-exact, in the app's "small details" setting. The images come from the two VisA products that were held out from every tuning decision in the project.
- **Not exhaustive:** in the manual half, fewer objects were outlined than in the AI half. Against COCO's own outlines, the annotated objects of 32 px or more cover 31% (manual) and 54% (AI); found objects overlap COCO's at a median IoU of 0.90 (manual) and 0.92 (AI). Use this as a small demonstration set, not a benchmark.

## Licences

- **Images keep their original licences.**
  - Everyday photos are COCO val2017 images from Flickr, each under its own Creative Commons licence; several are NonCommercial or NoDerivatives. `CREDITS.md` lists every image with its licence and source.
  - The VisA images are CC BY 4.0 (Zou et al., 2022).
- **The annotations made in this project are released under CC BY 4.0.**
- Use the images under the terms of their licences: credit the sources, non-commercial use where required, and no modified copies of NoDerivatives images.

## Sources

- Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV.
- Zou, Y., Jeong, J., Pemula, L., Zhang, D. and Dabeer, O. (2022). SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation (VisA). ECCV. https://github.com/amazon-science/spot-diff
