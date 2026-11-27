# Experiment: ONNX / INT8 on the laptop CPU

Status: **decided 2026-11-27: keep PyTorch for both models.**

## Question

My decision 2026-11-27: "onnx/int8 if its giving plausible processing on CPU". The app's two per-interaction models, **SAM 2.1 tiny's image encoder** (once per window it reads; about 1.6 s on the laptop CPU in PyTorch) and **DINOv2 ViT-S/14** (once per label suggestion), run on the person's CPU. Does ONNX Runtime (float32) or ONNX Runtime INT8 (dynamic quantization of the weights) make them clearly faster without changing their answers?

## Setup

- **Laptop CPU** (the stand-in for a grader's machine), 8 threads for every version; exported models in `data/onnx/` (gitignored).
- **Speed:** median seconds per input after 2 warm-up runs. SAM: 8 whole VisA photos (one per product); DINOv2: 24 zoomed crops around pcb4 defects; inputs preprocessed beforehand, so only the model is timed.
- **Same answers:** SAM: the app's first click (deepest point of a defect, smallest of SAM's 3 masks) on PyTorch's reading vs the version's, outline IoU. DINOv2: features averaged inside the outline (what layer 3 compares), cosine with PyTorch's; and layer 3's suggestions on the replayed work queue (pcb4 and macaroni1, 760 defects, 50 orders) against the decided run's features (recomputed PyTorch features must reproduce them first).

## Decision rule (proposed by Claude, confirmed by me 2026-11-27 before the run: "confirm the rule")

Per model and version: **adopt only if at least 1.5× faster than PyTorch and the answers match**: SAM outlines mean IoU ≥ 0.98 with PyTorch's; DINOv2 features mean cosine ≥ 0.99 and layer 3's suggestions the same on ≥ 99% of the replay. Otherwise keep PyTorch.

## Prediction (mine, before the run, 2026-11-27)

"it will be mid-high in terms of processing speed" (read by Claude as: a moderate-to-large speed-up, enough to pass the 1.5× bar; to confirm).

## How to run (laptop)

`pip install onnx onnxruntime`, then run `onnx_bench.ipynb` (exports once, then about 10 minutes, most of it the replay). Writes `results.md`, `results.csv`, `docs/figures/onnx_bench.png`.

## Result (laptop CPU, AMD Ryzen 7 5800H, 2026-11-27)

Full tables in `results.md`; figure `docs/figures/onnx_bench.png`. Recomputed PyTorch features reproduced the decided run on 100% of 37,350 suggestions, so the comparison is sound.

| Median seconds per input | PyTorch | ONNX | INT8 |
|---|---|---|---|
| SAM 2.1 tiny image encoder (8 photos) | 1.47 | 1.57 (0.94×) | 1.67 (0.88×) |
| DINOv2 ViT-S/14 (24 crops) | 0.26 | 0.26 (0.99×) | 0.22 (1.20×) |

| Same answers? | ONNX | INT8 |
|---|---|---|
| SAM: outline IoU with PyTorch's, mean (worst) | 1.000 (1.000) | 0.941 (0.910) |
| DINOv2: feature cosine, mean (worst) | 1.0000 (1.0000) | 0.9831 (0.9663) |
| Layer 3 replay: suggestions unchanged | 100.00% | 98.28% |

- **Rule outcome: keep PyTorch for both models.** ONNX gives exactly the same answers but no speed (0.94× and 0.99×); INT8 is slower for SAM (0.88×), only 1.20× faster for DINOv2, and changes answers (SAM outlines 0.94 IoU, 1.7% of suggestions different), so it fails both conditions.
- **Why, likely:** PyTorch on a CPU already runs optimised kernels (oneDNN), so ONNX Runtime has little to add in float32; INT8 pays off mainly on CPUs with dot-product instructions for 8-bit numbers (VNNI), which this Zen 3 laptop lacks; a measurement study found INT8 helped on CPUs with such instructions and hurt on those without (`report_notes.md`, research 2026-11-27).
- **Against my prediction** ("mid-high in terms of processing speed"): no speed-up at all in float32, and INT8's gain was small and not worth its changed answers.
- **Decision (mine, 2026-11-27):** "confirm keep pytorch, delete the onnx files". The exported models (243 MB in `data/onnx/`) are deleted; `bench.py` re-exports them if the benchmark is run again.
