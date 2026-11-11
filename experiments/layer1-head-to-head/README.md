# Experiment: layer 1 head-to-head (click → mask)

Status: **rule written, not run yet.** The result section is filled in only after the run.

## Question

Which click-to-mask model should layer 1 use? We want the best outline quality for the least clicking, at a speed that feels instant on an ordinary CPU.

## Prediction (written before the run)

_To be filled in by me before anything runs:_
- Quality (1-click IoU) per model:
- CPU speed (time to open one image):
- Does the smallest-mask trick help, hurt, or make no difference?

## Models

All four are Apache 2.0. Weights are downloaded into `weights/` (git-ignored).

| Name | Checkpoint |
|---|---|
| SAM 2.1 tiny | `sam2.1_hiera_tiny.pt` (dl.fbaipublicfiles.com/segment_anything_2/092824/) |
| SAM 2.1 small | `sam2.1_hiera_small.pt` (same place) |
| MobileSAM | `mobile_sam.pt` (github.com/ChaoningZhang/MobileSAM, weights/) |
| EfficientViT-SAM L0 | `efficientvit_sam_l0.pt` (huggingface.co/mit-han-lab/efficientvit-sam) |

If a model can't be installed on a machine, it is dropped for that machine and the reason is written here.

## Data

- VisA, defect ("anomaly") images only: every image in each product's `Data/Images/Anomaly` folder (the same 100 per product that VisA's own index `split_csv/1cls.csv` lists).
- **Held out, never used here:** Fryum and Pipe fryum. They stay untouched until the final unseen-product test.
- Used: the other 10 products (PCB1–4, Macaroni1–2, Capsules, Candles, Cashew, Chewing gum), all of their defect images (~1,000).
- One test case = one connected defect region of one defect type (VisA masks store a defect-type id per pixel). Regions smaller than 16 pixels are skipped as noise, and the number skipped is reported.

## Protocol

Based on the standard interactive-segmentation protocol (NoC with a 20-click cap), the SAM papers, and RClicks. Sources are in `report_notes.md`.

1. **First click:** a positive click at the deepest point inside the defect (the point farthest from its edge). This is not the geometric centre, which can fall outside C-shaped regions.
2. **First-click mask choice:** each model returns 3 candidate masks. We record three rules: *most confident* (SAM's default), *smallest*, and *best-of-3* (an upper bound that cheats by looking at the answer).
3. **Later clicks:** each goes at the deepest point of the biggest mistake. It's positive if part of the defect is missing, negative if extra area is included. Only one mask is used from then on, and the previous mask is fed back in (SAM's own method). Up to 20 clicks; this is run for both the *most confident* and *smallest* first-click rules. A sequence stops early once it reaches 90% and at least 5 clicks are done (enough for NoC@85/90 and mIoU@1/3/5), or when the mask is already perfect.
4. **Click-position robustness:** 5 extra first clicks per defect at random points inside it (fixed seed), scoring the 1-click IoU. Real users don't hit the exact centre.
5. **Per-defect extras:** defect size (as a share of the image) and a contrast score (colour difference in CIELAB between the defect and a thin ring of pixels around it).
6. **Where it runs:** quality on the data lab GPU, in float32 so results match the CPU. Timing on my laptop's CPU (AMD Ryzen 7 5800H, 8 cores, 8 threads), on the same 30 images for every model: images 000–002 of each of the 10 products. Before trusting the GPU numbers, the 1-click IoU on those 30 images is compared between the laptop CPU and the data-lab GPU, and they must match.
7. **Timing method:** each model runs in a fresh process. Weights are downloaded before the clock starts; model loading (cold start) is timed separately; 3 warm-up runs on the first image are not recorded; then the time to open each image (encoder) and the time per click (decoder, 5 clicks per image) are recorded; we report the median and the 90th percentile, plus peak memory.
8. **Safety checks:** `selftest` checks the click logic on made-up shapes; `smoke` makes every model click one real defect before the long run; loading stops with an error if a photo carries an EXIF rotation tag (it would no longer line up with its mask).

## Measures (what each number means)

| Measure | Meaning |
|---|---|
| 1-click IoU | How well the outline matches the correct one after one click. 1.0 = perfect, 0 = no overlap |
| mIoU @ 1 / 3 / 5 clicks | Average outline quality after that many clicks. Shows how fast each model gets good |
| NoC@85 / NoC@90 | Average number of clicks needed to reach 85% / 90% overlap. Fewer = less work for the person |
| NoF@90 | Share of defects that never reach 90% within 20 clicks. These are the hopeless cases, where a person would draw by hand |
| Robust 1-click IoU | 1-click IoU averaged over 5 random click positions. Shows how forgiving a model is of imprecise clicks |
| Open time | Seconds to prepare one image on the laptop CPU (happens once per image) |
| Click time | Seconds from click to mask on the laptop CPU (happens on every click) |
| Peak memory | The most RAM the model used. Matters on 8–16 GB office and factory PCs |

## Statistics

The same defects are used for every model, so models are compared **in pairs, defect by defect** on NoC@90 (the decision metric): the difference with a 95% bootstrap confidence interval (resampling whole images, 5,000 resamples), a Wilcoxon signed-rank test with Holm correction across the model pairs, and win/loss/tie counts. Breakdowns by product, defect type and defect size (< 0.1%, 0.1–1%, > 1% of the image), plus IoU against the contrast score.

## Decision rule (draft, to confirm before the run)

Response-time limits from usability research: 0.1 s feels instant, 1 s keeps the user's flow, 10 s loses their attention (Nielsen 1993, based on Miller 1968 and Card et al. 1991).

1. **Speed gate:** drop any model whose median click time on the laptop CPU is over 1 s, or whose median open time is over 10 s.
2. **Quality:** of the rest, the model with the lowest NoC@90 (first mask chosen the default way, *most confident*) is the provisional winner.
3. **Prefer faster when it costs little:** if a model with a lower median open time has a NoC@90 within 10% of the winner's and isn't significantly worse (Holm-corrected p ≥ 0.05), it wins instead; if several qualify, the fastest one. "Faster" means open time, because all four models use almost the same click decoder, so click times will be close.
4. The smallest-mask trick is judged separately, as a UI choice (section 1 and 2b of the results), not as part of the model choice.
5. `run.py summarize` applies this rule mechanically. I confirm or overrule it after reading the results, and write down why.

## Not included (and why)

- Boundary IoU: our defects are small, so plain IoU already reacts to their edges.
- RClicks' full click model: heavy to set up. Step 4 covers click imprecision cheaply.
- Thread-count sweeps: one fixed, reported setting is enough.
- Zoom/crop test: a separate, later test if small defects turn out to fail.

## How to run

Order: `selftest` → `fetch` → `smoke` → `quality` (data lab) → `timing` (laptop) → `summarize`. Run from the repo root. `fetch` streams the 1.9 GB VisA archive and keeps only the defect images and masks of the 10 products we use, so no big file lands on disk. Weights go to `weights/`, data to `data/`; both are git-ignored.

Install notes:
- The model packages are installed with `--no-build-isolation`, so SAM 2's build reuses the torch we already installed instead of downloading another one.
- EfficientViT gets `--no-deps`, because its full dependency list pulls in diffusion, wandb and gradio packages that the SAM part never uses.
- `SAM2_BUILD_CUDA=0` skips an optional CUDA extension.

**Data lab (quality, GPU; JupyterLab terminal).** Work in `/home/jovyan/vault`, since the home folder sits on the container's temporary disk. Get the code there one of two ways:
- clone the (private) repo with a read-only GitHub token: `git clone https://github.com/Yash-Annapure/AI_Vision_project.git`, then `git pull` for updates;
- or upload `run.py`, `requirements.txt` and `README.md` into `AI_Vision_project/experiments/layer1-head-to-head/` with the Jupyter file browser.

```bash
cd /home/jovyan/vault/AI_Vision_project
export UV_CACHE_DIR=$PWD/.cache/uv
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -r experiments/layer1-head-to-head/requirements.txt
SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation git+https://github.com/facebookresearch/sam2.git \
    git+https://github.com/ChaoningZhang/MobileSAM.git git+https://github.com/facebookresearch/segment-anything.git
uv pip install --no-deps git+https://github.com/mit-han-lab/efficientvit.git
uv pip freeze > experiments/layer1-head-to-head/env_datalab.txt
python experiments/layer1-head-to-head/run.py selftest
python experiments/layer1-head-to-head/run.py fetch
python experiments/layer1-head-to-head/run.py smoke --device cuda
# only after my prediction is in this README:
nohup python experiments/layer1-head-to-head/run.py quality --device cuda > quality.log 2>&1 &
tail -f quality.log    # Ctrl+C stops watching, not the run
```

`nohup … &` keeps the run going if the browser tab closes. Finished models are skipped on a rerun, so a crash only costs the current model. Afterwards, download `quality_*.csv` and `env_datalab.txt` into this folder on the laptop.

**Laptop (timing, CPU only, PowerShell, from the repo root).** Everything stays in git-ignored folders inside the repo, including the uv cache:

```
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv venv .venv --python 3.11
.venv\Scripts\activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r experiments/layer1-head-to-head/requirements.txt
$env:SAM2_BUILD_CUDA = "0"; uv pip install --no-build-isolation git+https://github.com/facebookresearch/sam2.git git+https://github.com/ChaoningZhang/MobileSAM.git git+https://github.com/facebookresearch/segment-anything.git
uv pip install --no-deps git+https://github.com/mit-han-lab/efficientvit.git
uv pip freeze > experiments/layer1-head-to-head/env_laptop.txt
python experiments/layer1-head-to-head/run.py fetch --timing-only
python experiments/layer1-head-to-head/run.py smoke --device cpu
python experiments/layer1-head-to-head/run.py timing --threads 8
```

Then copy the `quality_*.csv` files from the data lab into this folder and, still inside the environment, run `python experiments/layer1-head-to-head/run.py summarize`.

Clean-up only after that (summarize needs the environment): `deactivate; Remove-Item -Recurse -Force .venv, .cache, data, weights`

## Result

_Filled in after the run._
