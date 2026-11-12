# Experiment: layer 1 head-to-head (click → mask)

Status: **done (2026-11-12). Decision: SAM 2.1 tiny.** See "Result" at the bottom; full tables in `results.md`.

## Question

Which click-to-mask model should layer 1 use? We want the best outline quality for the least clicking, at a speed that feels instant on an ordinary CPU.

## Prediction (written before the run, 2026-11-11)

What I had seen when writing this: one defect in the pipeline check (candle/000: first-click IoU 0.01–0.53, roughly 0.5–0.7 after 5 clicks) and my own tries in the Segment Anything (SAM 3) web demo.

- **First click:** I think first click quality is going to be decent, roughly 0.3 to 0.8, because the model sam2.1.tiny we are using was able to identify the defect approximately.
- **After 5 clicks (mIoU@5):** detection quality would not improve that much, but the detection of the whole object mask may have very slight improvement. The mIoU will be around 0.6 to 0.8, because when I tested SAM3 it was able to achieve that. Obviously I don't expect that from these models, but from at least SAM2.
- **Speed on my laptop:** might be a few seconds, maybe up to 5–6 seconds, mainly because it will depend on the model size.
- **Smallest-mask trick:** picking the smallest mask will definitely help us narrow down the defect area, BUT it might need adjustment; we'll have to see.

## Models

All four are Apache 2.0. Weights are downloaded into `weights/` (git-ignored).

| Name | Checkpoint |
|---|---|
| SAM 2.1 tiny | `sam2.1_hiera_tiny.pt` (dl.fbaipublicfiles.com/segment_anything_2/092824/; laptop: huggingface.co/facebook/sam2.1-hiera-tiny) |
| SAM 2.1 small | `sam2.1_hiera_small.pt` (same two places, `sam2.1-hiera-small`) |
| MobileSAM | `mobile_sam.pt` (github.com/ChaoningZhang/MobileSAM, weights/) |
| EfficientViT-SAM L0 | `efficientvit_sam_l0.pt` (huggingface.co/mit-han-lab/efficientvit-sam) |

If a model can't be installed on a machine, it is dropped for that machine and the reason is written here.

The certificate of dl.fbaipublicfiles.com expired on 2026-11-11, after the data lab had downloaded the SAM 2.1 weights and before the laptop did. The laptop takes them from Meta's own Hugging Face pages instead. The files are the same: SHA-256 `7402e0d8…34be69` (tiny) and `6d1aa6f3…c4d38` (small), the same on the data lab (`sha256sum`) and in Hugging Face's file list.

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
| mIoU @ 1 / 3 / 5 clicks | Average outline quality after that many clicks. Shows how fast each model gets good. **mIoU@5 is the main measure** (see "Change before the run") |
| NoC@85 / NoC@90 | Average number of clicks needed to reach 85% / 90% overlap. Fewer = less work for the person |
| NoF@90 | Share of defects that never reach 90% within 20 clicks. These are the hopeless cases, where a person would draw by hand |
| Robust 1-click IoU | 1-click IoU averaged over 5 random click positions. Shows how forgiving a model is of imprecise clicks |
| Open time | Seconds to prepare one image on the laptop CPU (happens once per image) |
| Click time | Seconds from click to mask on the laptop CPU (happens on every click) |
| Peak memory | The most RAM the model used. Matters on 8–16 GB office and factory PCs |

## Statistics

The same defects are used for every model, so models are compared **in pairs, defect by defect** on mIoU@5 (the decision metric): the difference with a 95% bootstrap confidence interval (resampling whole images, 5,000 resamples), a Wilcoxon signed-rank test with Holm correction across the model pairs, and win/loss/tie counts. Breakdowns by product, defect type and defect size (< 0.1%, 0.1–1%, > 1% of the image), plus IoU against the contrast score.

## Decision rule (fixed 2026-11-11, before the run)

I favour speed. The 0.02 margin in step 3 stands unless I change it **before** the results are opened (step 8); after that it stays as written. Because I favour speed, the summary also shows the outcome with a **0.05** margin, as a second view (also fixed before the run). The 0.02 outcome is the official one; if the two disagree, I say which I follow and why.

Response-time limits from usability research: 0.1 s feels instant, 1 s keeps the user's flow, 10 s loses their attention (Nielsen 1993, based on Miller 1968 and Card et al. 1991).

1. **Speed gate:** drop any model whose median click time on the laptop CPU is over 1 s, or whose median open time is over 10 s.
2. **Quality:** of the rest, the model with the highest mIoU@5 (first mask chosen the default way, *most confident*) is the provisional winner.
3. **Prefer faster when it costs little:** if a model with a lower median open time has an mIoU@5 at most 0.02 lower than the winner's and isn't significantly worse (Holm-corrected p ≥ 0.05), it wins instead; if several qualify, the fastest one. "Faster" means open time, because all four models use almost the same click decoder, so click times will be close.
4. The smallest-mask trick is judged separately, as a UI choice (section 1 and 2b of the results), not as part of the model choice.
5. `run.py summarize` applies this rule mechanically. I confirm or overrule it after reading the results, and write down why.

## Not included (and why)

- Boundary IoU: our defects are small, so plain IoU already reacts to their edges.
- RClicks' full click model: heavy to set up. Step 4 covers click imprecision cheaply.
- Thread-count sweeps: one fixed, reported setting is enough.
- Zoom/crop test: planned as the follow-up experiment (see below).

## Change before the run (2026-11-11)

**What changed:** the main measure moved from NoC@90 to **mIoU@5** (outline quality after 5 clicks). NoC@85, NoC@90 and NoF@90 are still reported.

**Why:** the pipeline check (step 5b) ran every model on one defect, candle/000 "Chunk Of Wax Missing", about 1,000 px. The pipeline was correct, but with 20 simulated clicks every model plateaued at IoU 0.67–0.79 and never reached 0.90. These models compute masks on a 256×256 grid and scale them up, so the edges of a defect a few dozen pixels across land a few pixels off, which caps IoU near 0.8. If most VisA defects are that small, NoC@90 would read "20 clicks" for nearly every defect and every model, and couldn't separate them. mIoU@5 always gives a meaningful number.

**What was seen before deciding:** only that one defect, for the pipeline check. No other results. The decision rule (steps 2–3) was changed to match, before any long run.

**Follow-up (decided at the same time):** a separate zoom experiment. The model runs on a zoomed-in crop around the click, the way an annotator zooms in, to test whether it raises the ceiling for small defects. It gets its own rule and README.

## How to run

Everything runs from the notebook `layer1_head_to_head.ipynb` next to this file. Its cells call `run.py`, and each step has a short explanation. The same steps also work from a terminal once the packages are installed (`python run.py <step>`, see the top of `run.py`). Weights go to `weights/`, photos to `data/`, caches to `.cache/`; all are git-ignored.

**Data lab (quality, GPU).**
1. Work in `/home/jovyan/vault`, because the home folder sits on the container's temporary disk.
2. Clone the private repo with a read-only GitHub token: `git clone https://github.com/Yash-Annapure/AI_Vision_project.git`. Later, `git pull` brings in updates.
3. In a JupyterLab terminal, run `bash server_setup.sh` from the repo root. Run it again after every server restart. It makes this project's own environment and the **Python (ai-vision)** kernel, and the first time it asks for your GitHub token (see the comments in the script).
4. Open the notebook with the **Python (ai-vision)** kernel, set `MACHINE = "datalab"`, and run steps 1–6.

This project doesn't share the old Deep-learning kernel: that project runs `uv sync`, which deletes any package not in its own list, so it would remove ours. Afterwards, download `quality_*.csv` and `env_datalab.txt` into this folder on the laptop (or commit and push them from the server).

**Laptop (timing, CPU).** One-time setup in PowerShell from the repo root. Everything stays inside the repo's git-ignored folders:

```
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv venv .venv --python 3.11 --seed
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv ipykernel
```

Then open the notebook in VS Code, pick the `.venv` kernel, set `MACHINE = "laptop"`, and run steps 1–5, 7 and 8.

Clean-up after the summary: `Remove-Item -Recurse -Force .venv, .cache, data, weights`

## Result

Quality on the data lab GPU (all 2,623 defect regions, 998 photos), speed on the laptop CPU (30 photos). Full tables: `results.md`.

| Model | 1st click (most confident) | 1st click (smallest) | **mIoU@5** [95% range] | Open a photo | Each click | Peak RAM |
|---|---|---|---|---|---|---|
| **SAM 2.1 tiny** | 0.31 | 0.33 | **0.539** [0.511, 0.566] | 1.62 s | 0.06 s | 1.1 GB |
| EfficientViT-SAM L0 | 0.14 | 0.32 | 0.523 [0.505, 0.541] | 0.42 s | 0.06 s | 0.7 GB |
| SAM 2.1 small | 0.29 | 0.33 | 0.506 [0.475, 0.536] | 1.93 s | 0.06 s | 1.2 GB |
| MobileSAM | 0.17 | 0.29 | 0.505 [0.481, 0.529] | 0.94 s | 0.06 s | 0.9 GB |

- **Check:** the 1-click IoU on the 58 defects in the 30 timing photos is identical on the laptop CPU and the data-lab GPU (difference 0.000 for every model), so the quality numbers hold on the laptop.
- **Rule outcome:** all four pass the speed gate. SAM 2.1 tiny has the highest mIoU@5, and every other model is significantly worse than it (Holm p < 0.05), so it wins with both the 0.02 and the 0.05 margin.
- **Smallest-mask trick:** helps every model's first click, most of all EfficientViT (0.14 → 0.32) and MobileSAM; small gain for SAM 2.1.
- **Where all models struggle:** small defects (68% are under 0.1% of the photo; mIoU@5 about 0.44 vs about 0.82 above 1%), thin or speckled types (Small Cracks 0.17), and low contrast. 77–85% of defects never reach 90% within 20 clicks. This is what the zoom follow-up targets.
- **Failure cases** (SAM 2.1 tiny, the 8 worst first clicks, `docs/figures/layer1_failures_sam2.1-tiny.png`): all 8 are thin, faint, tiny scratches or melt spots, a few pixels wide (about one cell of the model's mask grid), on macaroni1 and PCB1–4. Two patterns: the model outlines the most visible thing next to the click (a chip on the macaroni, a connector, a printed character), or the whole board. Clicking doesn't rescue them: 0.00–0.42 after 5 clicks.
- **Skipped pieces:** 16,437 pieces under 16 px, together 0.28% of all defect area; 85% sit within 2 px of a tested region (crumbly mask edges, mostly capsules). Macaroni2 has speck-cloud annotations (4.45% of its area skipped; photos 072 and 084 have no piece ≥ 16 px).

**Against my prediction:** first click (0.14–0.31) and mIoU@5 (0.51–0.54) came in below my ranges (0.3–0.8 and 0.6–0.8). I expected extra clicks not to help much, but they help a lot (tiny 0.31 → 0.54 after 5). The smallest-mask trick did help, as I expected. Speed was much faster than my guess of a few seconds: clicks take 0.06 s, opening a photo 0.4–1.9 s.

**Decision (mine, 2026-11-12): SAM 2.1 tiny, confirming the rule.** The pros far outweigh the cons, and the cons are manageable. It has what I was looking for: decent performance with minimal processing time. The tension I weighed: EfficientViT opens photos 4× faster and is only 0.016 lower after 5 clicks, but it is significantly worse, and its default first click is half as good. Tiny's 1.6 s open happens once per photo, not per click, and the app can prepare the next photo in the background.
