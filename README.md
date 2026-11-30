# AI-assisted annotation platform

SRH Hochschule Heidelberg, AI-Vision. A web app for annotating images with exact outlines and labels, where AI models help while you work. Any images, your own labels per project, export to COCO or YOLO, split 70/20/10 into train / valid / test.

> **Status (2026-11-30):** the app runs locally and with `docker compose up`, is tested end to end (`app/backend/test_app.py`), and every feature was measured on everyday photos through its own API (`experiments/app-testbench`). The timed manual-vs-assisted test is built into the app and was run on two datasets (`experiments/timed-test`): on 20 everyday photos the AI made each object 2.9× faster (9.4 s vs 27.5 s) at the same accuracy against COCO; on small defects from two held-out VisA products it saved no time (1.1×) but took 2.5× fewer clicks and gave closer outlines. The report is `docs/report.md` / `docs/report.docx`; the exported datasets are `dataset/everyday_20_coco.zip` (20 everyday photos, 58 objects, 43 labels) and `dataset/visa_heldout_10_coco.zip` (10 held-out VisA defect images, 12 defects), both COCO with the 70/20/10 split; the timed-test images and their licences are in `data/timed_test/`. Decisions and their reasons are logged per experiment (`experiments/*/README.md`) and in `docs/app_notes.md`.

**Links:** source code: https://github.com/Yash-Annapure/AI_Vision_project · annotated datasets: https://huggingface.co/datasets/YashAnnapure/ai-vision-annotation-timed-test · models: none trained for release (the pretrained models the app uses are listed in the report, section "Code, data and model availability").

## What the AI does

| | What the person does | What the AI does | Model |
|---|---|---|---|
| **Outline** | Clicks on an object, or drags a box | Turns the click into an exact outline; zooms in on small objects; **Bigger / Smaller** (Tab) steps between a part and the whole object; later clicks refine, and a click on a separate object starts a new one (one Save labels them all; Shift+click adds a separate piece to the same object); **Erase** (E) paints out parts of the outline in progress or of saved objects, like paint (Undo restores); for whole-object projects loose specks are dropped automatically | SAM 2.1 tiny (Meta) |
| **Label** | Picks a label, or confirms the pre-selected one | Suggests the label from the person's own saved examples (no training; learns with every save); shows how often each suggestion was right; pre-selects a label only while it has been reliable; notes "maybe a new label?" for objects unlike any saved label | DINOv2 ViT-S/14 (Meta) |
| **Find my labels** | Presses the button on an image; accepts or rejects what it finds | Looks for objects matching the project's label names from the first image on, before anything is labelled; each one outlined by SAM. Works on everyday objects, not on small defects (`experiments/proposals-look`) | Grounding DINO tiny (IDEA-Research) |
| **Find everything** | Presses "Find everything" on an image; accepts or rejects each suggestion | Suggests objects of any kind with their names (trees, traffic lights, bags, signs…), each outlined by SAM; a name that isn't a label yet becomes one when the object is accepted. Its 4,585 built-in names are cut to about 1,030 real object names (those that are also classes in LVIS, Objects365, Open Images or COCO), since it scores words like "remove" or "sky" higher than real objects. About 0.4 s per image on a CPU after the first press | YOLOE-26s prompt-free (Ultralytics) |
| **Learning loop** | Clicks "Train" in the project's Learning loop tab once at least 8 images are marked done with objects; accepts or rejects proposals | Trains a detector on the project's saved labels in the background, with settings made for a few dozen images (an update after every batch, at least 300 updates, a small fixed learning rate, the backbone frozen); proposes outlines with labels on the other images. With labels new to the model: 11 of 17 objects found on unseen photos after 32 images, 61% of proposals right (Ultralytics' automatic settings: 3 of 17); training about 13 minutes on a laptop CPU, 6.6 on its RTX 3060 GPU with the same result (`experiments/app-testbench`, follow-up 4) | YOLO26n-seg (Ultralytics) |
| **Inspection (optional)** | Uploads images of normal items | Highlights areas that look different, shows the most similar normal image | PatchCore (WideResNet-50 features) |

With AI assistance switched off, the same app offers manual polygon drawing only, so manual and assisted labelling can be compared with nothing else changed. Every action is logged for that comparison.

**Timed test** (project page → Timed test tab): measures how much time the AI saves on your own images. The images still to do are shuffled and come in ABBA order (Manual with AI off and AI assisted, forward then reversed, in blocks of up to 5: the order that gives both modes the same average place), so practice and tiredness affect both modes alike; the first image of each mode is an untimed warm-up. A clock in the annotator counts active time only: a stretch of 30 s or more without mouse or keyboard input is left out whole, as is time with the tab hidden. The test ends after the last image is marked done (or with Stop test), and the tab shows the report: per mode, the total active time, the seconds per object (all active time ÷ objects saved) and the median seconds per image, with 95% bootstrap ranges over images, clicks per object and objects taken from AI suggestions, plus the speed-up. It downloads as Markdown and as per-image and per-object CSV files.

## Scope

The professor clarified on 2026-11-27 that the tool must be general-purpose (any image domain, user-defined labels, AI that helps on new image types and classes). The app was designed and measured on industrial defects (VisA: tiny, faint objects, the hardest case for click-to-outline), and it assumes no dataset: labels come from the person, and both main models are general-purpose. What changed with the pivot, and what is still open, is in `docs/app_notes.md`, together with what each experiment still tells us for any images: the methods (simulated clicks, the replayed work queue, decision rules) and most design choices (zoom for small objects, the box as a fence, learning labels from the person's saves) hold; the numbers and two defaults (the first-mask rule, the new-label threshold) were set on defects and get a cross-domain check.

## Run it

**GPU first, CPU as the fallback.** The app runs its models on an NVIDIA GPU when PyTorch sees one, and on the CPU otherwise (slower, the same results); the top bar shows which ("GPU · …" or "CPU only"), and the server prints it at start.

With Docker:

```
docker compose up --build                                                   # CPU, any machine
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build   # NVIDIA GPU (CUDA 13.2 PyTorch)
```

Open http://localhost:8000. Projects stay in `app_data/` and model weights in `weights/` on your disk (mounted into the container), so they survive restarts and match a local run. The GPU variant needs the NVIDIA driver (and on Linux the NVIDIA Container Toolkit; Docker Desktop on Windows passes the GPU through WSL 2).

Locally, with Python 3.11+ and Node 22 (versions pinned in `app/requirements.txt`; PyTorch is installed first, in the build that fits the machine):

```
python -m venv .venv
.venv/Scripts/pip install setuptools wheel   # Linux/Mac: .venv/bin/pip
# with an NVIDIA GPU (driver for CUDA 13.2 or newer):
.venv/Scripts/pip install torch==2.14.1+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132
# or without one (CPU):
.venv/Scripts/pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install --no-build-isolation -r app/requirements.txt   # sam2 builds against the torch above
cd app/frontend && npm install && npm run build && cd ../..
cd app/backend && ../../.venv/Scripts/python -m uvicorn main:app --port 8000
```

New here? **Try a sample project** (Projects page: five street photos with labels and instructions), and take the short tour each screen offers the first time (the **?** button replays it).

Everything is saved as you work (each object on Save, each image on Done) under `app_data/`. A finished project is exported from its Export tab (COCO or YOLO, split 70/20/10; an image keeps its part across exports). To keep a whole project or move it to another computer: **Download backup** (Export tab, or Back up in the project card's menu) and **Import backup** on the Projects page.

Open http://localhost:8000. Model weights download on first use (SAM 2.1 tiny to `weights/`, DINOv2 and WideResNet-50 through timm from Hugging Face; Grounding DINO, 658 MB, only the first time someone presses "Find my labels"; YOLOE, 38 MB, the first time someone presses "Find everything"). Data is stored under `app_data/`.

## Repository

| Path | What |
|---|---|
| `app/backend/` | `main.py` (API, storage, export), `ai.py` (the three layers, wrapping the experiments' own code), `test_app.py` (end-to-end check), `check_layer3.py` (layer 3 replayed through the API) |
| `app/frontend/` | React app (Vite): projects, labels, annotator |
| `experiments/` | One folder per experiment: question, rule and prediction written before the run, results, figures, decision |
| `docs/` | `app_notes.md` (what the app does and why), layer limitation write-ups, `figures/` |

## Evaluation (reproducible)

Every experiment has a notebook and a `README.md` with its rule, prediction, result and decision. Data: `python experiments/layer1-head-to-head/run.py fetch` downloads the VisA defect images.

| Experiment | Question | Result |
|---|---|---|
| `layer1-head-to-head` | Which click-to-outline model? | SAM 2.1 tiny |
| `layer1-zoom`, `layer1-extras` | Zoom, box tool, filters, tolerant IoU | Zoom with growth cap: mIoU after 5 clicks 0.688 (0.830 forgiving 1 px of edge) |
| `layer2-look`, `layer2-handover`, `layer2-handover2`, `layer2-choice` | Anomaly highlights; can they hand over outlines? | PatchCore tiled: 82% of images handled correctly (balanced between normal and defect images), 76% of defects caught; no automatic outlines |
| `layer3-look`, `layer3-choice` | Can a label be suggested from the outline? | DINOv2 on a zoomed crop: 87% of shown suggestions right per label (replayed work queue) |
| `layer3-variants` | Better averages? A "new label" note? | Plain average kept; the note catches 58% of new labels at 4% false notes |
| `proposals-look` | Can objects be found from the label names alone? | Grounding DINO: 18 of 21 everyday objects found, 1 of 13 defects (a look on 12 photos) |
| `onnx-bench` | Faster on a CPU with ONNX / INT8? | No: ONNX no faster, INT8 slower for SAM and changes answers; PyTorch kept |
| `app-testbench` | Every feature through the app's own API, on everyday photos (COCO) and odd files | Click IoU 0.61 → 0.85 after 5 clicks; box 0.79; Find my labels finds 69% of medium and large objects; label suggestions 85% right; export identical; learning loop weak on labels new to its model. Fixed: TIFF and 16-bit uploads, YOLO `data.yaml`, a training crash closing the app |
| `timed-test` | How much time does the AI save a person, at what accuracy? (in-app timed test, ABBA order, active time) | Everyday photos (COCO): 2.9× faster per object (range 1.6–5.5), IoU against COCO 0.92 vs 0.90; held-out VisA defects: 1.1× (0.8–1.4), 2.5× fewer clicks, IoU 0.73 vs 0.63; one annotator |

## Credits and licences

SAM 2 (Meta, Apache 2.0); DINOv2 (Meta, Apache 2.0); Grounding DINO (IDEA-Research, Apache 2.0) via Hugging Face transformers (Apache 2.0); YOLOE (Wang et al., 2025) via Ultralytics, with the class lists of LVIS, Objects365, Open Images V7 and COCO (shipped with Ultralytics) as its name filter; YOLO26 via Ultralytics (AGPL-3.0: this repository is open source; a closed or commercial deployment needs Ultralytics' Enterprise licence or a swap to RF-DETR, Apache 2.0); timm (Apache 2.0) with torchvision's WideResNet-50 weights (BSD); PatchCore (Roth et al., CVPR 2022, method re-implemented); VisA dataset (Zou et al., ECCV 2022, CC BY 4.0); FastAPI (MIT); React and Vite (MIT); driver.js (MIT, the tours); the sample project's five photos are from COCO, each under CC BY 2.0 (sources in `app/sample/CREDITS.md`); OpenCV (Apache 2.0); NumPy, SciPy, pandas (BSD). No existing annotation tool is forked or wrapped.
