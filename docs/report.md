---
title: "Project Report"
subtitle: "An AI-assisted image annotation platform"
---

## Abstract

This project builds a web app for annotating images with exact outlines and labels, where AI models help while a person works. A user creates a project, uploads any images, names their own labels and annotates. A click on an object becomes an outline, a label is suggested from the person's own earlier saves, and two buttons propose objects before anything is drawn. The finished set exports to COCO or YOLO with a fixed 70/20/10 split.

The app was first designed for industrial defects (the VisA dataset), the hardest case for click-to-outline: tiny, faint objects. On 27 November the brief was clarified to a general-purpose platform. Every model in the app is general-purpose and no code assumed VisA, so the defects stayed as the in-depth test case and everyday photos (COCO) became the check that the platform generalises.

Every design choice went through a rule written before its result was known. Twelve experiments on 2,623 VisA defects chose SAM 2.1 tiny for outlines (0.539 IoU after 5 clicks, 0.06 s per click on a laptop CPU), added a zoom for small objects (0.553 to 0.688), and chose DINOv2 for label suggestions (87% of shown suggestions right per label). Anomaly heatmaps could not hand reliable outlines to SAM (no rule reached 70% near-correct), so that idea was dropped. On everyday photos, a click reaches 0.85 IoU after 5 clicks and label suggestions are 85% right.

A timed test inside the app compares manual drawing with AI assistance on the same person, in ABBA order with active time only. On 20 everyday photos, AI assistance made each object 2.9 times faster (9.4 against 27.5 seconds; range 1.6 to 5.5) while producing twice as many objects, with outlines as close to COCO's as hand-drawn ones (IoU 0.92 against 0.90). On small defects from two held-out VisA products it saved no time (1.1 times, range 0.8 to 1.4) but took 2.5 times fewer clicks and gave closer outlines (0.73 against 0.63). One annotator ran both tests, so they show the size of the effect on these images.

## Code, data and model availability

1. **Source code (GitHub):** https://github.com/Yash-Annapure/AI_Vision_project. The app (`app/`), every experiment with its notebook, rule and results (`experiments/`), and this report (`docs/`). `docker compose up` starts the app on any machine (CPU); a second compose file adds an NVIDIA GPU. The end-to-end test is `app/backend/test_app.py`, and Appendix B lists the file behind every number in this report.
2. **Annotated datasets (Hugging Face):** https://huggingface.co/datasets/YashAnnapure/ai-vision-annotation-timed-test, the two datasets annotated in the timed test, in COCO format: 20 everyday photos (58 objects, 43 labels) and 10 held-out VisA defect images (12 defects). The same files are in the repository under `dataset/`, with the source images and each image's licence under `data/timed_test/`.
3. **Models (Hugging Face):** no model was trained for release. The learning loop trains a detector inside each project on that project's own labels, so there is nothing general to publish. The app uses these pretrained models, downloaded on first use:
    - SAM 2.1 tiny (outlines): https://huggingface.co/facebook/sam2.1-hiera-tiny (Apache 2.0)
    - DINOv2 ViT-S/14 (label suggestions): https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m (Apache 2.0)
    - Grounding DINO tiny (Find my labels): https://huggingface.co/IDEA-Research/grounding-dino-tiny (Apache 2.0)
    - YOLOE-26s prompt-free (Find everything) and YOLO26n-seg (learning loop): Ultralytics, https://docs.ultralytics.com/models/yoloe/ and https://docs.ultralytics.com/models/yolo26/ (AGPL-3.0)
    - WideResNet-50 (optional inspection, PatchCore): https://huggingface.co/timm/wide_resnet50_2.tv_in1k (BSD)

Data used in the experiments: VisA (Zou et al., 2022; CC BY 4.0), downloaded by `python experiments/layer1-head-to-head/run.py fetch`, and COCO val2017 (Lin et al., 2014).

## 1. Introduction

### 1.1 Task

Training a segmentation model needs many images with exact outlines, and drawing them by hand is slow: a careful COCO polygon took about 79 seconds per object (Lin et al., 2014, as cited by Cheng et al., 2021). The task of this project is a tool that makes that work faster without making it worse: the person stays in charge of every outline and label, and the AI does the slow part, tracing edges.

The course brief asks for a general platform: any image domain, labels defined by the user per project, and AI assistance that still helps on new image types and new classes. The deliverables are the app (with a README and `docker compose up`), evaluation scripts, a demo video and one exported annotated dataset.

### 1.2 Research questions

1. Which click-to-outline model gives good outlines fast enough on a laptop CPU, and what helps it on small objects?
2. Can the app suggest the right label from the person's own saves, without training a model?
3. Can the AI propose objects before anything is drawn, from an anomaly heatmap, from the label names, or from a detector trained on the project?
4. Do the choices made on industrial defects hold on everyday photos?
5. How much time does AI assistance save a person, and at what accuracy, on everyday photos and on small defects?

### 1.3 Contributions

- A working annotation platform (FastAPI and React, Docker for CPU and GPU) with projects, per-project labels and instructions, outline by click or box, label suggestions, two ways of finding objects, a learning loop, export, backup and a built-in timed test.
- Twelve experiments on VisA with rules written before each run, most of them reported with the idea that failed (heatmap handover, view filters, mask clean-up, ONNX and INT8).
- A test bench that runs every AI feature through the app's own API on everyday photos and odd files, which found and fixed four real problems.
- A timed manual-versus-assisted test built into the app, with ABBA ordering, untimed warm-ups, active time and a downloadable report, run on two datasets with one written rule each.

## 2. Data

### 2.1 Industrial defects: VisA

VisA (Zou et al., 2022) has 10,821 high-resolution photos of 12 products (PCBs, capsules, candles, macaroni, cashews, chewing gum and fryums), 1,200 of them with defects outlined pixel by pixel. The defects are small: 68% cover less than 0.1% of the photo. Fryum and pipe fryum were held out and touched by no decision; the experiments used the other 10 products. The masks were split into regions, one per connected piece of each defect type; pieces under 16 pixels were skipped (0.28% of all defect area). This gives 2,623 defect regions on 998 photos for layer 1, and 1,500 photos with their normal images for layer 2.

### 2.2 Everyday photos: COCO

For the check on everyday images, the test bench used photos from COCO val2017 (Lin et al., 2014) whose licence allows sharing, with their outlines: 102 objects for click and box, 30 photos for finding objects and label suggestions, and cats and dogs for the learning loop. Odd files (TIFF, 16-bit, an 8000 by 6000 image and four broken files) tested the upload path.

### 2.3 Timed-test sets

Two sets, one per kind of data, each with its own written rule (Section 3.4):

| Set | Images | How they were picked | Objects to outline |
|---|---|---|---|
| Everyday photos (COCO val2017) | 20 | From 60 photos: 8 left out because they would decide the time alone (2 crowd photos, 4 with more than 12 objects, 2 with nothing of 32 px); then each next photo adds the most new object categories per object to outline | 44 of 52 categories, 65 objects of 32 px or more |
| VisA defects | 10 | One per product: the defect image with 1 to 3 regions whose total defect area is closest to the product's median | 20 defect regions, 48 to 10,161 px |

Picking by content covered all 52 categories in a 30-photo set, against 40 for a random 30 (36 to 44 in 2,000 draws); picking by visual difference alone covered only 42.

## 3. Method

### 3.1 How the AI helps

The app has three layers, designed for defects and kept for any images, plus two general features added after the scope clarification.

| Feature | What the person does | What the AI does | Model |
|---|---|---|---|
| Outline (layer 1) | Clicks an object, or drags a box | Turns the click into an exact outline; zooms in on small objects; Tab steps between a part and the whole object; later clicks refine it | SAM 2.1 tiny (Ravi et al., 2024) |
| Label (layer 3) | Picks a label or confirms the pre-selected one | Ranks the labels by closeness to the person's saved examples of each; pre-selects only while it has been reliable; notes "maybe a new label?" | DINOv2 ViT-S/14 (Oquab et al., 2023) |
| Find my labels | Presses a button; accepts or rejects each find | Looks for objects matching the project's label names, each outlined by SAM | Grounding DINO tiny (Liu et al., 2023) |
| Find everything | Presses a button; accepts or rejects each suggestion | Suggests objects of any kind with their names; a new name becomes a label when accepted | YOLOE-26s prompt-free (Wang et al., 2025) |
| Learning loop | Trains once 8 images are done | Trains a detector on the project's own labels and proposes outlines on the other images | YOLO26n-seg (Ultralytics) |
| Inspection (layer 2, optional) | Uploads images of normal items | Highlights areas that look different from normal | PatchCore (Roth et al., 2022) |

With AI assistance off, the same app offers manual polygon drawing only, so the two ways of working differ in one thing.

### 3.2 Simulated clicks and the work queue

Layer 1 was evaluated without people by simulating them: the first click goes to the deepest point of the true outline, and each next click goes to the centre of the largest wrong area, positive if it was missed and negative if it was added. The score is IoU (overlap of the outline with the true one, 1 = identical) after each click; mIoU@5 is the mean after 5 clicks.

Layer 3 was evaluated by replaying the real work: defects arrive in a shuffled queue, each suggestion is scored before the defect is saved, and then the saved defect joins the examples. This is test-then-train, the way a person meets objects, and it avoids the leak of a fixed train and test split where every label has examples from the start.

### 3.3 Decision rules

Every experiment's README holds its question, a prediction and a decision rule written before the run, and the result after it. Three rules recur. An aid has to be right at least 70% of the time, because below that it does more harm than good (Wickens and Dixon, 2007). When the simpler of two options is within 5 points of the better one (lower end of the 95% range of the paired difference), the simpler one wins. Results are keyed by product, photo and region, and the keys are checked for uniqueness before pooling, since photo names repeat across products. A tweak made after a result is labelled as such and checked on data it was not tuned on.

### 3.4 Timed test

The timed test is built into the app (project page, Timed test tab), so it measures the real tool rather than a simulation. One person annotates in both modes, on different images of the same set. Each image is annotated once, because a second pass over the same image would be faster from memory.

The images are shuffled, and the modes run in ABBA order: forward, then reversed. The app picks the largest block, from 5 down to 1, that gives both modes the same number of images and the same average place in the sequence, so steady practice and tiredness fall on both modes alike (reverse counterbalancing; CASRAI). The everyday set runs in blocks of 5 (Manual, AI, AI, Manual), with average places of 11.6 and 11.0; the VisA set runs in blocks of 1, with 6.5 and 6.5. The first image of each mode is a warm-up and is not timed.

The clock counts active time only. A stretch of 30 seconds or more without mouse or keyboard input is dropped whole, as is time with the tab hidden, the way time trackers discard idle stretches. The person stays silent during the test, since thinking aloud made tasks about 37% slower in Hertzum et al. (2009).

Each dataset has one written rule, the same in both modes and shown in the annotator. The large datasets choose their level of detail on purpose: COCO labels every instance up to a crowd cap, KITTI does not score objects under 25 pixels, and Cityscapes has a fine level (over 1.5 hours per image) and a coarse one (under 7 minutes). The everyday photos follow COCO's style: every object the person can name of at least about 32 pixels, things rather than surfaces, each object on its own, and at most 10 alike in a group. The VisA defects follow the style of MVTec AD and VisA: every defect however small, pixel-exact. The everyday project uses the Whole objects setting, where a first click keeps SAM's most confident mask; the VisA project uses Small details, which keeps the smallest mask, as tuned on defects in layer 1.

The report leaves the warm-ups out and gives, per mode, the total active time, the seconds per object (all active time divided by the objects saved) and the median seconds per image, with 95% bootstrap ranges over images, clicks per object, and how many objects were taken from AI suggestions or rejected. The speed-up per object is the manual seconds per object divided by the AI seconds per object; per image it is the ratio of the medians. Accuracy is checked afterwards: each saved outline is paired with at most one ground-truth object, best IoU first, and an object counts as found at IoU 0.5 or more. Only objects the rule asks for count. On outlines copied from COCO itself, this check found all 43 at a median IoU of 0.97, which is the ceiling for the same polygon drawn twice.

## 4. Experiments

All runs on VisA used the data lab GPU for quality and the laptop CPU (AMD Ryzen 7 5800H) for speed.

### 4.1 Which click-to-outline model

Four promptable segmentation models were compared on all 2,623 defect regions with the same simulated clicks, and timed on the laptop CPU.

| Model | IoU, 1st click | mIoU@5 [95% range] | Open a photo | Each click | Peak memory |
|---|---|---|---|---|---|
| **SAM 2.1 tiny** | 0.31 | **0.539** [0.511, 0.566] | 1.62 s | 0.06 s | 1.1 GB |
| EfficientViT-SAM L0 | 0.14 | 0.523 [0.505, 0.541] | 0.42 s | 0.06 s | 0.7 GB |
| SAM 2.1 small | 0.29 | 0.506 [0.475, 0.536] | 1.93 s | 0.06 s | 1.2 GB |
| MobileSAM | 0.17 | 0.505 [0.481, 0.529] | 0.94 s | 0.06 s | 0.9 GB |

*IoU: how much the outline overlaps the true one (1 = identical). mIoU@5: the average after 5 clicks. Open a photo: the one-time model pass when a photo opens.*

![Figure 1: Outline quality after 5 clicks per model on VisA defects, with 95% ranges.](figures/layer1_miou5.png){width=85%}

SAM 2.1 tiny was chosen by the rule. EfficientViT opens photos 4 times faster and is only 0.016 lower after 5 clicks, but its default first click is half as good, and the 1.6-second open happens once per photo, not per click, so the app can prepare the next photo in the background. My prediction was too optimistic: first clicks (0.14 to 0.31) and mIoU@5 (0.51 to 0.54) came in below my ranges (0.3 to 0.8 and 0.6 to 0.8), and extra clicks helped much more than I expected. Every model struggled on small defects (about 0.44 after 5 clicks under 0.1% of the photo, about 0.82 above 1%), on thin types (Small Cracks 0.17) and at low contrast.

### 4.2 Zooming in on small objects

Since small defects were the weak spot, the app crops a window around the click and runs SAM on the enlarged window. Four window rules were compared with no zoom.

| Rule | mIoU@5 [95% range] | Gain over no zoom |
|---|---|---|
| No zoom (smallest mask) | 0.553 [0.525, 0.579] | |
| **Grow the window, smallest mask** | **0.687** [0.673, 0.701] | +0.135 |
| Box window, smallest mask | 0.683 [0.668, 0.697] | +0.130 |
| Box window, most confident mask | 0.652 [0.635, 0.668] | +0.099 |
| Grow the window, most confident mask | 0.637 [0.615, 0.659] | +0.084 |

![Figure 2: IoU after each click, with and without zoom.](figures/zoom_iou_vs_clicks.png){width=85%}

All four beat no zoom by a wide margin. A gallery of the results showed outlines collapsing when a click cut a new window; a fix (version 2) cut early collapses by about three quarters (26 to 6) at the same mIoU@5 (0.688). Forgiving one pixel at the edge, where hand-drawn masks disagree with themselves, the same outlines score 0.830.

### 4.3 Box, view filters and clean-up

Three extras were tested on the faintest defects and then on all of them. A box drawn around the object works as a fence: for objects of 37 pixels or more, a box plus 4 clicks reaches 0.836. Contrast and sharpening filters helped as many defects as they hurt (5 better, 5 worse of 12 for contrast), and removing small loose pieces gave no gain and deleted real pieces of fragmented defects. So the box became an optional tool, the filters stayed display-only, and clean-up is on only for whole-object projects.

### 4.4 Layer 2: heatmaps can find defects but cannot outline them

PatchCore and AnomalyDINO, both trained on normal images only, were compared on 10 products.

| All 10 products | PatchCore tiled | AnomalyDINO tiled |
|---|---|---|
| Photos handled correctly (balanced; bar 70%) | 82% | 84% |
| Defects caught [95% range] | 76% [74, 78] | 78% [76, 79] |

*Handled correctly (balanced): the mean of the share of defect photos flagged and the share of normal photos left alone.*

PatchCore tiled won by the 5-point rule: its share of defects caught was within 5 points of AnomalyDINO's. The bigger question was whether a highlight could hand an outline to SAM automatically. Two experiments said no: no rule reached the 70% bar on near-correct outlines; the best signal reached 48% with a box and points, and 30% with a click. A heatmap is too coarse to put SAM's prompt on the right pixels. Layer 2 stays as an optional inspection highlight, and the lesson pointed the general-purpose proposer at precise boxes from a detector instead (Section 4.7).

![Figure 3: Offered outlines that are near-correct against how many are offered, per signal, on the calibration half. Beyond a handful of offers no signal reaches the 70% line; the best is SAM's own score with box and points, at 48%.](figures/layer2_handover2_rule.png){width=85%}

### 4.5 Label suggestions from the person's own saves

Layer 3 embeds the outlined object and ranks the project's labels by closeness to the average of each label's saved examples. No model is trained; it learns with every save. In the replayed work queue (10 products, 2,623 defects, 57 defect types, 50 queue orders per product):

| | WideResNet-50 | **DINOv2 ViT-S/14** | Baseline |
|---|---|---|---|
| Shown suggestions right, per type (balanced; bar 70%) | 80% [79, 82] | **87%** [86, 89] | chance 19% |
| Shown suggestions right, overall | 82% [80, 84] | 89% [88, 91] | most-saved type 51% |

![Figure 4: Label suggestions right as the work queue goes on (share of defects in each window of 10 photos), against always guessing the most-saved type. DINOv2 is near 88 to 90% from the start.](figures/layer3_choice_queue.png){width=85%}

DINOv2 was chosen. A later experiment tested two other averages (centred, nearest example) and kept the plain one (87.3%; neither alternative was clearly better). It also tested a "maybe a new label?" note for objects far from every saved label: at a closeness threshold of 0.659 it catches 58% of first-of-type defects while flagging 4% of suggestions of known types, so it went into the app.

### 4.6 Speed: ONNX and INT8

Exporting both models to ONNX did not make them faster on the laptop CPU (SAM's encoder 1.57 s against 1.47 s in PyTorch), and INT8 made SAM slower (1.67 s) and changed its answers (outline IoU with PyTorch's 0.941 on average). DINOv2 in INT8 was 1.2 times faster but changed 1.7% of suggestions. PyTorch was kept.

### 4.7 Finding objects from their names

After the scope clarification, an open-vocabulary detector was tried as the general counterpart of layer 2: Grounding DINO finds objects from the label names, and SAM outlines each box. On a look at 12 photos it found 18 of 21 everyday objects (86%) but 1 of 13 defects (8%), at 0.13 s per photo on a GPU and 3.6 s on 8 CPU threads. It became the "Find my labels" button for everyday images; specialised objects are served by the learning loop. "Find everything" was added later for objects whose names are not labels yet: YOLOE-26 in its prompt-free mode knows 4,585 names, but it scored non-object words such as "remove" and "sky" highest, so the list was cut to about 1,030 names that are also classes in LVIS, Objects365, Open Images or COCO.

![Figure 5: Grounding DINO's finds on everyday photos, from the label names alone.](figures/proposals_look_everyday.png){width=85%}

### 4.8 The check on everyday photos

A test bench ran every feature through the app's own API on COCO photos, with predictions written first.

| Feature | Result | Prediction |
|---|---|---|
| Click | IoU 0.61 / 0.79 / 0.85 after 1 / 3 / 5 clicks; large objects 0.58 to 0.91 | 0.67 after 1 and 0.82 after 5 clicks; right except large objects |
| Box | 0.79 (small 0.73, large 0.86) | 0.80 |
| Find my labels | 69% of medium and large objects found, 24% of small ones; 60% of finds right | 65% / 15%; 70% right |
| Label suggestion | 85% of shown suggestions right | 85% |
| "Maybe a new label?" | shown on 66% of ordinary objects | 10%: far off |
| Export | 43 of 43 objects; outlines identical (median IoU 1.000) | right |

The methods transferred and most numbers held, with two exceptions. Large objects often got a part on the first click (15 of 34); a follow-up compared first-mask rules and kept SAM's most confident mask, since every rule reached 0.84 to 0.85 after 5 clicks. The new-label threshold did not transfer: set on defects (0.659), it fires on two thirds of ordinary objects, where about 0.34 would fit. This is reported as a limitation. The bench also found and fixed four problems: TIFF images that showed nothing in the browser, 16-bit images that reached the AI pure white (a click then scored 0.09), a YOLO `data.yaml` that pointed training at the wrong folder, and a training crash inside a library that closed the whole app (training now runs in a separate process).

### 4.9 The learning loop

The loop trains YOLO26n-seg on the project's done images. With COCO's own label names (cat, dog) it worked from 8 images, but with names new to the model (feline, canine) it found 3 of 17 objects after 32 images, because Ultralytics' default settings update the weights only once per 64 images, so 32 images gave very few updates. Settings made for small data (an update after every batch, at least 300 updates, a small fixed learning rate, the backbone frozen under 50 images) raised it to 11 of 17 objects found and 61% of proposals right, passing the rule written first (at least 9 of 17). Training takes about 13 minutes on the laptop CPU and 6.6 minutes on its RTX 3060 GPU, with the same result.

## 5. Results

### 5.1 Timed test: everyday photos

The test ran on 20 photos, 10 per mode, the first of each untimed, in blocks of 5 (Manual, AI, AI, Manual).

| Everyday photos | Manual (AI off) | AI assisted |
|---|---|---|
| Timed images | 9 | 9 |
| Total active time | 7 min 20 s | 5 min 10 s |
| Objects outlined (per image) | 16 (1.8) | 33 (3.7) |
| Seconds per object (total time ÷ objects) [95% range] | 27.5 [22.4, 35.1] | 9.4 [5.5, 17.1] |
| Seconds per image, median [95% range] | 48 [31, 64] | 27 [19, 40] |
| Clicks per object | 31.9 | 1.5 |
| Objects taken from AI suggestions / suggestions rejected | | 26 / 9 |

*Active time: time with mouse or keyboard input in the last 30 seconds. Seconds per object: all active time on the timed images divided by the objects saved there; the range comes from resampling images. Clicks per object: clicks on the image per saved object (a polygon point counts as a click).*

![Figure 7: Active seconds per timed image in each mode; the line is the median.](figures/timed_test.png){width=85%}

With AI assistance each object took 9.4 seconds instead of 27.5, 2.9 times faster (range 1.6 to 5.5), and each image 1.8 times faster (range 1.0 to 2.7). The per-image gain is smaller because AI mode also produced twice as many objects per image: Find everything suggested objects that were skipped when drawing by hand (Section 5.3), and 26 of the 33 AI-mode objects came from accepted suggestions. The prediction, written before the test, was at least 2 times faster per object, likely 1.5 to 4 times; the result is inside that range.

The app's report first gave a median of single objects' seconds (21.5 against 1.0, a 21-fold speed-up). That measure broke here: when several suggestions are accepted in a row, each accept after the first takes almost no time, so many AI-mode objects showed 0 to 1 second. The app now reports total time divided by objects, with ranges from resampling whole images, which is the measure used in this section; time per image was never affected.

### 5.2 Timed test: small defects

The defect test used 10 images from fryum and pipe fryum, the two VisA products held out from every decision, because the zoom rule and the first-click setting had been chosen on the other ten. Two earlier sets from those ten were dropped: one was annotated without the test running, the other for that reason. With 10 images, the modes alternate every image after the warm-ups (a m M A A M M A A M), so 4 images per mode are timed.

| VisA defects (held out) | Manual (AI off) | AI assisted |
|---|---|---|
| Timed images | 4 | 4 |
| Total active time | 70 s | 65 s |
| Defects outlined (per image) | 5 (1.2) | 5 (1.2) |
| Seconds per defect (total time ÷ defects) [95% range] | 14.0 [12.7, 16.0] | 13.0 [10.3, 17.0] |
| Seconds per image, median [95% range] | 16 [12, 26] | 17 [11, 20] |
| Clicks per defect | 8.4 | 3.4 |

On small defects the AI did not save time: 13 against 14 seconds per defect, 1.1 times faster with a range from 0.8 to 1.4, which includes no gain at all. That is what I predicted (about the same speed, 0.7 to 1.5 times): the Find buttons do not find defects, so every defect has to be spotted by eye, and small objects need several clicks. It took 2.5 times fewer clicks, and the outlines were better (Section 5.3). The sample is small, 5 defects per mode, so these numbers show the direction of the effect and leave its size uncertain.

### 5.3 Accuracy against the ground truth

Each saved outline was paired with at most one ground-truth outline (COCO's or VisA's), best overlap first, and an object counts as found at IoU 0.5 or more (`score.py`). The same polygon drawn twice scores about 0.97, so that is the ceiling.

| Everyday photos | Manual (AI off) | AI assisted |
|---|---|---|
| COCO objects of 32 px or more on the timed images | 35 | 24 |
| Found (IoU 0.5 or more) | 11 (31%) | 13 (54%) |
| IoU of found objects, median | 0.90 | 0.92 |
| Outlines with no COCO partner | 3 | 15 |

*Found: of the objects COCO outlines on those images (32 px or more, which the rule asks for), how many have a saved outline overlapping at least half. IoU of found objects: how close those outlines are (1 = identical). No COCO partner: outlines of things COCO does not label (trees, poles, signs) or smaller objects.*

The AI-assisted outlines were as close to COCO's as the hand-drawn ones (0.92 against 0.90, both above the 0.8 I predicted), so the speed did not cost accuracy. The bigger difference is coverage. By hand, I outlined about a third of the objects the rule asked for; with AI, about half, plus 15 objects COCO does not label at all. Drawing polygons is slow enough that objects get skipped, which is a cost the time per image does not show.

| VisA defects (held out) | Manual (AI off) | AI assisted |
|---|---|---|
| Defects on the timed images | 5 | 9 |
| Found (IoU 0.5 or more) | 1 (20%) | 5 (56%) |
| IoU of found defects, median | 0.63 | 0.73 |
| Outlines with no defect partner | 4 | 0 |

On defects the difference in quality is larger than on everyday photos. Four of the five hand-drawn polygons overlapped their defect by less than half, probably because a polygon around a defect a few dozen pixels wide is hard to place by hand; with the AI, five of nine defects were matched and none of its outlines missed. Its outlines (0.73) land where the zoom experiment put SAM on these kinds of defects (0.688 after 5 clicks on the tuning products). The prediction that both modes would find the same defects was wrong: with AI, more of them were caught at the 0.5 bar.

### 5.4 Effort without a stopwatch

Before the timed test, effort was estimated by counting actions on the test bench's 102 objects: the clicks the app needed to reach 85% IoU against the fewest polygon points a perfect manual annotator would need for the same overlap (the true outline simplified as far as it allows; a lower bound that favours manual drawing). No prediction was written before this count. The app needed 1.4 times fewer actions overall: 3.8 times fewer on large objects and 1.5 times fewer on medium ones, but more on small objects (0.7 times) and more overall at a 90% bar. An action is not a second: a click is a rough point, while a polygon point must sit on the edge. This matches the timed test: the AI saved most on everyday objects, and on small defects it saved clicks but not time.

## 6. Prototype

### 6.1 Pipeline

The backend is one FastAPI process that serves the React frontend and keeps each project in a folder (images, outlines as PNG masks, labels, a log of every action). The models run on an NVIDIA GPU when PyTorch sees one, and on the CPU otherwise; the top bar shows which. SAM reads each photo once when it opens, and the next photo is read ahead. Training runs in a separate process, so a crash inside the training library cannot close the app. `docker compose up` builds a CPU image (3.3 GB); a second compose file builds a GPU image (10.7 GB). The end-to-end test covers uploads, outlines, labels, finding, the learning loop, export, backup, deleting and the timed test.

### 6.2 What the user sees

The Projects page lists projects with a cover, labels and progress, a sample project to try, and import of backups. A project page has tabs for images (upload by drag and drop or a whole folder, duplicates left out, images ticked and deleted), labels, the learning loop, the timed test and export (COCO, YOLO segmentation or YOLO detection, with checks before export such as labels with fewer than 10 objects). The annotation screen follows CVAT's layout: the image in the middle, a floating tool dock (hand, click, box, erase, polygon, the two Find buttons), and a side bar with the project's instructions, the label with its suggestion, saved objects and proposals. Each screen offers a short tour the first time. Everything saves as the person works.

![Figure 6: The annotation screen: saved objects with their labels, the tool dock, and the side bar with the project's labels.](figures/app_annotator.png){width=95%}

### 6.3 Honesty features

The app tells the person how far to trust it. Each label suggestion shows its track record, and a label is pre-selected only while it has been reliable. "Maybe a new label?" warns when an object is unlike every saved label. Proposals from either Find button and the learning loop are never saved without an accept. The export checks warn about thin or lopsided label counts. The timed test reports ranges, not only medians, and says in its own text that one annotator shows the size of an effect, not a general result.

## 7. Critical discussion

### 7.1 Two test cases, not one domain

The experiments measured each layer in depth on one hard domain, and the test bench checked the transfer on everyday photos with fewer objects. Other domains (medical images, aerial photos, documents) were not tested; the methods transfer, but numbers such as 87% right suggestions should be re-measured on each.

### 7.2 Defaults tuned on defects

Two defaults came from defects: the first-mask rule (smallest) and the new-label threshold (0.659). The first became a per-project setting (whole objects or small details); the second did not transfer and needs per-project calibration from the project's own saved labels.

### 7.3 The learning loop on small data

The loop now works on 32 images with new label names, but 11 of 17 objects is not a reliable proposer, and it was measured on one pair of labels. It helps on long projects with specialised objects; on everyday images, Find my labels does more.

### 7.4 Limits of the timed test

One annotator, who also built the app, so the result shows the size of the effect on these images, not a general speed-up. ABBA cancels practice only if it builds up roughly linearly. Objects taken from AI suggestions were checked by the person but drawn by the AI, so they are not independent ground truth; the accuracy check uses COCO's and VisA's outlines instead. The idle rule can undercount search time when a person scans a defect image without moving the mouse.

### 7.5 Licences

YOLOE and YOLO26 come through Ultralytics under AGPL-3.0, which is fine for this open-source project but would need a commercial licence, or a swap to an Apache-licensed detector such as RF-DETR, for a closed deployment.

### 7.6 Future work

Per-project calibration of the new-label threshold; "find similar" from one example with YOLOE's visual prompts; keyboard review of proposals; a study with several annotators, with the order of modes balanced across them as well as within each person.

### 7.7 Reflection

The idea that shaped the whole project came in the first week. I had noticed that a model built for one product misreads another: it is not broken, it was just not built for that. So instead of asking the AI to find defects on its own, I wanted the person to point at the defect and the AI to outline it. That turned out to have a name, promptable segmentation, and SAM was built for exactly that.

Writing the rule before each result was harder than I expected, mostly because I was often wrong. My first prediction for the click models was far too optimistic, and the written rule kept me from quietly moving the goalposts. The reviews before a run mattered just as much. Before the label-suggestion experiment I noticed that handing the model a fixed number of labelled examples per type is not how anyone actually works, and that became the replayed work queue.

The change of scope three days before the deadline was stressful, but it showed which parts were solid: the ones that assumed nothing about the data. The timed test then went wrong twice before it went right. My first defect run happened without the test running at all, and the second set came from the products we had tuned the zoom and first-click settings on. I only caught that by asking whether it was leakage. My own notes listed leakage as something I needed to work on, so I am glad that catch came from me. The results surprised me too: the AI saved the most time on everyday photos, while on small defects it saved no time but gave closer outlines with fewer clicks.

If I started again, I would test on two kinds of images from the first week and keep the held-out products for the final timed test from day one. We had planned to run the timed test with four or more classmates, but that study was cut for time, so the test has one annotator, me. With more time, that is the first thing I would add, so the result says something about people in general and not only about me.

## 8. Conclusion

The project delivers a general annotation platform where a click becomes an outline, labels are suggested from the person's own work, and objects can be proposed by name or found without names. Twelve experiments on industrial defects chose each model by a rule written first, and the ideas that failed (heatmap handover, filters, clean-up, ONNX) are reported with the ones that worked. The check on everyday photos showed the methods transfer, and found two defaults that do not. The timed test answers the last research question: on everyday photos the AI made annotation about three times faster per object at the same accuracy, and on small defects it saved no time but gave closer outlines with fewer clicks.

## References

- Bergmann, P., Fauser, M., Sattlegger, D. and Steger, C. (2019). MVTec AD: a comprehensive real-world dataset for unsupervised anomaly detection. CVPR.
- CASRAI. Counterbalancing. https://casrai.org/guides/counterbalancing
- Cheng, B., Parkhi, O. and Kirillov, A. (2021). Pointly-supervised instance segmentation. arXiv:2104.06404.
- Cordts, M. et al. (2016). The Cityscapes dataset for semantic urban scene understanding. CVPR.
- Damm, S. et al. (2025). AnomalyDINO: boosting patch-based few-shot anomaly detection with DINOv2. WACV.
- Geiger, A., Lenz, P. and Urtasun, R. (2012). Are we ready for autonomous driving? The KITTI vision benchmark suite. CVPR.
- Gupta, A., Dollár, P. and Girshick, R. (2019). LVIS: a dataset for large vocabulary instance segmentation. CVPR.
- Hertzum, M., Hansen, K. D. and Andersen, H. H. K. (2009). Scrutinising usability evaluation: does thinking aloud affect behaviour and mental workload? Behaviour and Information Technology, 28(2).
- Kuznetsova, A. et al. (2020). The Open Images dataset V4. International Journal of Computer Vision, 128.
- Lin, T.-Y. et al. (2014). Microsoft COCO: common objects in context. ECCV.
- Liu, S. et al. (2023). Grounding DINO: marrying DINO with grounded pre-training for open-set object detection. arXiv:2303.05499.
- Oquab, M. et al. (2023). DINOv2: learning robust visual features without supervision. arXiv:2304.07193.
- Ravi, N. et al. (2024). SAM 2: segment anything in images and videos. arXiv:2408.00714.
- Roth, K. et al. (2022). Towards total recall in industrial anomaly detection (PatchCore). CVPR.
- Wang, A. et al. (2025). YOLOE: real-time seeing anything. arXiv:2503.07465.
- Wickens, C. D. and Dixon, S. R. (2007). The benefits of imperfect diagnostic automation: a synthesis of the literature. Theoretical Issues in Ergonomics Science, 8(3).
- Zhang, C. et al. (2023). Faster segment anything: towards lightweight SAM for mobile applications (MobileSAM). arXiv:2306.14289.
- Zhang, Z. et al. (2024). EfficientViT-SAM: accelerated segment anything model without performance loss. CVPR workshops.
- Zou, Y., Jeong, J., Pemula, L., Zhang, D. and Dabeer, O. (2022). SPot-the-difference self-supervised pre-training for anomaly detection and segmentation (VisA). ECCV.

## Appendix

### A. Repository map

| Path | What |
|---|---|
| `app/backend/` | `main.py` (API, storage, export, timed test), `ai.py` (the models), `test_app.py` (end-to-end test) |
| `app/frontend/` | React app: projects, project tabs, annotator, tours |
| `experiments/<name>/` | One folder per experiment: README with question, prediction, rule, result and decision; notebook; `results.md` |
| `experiments/timed-test/` | Photo picking, project set-up, accuracy scoring, results |
| `docs/` | `app_notes.md` (every app decision), this report, `figures/` |

### B. Where each number comes from

| Section | Source file |
|---|---|
| 2.1, 4.1 | `experiments/layer1-head-to-head/README.md`, `results.md` |
| 2.3, 3.4 | `experiments/timed-test/README.md`, `photos_20.json`, `visa.json` |
| 4.2 | `experiments/layer1-zoom/README.md` |
| 4.3 | `experiments/layer1-extras/README.md` |
| 4.4 | `experiments/layer2-choice/`, `layer2-handover/`, `layer2-handover2/` READMEs |
| 4.5 | `experiments/layer3-choice/README.md`, `layer3-variants/README.md` |
| 4.6 | `experiments/onnx-bench/README.md` |
| 4.7 | `experiments/proposals-look/README.md`, `docs/app_notes.md` (Find everything) |
| 4.8, 4.9, 5.4 | `experiments/app-testbench/README.md`, `results.md` |
| 5.1 to 5.3 | `experiments/timed-test/results/summary.md`, `everyday_report.md`, `visa_report.md`, `*_images.csv`, `*_objects.csv`, `39ed1a42_accuracy.md`, `c91b97bb_accuracy.md` |
| 6 | `docs/app_notes.md`, `README.md` |

### C. Glossary

- **IoU:** intersection over union; how much an outline overlaps the true one (1 = identical, 0 = no overlap).
- **mIoU@5:** the mean IoU after 5 simulated clicks.
- **Balanced (accuracy):** the mean of the share right in each group, so a common group cannot dominate.
- **Bootstrap range:** a 95% range found by resampling the results many times.
- **Promptable segmentation:** a model that outlines whatever a click or box points at, for any kind of object.
- **Open-vocabulary detector:** a detector that finds objects from text names, not from a fixed class list.
- **ABBA order:** two conditions run forward and then reversed, so steady practice affects both alike.
- **Active time:** time with input in the last 30 seconds and the tab visible.

### D. List of figures

1. Outline quality after 5 clicks per model (`layer1_miou5.png`)
2. IoU after each click, with and without zoom (`zoom_iou_vs_clicks.png`)
3. Heatmap handover rules against the 70% bar (`layer2_handover2_rule.png`)
4. Label suggestions in the replayed work queue (`layer3_choice_queue.png`)
5. Finds by name on everyday photos and defects (`proposals_look_everyday.png`)
6. The annotation screen (`app_annotator.png`)
7. Active seconds per timed image in each mode (`timed_test.png`)
