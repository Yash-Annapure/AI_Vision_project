# App notes: what the app does, and where each choice was decided

Every line says where it was decided and whether it is **built**, **not built** (and why) or **open**. Code: `app/backend/` (FastAPI: `ai.py` wraps the three layers around the experiments' own modules, `main.py` the API) and `app/frontend/` (React). Checked end to end by `app/backend/test_app.py`; layer 3 inside the app by `app/backend/check_layer3.py`.

## Scope: a general-purpose platform (pivot of 2026-11-27)

The professor clarified the brief on 2026-11-27: a general-purpose annotation platform, not built around one dataset or hard-coded labels; any image domain; label sets defined by the user per project; AI assistance that still helps on new image types and new classes (Roboflow as the example). Deadline moved to Monday 30 November 2026, 23:59.

**How we pivot:** the app was designed and tested around industrial defects (VisA). It now presents itself as a general platform, and industrial defects stay as the in-depth test case: the hardest one (tiny, faint objects), where every layer was measured. No code assumed VisA; the changes were wording, label management, layer 1 for whole objects, and layer 2 made optional. Evidence on other image types is the remaining gap (a cross-domain check is proposed).

| Change (decided 2026-11-27: "yes") | Status |
|---|---|
| **Neutral wording:** "image", "object", "label"; inspection words only inside the optional inspection panel | Built |
| **Labels per project:** set at creation, added while annotating, renamed (annotations and layer 3's track record follow; renaming onto another label merges them), deleted only when unused (no annotation is lost); nothing hard-coded | Built, tested |
| **Layer 1 Bigger / Smaller** (Tab / Shift+Tab): right after the first click, step through SAM's 3 candidate masks (a wheel, or the whole car?); a candidate bigger than the zoomed window's biggest, or cut off by the window, is looked for on the whole image (one more model pass); which mask comes first is a project setting (decided 2026-11-28): whole objects keep SAM's most confident mask, small details the smallest (tuned on defects) | Built, tested; not yet measured on everyday images |
| **Eraser + auto-clean** (decided 2026-11-28 after the hands-on: "need to add an erase option so we can get rid of the misplaced specks"): Erase (E) works like paint (changed after the hands-on: "its needs to be like paint, i click the eraser and straight to erasing"): exactly the painted pixels go, from the outline in progress if there is one (stays out through later clicks), otherwise from every saved object under the brush (hidden ones are left alone; an object erased completely is removed; layer 3's features are recomputed); brush size by slider or [ ], the cursor shows it; Undo restores (saved-object strokes are kept in memory, so a server restart ends their Undo). Auto-clean drops loose pieces under 5% of the biggest piece unless a positive click lies on them, for **whole-object projects only**: on defects (layer1-extras, 2026-11-13) clean-up gave no gain and removed real pieces of fragmented defects, so small-detail projects keep every piece. It cleans SAM's mask before erasing, so a piece the eraser cuts off stays until erased too. Also applied to Find my labels | Built, tested (`test_app.py`: a stroke across a candle cuts off a strip that stays; SAM's speck dropped for whole objects, kept for small details; on a saved candle: split, hidden left alone, erased completely, each undone) |
| **Layer 2 = optional inspection module:** off unless normal images are uploaded; its panel is hidden otherwise | Built |
| **Layer 3:** learns any label from the person's saves (DINOv2 is a general-purpose model) | Built; measured on VisA only |
| **Find my labels** (decided 2026-11-27 after the look in `experiments/proposals-look`: "yeah sure add it but i don't want too much overhead with it"): a button that looks for objects matching the project's label names (Grounding DINO tiny, Apache 2.0; YOLOE-26 and YOLOv8 not chosen: AGPL, and YOLOv8 has 80 fixed classes); each box becomes an outline through SAM's box prompt on the whole-image reading the app already made when the image opened; shown dashed with ✓ / ✕ next to the learning loop's proposals, already-saved objects left out. **Overhead kept low:** nothing at startup and nothing for projects that never press it; the model (658 MB) downloads and loads on the first press (33 s on the laptop, once); after that about 7 s per press on the laptop CPU (0.13 s on a GPU); about 0.7 GB of memory once loaded. In the look it found 18 of 21 everyday objects but 1 of 13 defects, so it serves everyday images and the learning loop serves specialised ones. A word Grounding DINO returns that fits several labels (e.g. "candle" in several defect names) is dropped, not guessed | Built, tested (`test_app.py`: 4 of 4 candles found from the label "candle") |
| **Annotation screen laid out after CVAT's editor** (decided 2026-11-28, "sure", after comparing CVAT and Roboflow Annotate: "my idea of taking the UI layout of an existing application to make our choices more targated"): tools in a bar on the left (Click, Box, Erase with brush size, Polygon; Undo, Clear, Fit; Find my labels as the AI tool; Bigger / Smaller when they apply), the image in the middle, the right bar top to bottom: instructions, label + Save, saved objects (hide per object or per label, like CVAT's Labels tab), proposed, view settings at the bottom (CVAT's appearance panel). Not taken: Roboflow's pop-up class picker (our label suggestion needs the sidebar) | Built (checked in a browser screenshot) |
| **Open:** a cross-domain check of layers 1 and 3 on everyday images (COCO proposed) | Waiting for my decision |

### What our experiments still tell us, and how we adjust them to the new scope

All experiments ran on VisA (industrial defects). Their *methods* and most *design choices* hold for any images; some *numbers and defaults* were tuned on defects and need a check on other image types.

| Experiment | Holds for any images | Specific to defects | How we adjust |
|---|---|---|---|
| **Layer 1 model** (`layer1-head-to-head`: 4 SAM variants) | The method (simulated clicks, mIoU after 5 clicks, clicks to 90%, same CPU timing) works on any image with a ground-truth mask; SAM 2.1 tiny's speed depends on image size, not content; SAM 2 was trained on 11 million images of every kind (Apache 2.0) | The quality ranking was measured on tiny, faint defects; everyday objects are larger and have clearer edges, so every model does better there | Re-run the same click protocol on everyday images for SAM 2.1 tiny (cross-domain check, proposed) |
| **Zoom and growth cap** (`layer1-zoom`) | Zooming helps whenever an object is small in the image (small objects in street scenes, lesions, text); for a large object the same rule grows to the whole image | "Keep the smallest of the 3 first masks" was best on defects; for whole objects SAM's most confident mask is the usual default | Bigger / Smaller is built; the per-project "small details / whole objects" setting is built (2026-11-28); measuring "smallest" against "most confident" on everyday images is part of the proposed cross-domain check |
| **Box, view filters, cleanup, tolerant IoU, coverage map** (`layer1-extras`) | The box as a fence (objects of 37 px or more: 0.836 after the box plus 4 clicks), display-only filters, no automatic cleanup on defects (auto-clean is on for whole-object projects only, 2026-11-28), tolerant IoU for hand-drawn edges, the per-label coverage map as the way to report where the tool fails | The weak labels themselves (missing components, thin cracks) | Report a per-label coverage map for the everyday images too |
| **Layer 2** (`layer2-look`, `-handover`, `-handover2`, `-choice`) | Valid for any inspection project that has normal reference images; the handover result is general: a coarse heatmap can't hand reliable outlines to SAM (no rule reached 70%, best 48%) | Only meaningful where "normal" exists, not for street scenes or animals | Kept as the optional inspection module (built); the handover lesson points a general-purpose proposer at precise boxes (a detector's box → SAM's box prompt), not heatmaps |
| **Layer 3** (`layer3-look`, `-choice`, `-variants`) | The method is label- and domain-agnostic: it learns any label from the person's own saves (DINOv2 was trained on 142 million curated images of every kind); the replayed-queue evaluation works on any labelled dataset; per-label pre-selection and the track record are general | 87% of suggestions right per label, and the new-label threshold (closeness 0.659), were measured and set on VisA; how far apart labels are differs by domain | Re-run the queue on everyday images and check the 0.659 threshold there (new labels caught, known ones flagged); if it doesn't transfer, set it per project from the project's own saved labels (proposed) |
| **Evaluation design and decision rules** | Manual vs assisted in the same app with logging; prediction and rule before every run; the 70% bar; the 5-point tie-break; keys checked for uniqueness | — | Unchanged |
| **Timed test and exported dataset** | — | Fryum (proposed) is industrial | Choose Fryum (a product held out all along, with ground truth) or a set of everyday images that shows the platform is general (open) |

**Adjustment plan (proposed; each step gets its rule and prediction before it runs):**

1. **Cross-domain check on everyday images** (COCO: a few hundred objects across many labels; the click scripts in `experiments/layer1-*` and the queue in `experiments/layer3-*` take any image, mask and label, so only a small loader is new): layer 1 clicks to an outline, and layer 3 suggestions on the replayed queue.
2. **Layer 1 default** from that check: smallest or most confident first mask, possibly a per-project setting.
3. **New-label threshold:** keep 0.659 if it transfers, otherwise calibrate it per project.
4. **Open-vocabulary detector** as the general counterpart of layer 2: built as "Find my labels" (above).
5. **Report framing:** a general platform with two test cases: industrial defects in depth, everyday images as the generalization check, with failure cases per label in both.

## Layer 1: outline from clicks

- **Model:** SAM 2.1 tiny (`experiments/layer1-head-to-head/README.md`). Built.
- **Zoom, always on:** the window grows 256 → 512 px around the first click until the mask leaves about 14% room, otherwise the whole image; the smallest of the 3 first-click masks is kept. A positive click outside the window cuts a new box window (1.4 × the box around the mask and the positive clicks) and asks SAM for one mask from all clicks; a negative click outside the window changes nothing the model sees (`experiments/layer1-zoom/README.md`). Built.
- **Box tool:** a dragged box sets the window (1.4 × its longer side, at least 256 px, the whole image above 512 px) and stays as a prompt for later clicks, a fence against spill (`experiments/layer1-extras/README.md`). Built.
- **Undo** of the last click, box or step. Built.
- **No automatic cleanup** of the mask (same README). Built (nothing removed).
- **View controls:** contrast, brightness and sharpness, display only; the model's input is unchanged (decided 2026-11-13 for contrast and sharpness; brightness added in the build). Built.
- **Manual drawing:** a polygon tool (click points, click the first point to close), always available, the only tool with AI assistance off. Built.
- **Reading ahead and keeping readings** (decided with the growth cap, zoom README; built 2026-11-27, "yes do all 3"): when an image opens, SAM reads the whole image in the background; every window SAM has read on the image is kept (up to 8, about 16 MB each), so the jump to the whole image, Bigger, undo and the next object on the same image cost no new model pass. A new zoom window still costs one pass (about 1.6 s on a laptop CPU). SAM's predictor is shared, so before every prediction the view checks that the predictor holds its own reading and restores it if another image's read-ahead used it in between. Self-tested (`ai.selftest`, including that collision); the latency gain is not measured yet.

## Layer 3: label suggestions (decided 2026-11-16, `experiments/layer3-choice/README.md`)

- **When:** after an object is outlined (clicks, box or polygon), layer 3 suggests its label. Built.
- **Model: DINOv2 ViT-S/14** at 448 px on a zoomed crop around the outline (1.4 × its longer side, at least 256 px; the whole image was clearly worse, `experiments/layer3-look/`), features averaged inside the outline. Replayed work queue, VisA, 10 products: shown suggestions right 87% per label (89% overall) against 80% for WideResNet. About 0.4 s per suggestion on a laptop CPU in the app. Built.
- **Learns from every save, no training:** each project keeps one average per label; saving updates it at once; the closest average is suggested. Centring and nearest-single-example were tested and not adopted (`experiments/layer3-variants/`). Built.
- **What the person sees:** the project's labels sorted by closeness; next to the closest one its track record ("right 7 of last 10" or "no track record yet", decided 2026-11-26). Built.
- **Pre-selected per label, only when reliable** ("pre-select per type", decided 2026-11-16): a label is pre-selected only while its own suggestions were kept at least 70% of the time. Built with Claude's default: over its last 10 suggestions, at least 5 needed. **Open: that default (10 / 5) was never confirmed by me.**
- **"Maybe a new label?"** (decided 2026-11-26): an object whose closeness to the nearest label average is below 0.659 gets a note and is never pre-selected. On held-out products it caught 58% of first-of-label objects while flagging 4% of known ones; the other 42% still get a wrong suggestion without a note (limitation). Built.
- **Checked inside the app** (pcb4 replay, all 472 defects): reproduces the experiment (89.0% vs 89.3% shown suggestions right; 74.0% vs 76.2% per label, one order); pre-selected labels right 95.5%, 96.0% with the new-label note on (4 of 6 first-of-label defects flagged, 2.2% known ones flagged).
- **A label nobody has saved yet can't be suggested:** the person picks or adds it (1–6% of a product's defects in the replayed queue, almost all in the first 20 images).

## Learning loop (decided 2026-11-27: "lets do learning loop", "go with YOLO26")

- **What:** a detector trained on the project's own saved labels proposes outlines on the other images; the person accepts (one click, the label counts as pre-selected, so a later change is logged) or rejects (logged). Proposals overlapping a saved object (IoU > 0.5) are left out. Built, tested end to end (`test_app.py`: 10 labelled pcb4 photos, a short run).
- **Model: YOLO26n-seg** (Ultralytics, 3.1M parameters, starts from its COCO weights), 30 epochs at 640 px. **Trains only on images marked done** (every object on them is saved; a half-finished image would teach its unsaved objects as background); done images without objects train as negatives; every 5th is held out to report mask mAP50 (the panel says how many images that score rests on, and flags fewer than 10 as rough); at least 8 done images with objects before the first run; retrain any time. Renaming a label after training renames it in the detector's proposals too; labels deleted since training aren't proposed. **Measured on the laptop CPU:** about 4–4.5 s per epoch for 10 images (8 trained, 2 held out); 14 s for a 2-epoch test run including setup. A 30-epoch run on 10 images should take about 2–3 minutes (an estimate from that). **Licence: AGPL-3.0** (fine for the exam's open repo; selling the app later needs a paid licence or the swap to RF-DETR, Apache 2.0).
- **Not measured yet:** whether its proposals save time, and from how many labels on (a learning-loop check is proposed).

## Layer 2: optional inspection module (decided 2026-11-13 to 2026-11-15)

For inspection projects only: the person uploads 10 or more images of normal items, and the app highlights areas that differ.

- **Model: PatchCore tiled** (`experiments/layer2-choice/README.md`): WideResNet-50 features on 2×2 overlapping tiles, 1% coreset memory per tile. On VisA (memory 200 good photos, thresholds 50): 82% of photos handled correctly (balanced), 76% of defects caught. Built.
- **In the app:** 4 of every 5 normal images go into the memory, every 5th sets the thresholds (pixel: mean + 3 SD, MVTec AD 2 rule; image: at most 5 false flags per 100 normal images). With few normal images the image threshold rests on very few scores; even 50 kept 10% instead of 5% in the experiment (open, as before). Built.
- **What the person sees:** a glow only on flagged images; otherwise "No anomalies found. Small or faint defects can still be missed."; the most similar normal image (hold S to flip). Built.
- **Queue:** most suspicious images first, every 5th at random (option 5). Built (only reorders once the module is on).
- **No automatically offered outlines** (decided 2026-11-15: no offer rule reached 70%, `experiments/layer2-handover2/`). As decided.
- **Not built (cut for time, future work):** the "not a defect" button that adds a dismissed area to the memory; "why flagged" (closest normal patches; the code exists in `look2.Detector.why`); a user-set false-alarm budget (fixed at 5 per 100); the drift check (option 6).

## Quality checks (decided 2026-11-13, `report_notes.md`)

- **Logged:** every action in `log.jsonl` (clicks, boxes, steps, undos, suggestions with the pre-selected label and the new-label note, saves with mode, clicks and seconds, time per image). Built.
- **Accepted without change:** marked on every saved annotation (`accepted_unchanged`). Built. **Not built:** sending a sample of them to review.
- **Not built (cut for time, future work):** gold items, double labelling, logged dismissals of highlights (there is no dismiss button).
- **Routing "offered outline when sure":** superseded by "no offered outlines" (2026-11-15).

## Export and evaluation

- **Export:** a zip with the images and either COCO instance segmentation (`annotations/instances.json`, polygons = outer outlines, holes filled; area = the object's own pixel count; bounding boxes), YOLO segmentation labels (outline points, 0–1) or YOLO detection labels (boxes, 0–1), with `data.yaml` (YOLO added 2026-11-27). Only images that were annotated or marked done are exported: an untouched image would read as "no objects here" to a training tool. Built, tested.
- **Manual vs assisted:** the same app with AI assistance off (polygon tool only), so only one thing changes; time and clicks are logged per object and per image. Built. **Open:** who takes the timed test, and on which dataset (Fryum proposed); the planned classmate study with 4+ people was cut to a small timed test (plan of 2026-11-25).

## Ideas for after the app is finished (not built)

- **Introduction tour** (my idea, 2026-11-28: "after the app is made we'll implement a 'introduction tour' like some apps do to get the user get familiar with the app"): a short guided walk-through on first use that points at each part in turn (create a project and its labels, upload, click or box to outline, Bigger / Smaller, pick a label and save, Find my labels, the learning loop, export), skippable and available again from a help button.
