# App test bench: every AI feature on everyday photos, plus odd files

Status: **run 2026-11-29 (sets and predictions written before the runs); three bugs fixed; the first-click rule kept after a follow-up; the new-label note and the learning loop on new labels reported as limitations.**

## Question

The app was tuned on VisA defects; the pivot made it general-purpose. Before the report: how well does each feature work on everyday photos, run through the app's own API (the same code a person uses), and do unusual files break it? Asked on 2026-11-29: "compile a test images dataset which can test robustly the functionalities of the project ... so we can gauge how click works, box works and we haven't tested the learning loop yet so just an end to end test". Sets A–F chosen ("A–F (Recommended)"); other image types (medical, microscope) and timed-test photos left out.

## Data

COCO val2017 (Lin et al., ECCV 2014; annotations CC BY 4.0), **only photos whose licence allows sharing**: CC BY, CC BY-SA, "no known copyright restrictions", US government work (COCO licence ids 4, 5, 7, 8). The classic click benchmarks (GrabCut, Berkeley) were planned first, but their download links are dead (the hosting GitHub repositories return 404); COCO is what the literature's COCO-MVal set is drawn from. Photos are downloaded by `testbench.py build` into `data/testbench/` (not in the repository); random choices use seed 0; each photo belongs to one set only.

| Set | Photos | Feature | How it is scored |
|---|---|---|---|
| **A. Click and box** | 102 objects, one per photo, a third each small (under 32×32 px, at least 100 px), medium, large (over 96×96 px) as COCO defines them. Tagged automatically: **thin** (fills under 35% of its box), **in pieces** (more than one polygon, usually occluded), **low contrast** (colour difference to a ring around it in the lowest quarter) | **Click:** the standard simulated person: first click at the object's deepest point, each next click at the deepest point of the bigger mistake (missing part: positive click; extra part: negative), up to 20. **Box:** the exact box, and a sloppy box (each side moved by up to 10% of the object's size) | IoU (overlap with the true outline, 1 = perfect) after 1, 3, 5 clicks; clicks to reach 85% (COCO's usual bar) and 90%; box IoU; seconds per click |
| **B. Find my labels** | 30 photos with dogs, cars, bicycles, chairs, bottles (at most 8 of them per photo; each label in at least 4 photos); the project has all 5 labels | The button pressed once per photo, as the app does after opening it | **Found:** a true object with a find of the same label at IoU ≥ 0.5 (one find per object, highest score first; finds on COCO "crowd" regions ignored). **Finds right:** finds that match an object. Seconds per press |
| **C. Label suggestion** | The same 30 photos, each object of medium or large size saved in work order (photos in order, biggest object first), with its true outline | The suggestion shown when the object is about to be saved; the pre-selection; the "maybe a new label?" note | **Right:** the first suggestion is the true label (only when a suggestion is shown). **Pre-selection right.** **Note:** should appear on each label's first object (nothing like it saved yet), and not afterwards |
| **D. Learning loop, end to end** | 42 photos with cats and dogs: 32 to label (true outlines saved through the API, photo marked done), 10 never labelled | Train at 8, 16 and 32 done photos (the app's own settings: 30 epochs, every 5th photo held out); proposals on the 10 unseen photos | **Proposals right** (match a true object at IoU ≥ 0.5, same label), **objects found**; training minutes on this laptop (CPU) |
| **E. Export round trip** | Project D after training | COCO, YOLO outline and YOLO box exports, read back | Every exported outline against what went in (IoU), object and image counts, the 70/20/10 split, one YOLO line per object, Ultralytics accepts `data.yaml` |
| **F. Odd files** | 23 files made from one photo with one clear object (a monitor) | Upload, display, outline, export | Accepted or skipped by name as expected; stored upright at the right size; the object's box gives the same outline as on the plain photo; export coordinates match; the browser (Edge) shows the image, and **the pixels the browser shows match the pixels the AI is given** (mean difference per colour value, both shrunk to 64 px wide; over 15 = different). *Changed after the first run:* the probe was one click, but on this photo the click picked part of the screen's content even on the plain file (IoU 0.002), so it could not show differences; the box and the pixel check replaced it |

Odd files: phone photos with a rotation tag (EXIF 3, 6, 8), greyscale, transparent PNG, 16-bit PNG and 16-bit TIFF, CMYK JPEG, palette PNG, BMP, 8-bit TIFF, 8000×6000, 64×48, a 4000×300 panorama, `.JPG` in capitals, a non-English name, two files with the same name; and files that must be skipped by name: a damaged JPEG, WebP, an empty file, a text file named `.png`.

**Kinder than real use:** simulated clicks always land at the ideal spot, and real people do worse (RClicks, Antonov et al., NeurIPS 2024). COCO's outlines are hand-drawn polygons, coarse on small objects, so a perfect outline can score under 1. The learning loop's YOLO26n-seg was pretrained on COCO's training photos (not these), so it already knows cats and dogs; on a truly new label it learns slower.

## Predictions (written before any run)

| Set | Prediction |
|---|---|
| A. Click | IoU after 1 click: large 0.80, medium 0.70, small 0.50 (all 0.67); after 5 clicks 0.82. Median clicks to 85%: 4; 80% of objects reach 85% within 20 clicks. Thin and in-pieces objects at least 0.10 below the rest after 1 click; low contrast 0.05 below. Median 0.1–0.3 s per click after the photo was read |
| A. Box | Exact box: IoU 0.80 (large 0.85, small 0.60); sloppy box 0.05 lower |
| B. Find my labels | Found: 65% of medium and large objects, 15% of small ones (45% overall); finds right 70%. Presses after the first: under 0.5 s when the photo was open for 4 s (found ahead); the first press about 30 s (model loading) |
| C. Label suggestion | 85% of shown suggestions right; pre-selections 90% right; the note on 50% of first objects, but on 10% of later ones (higher than VisA's 4%: chairs and bottles vary a lot) |
| D. Learning loop | Proposals right / objects found: 8 photos 60% / 30%, 16 photos 70% / 50%, 32 photos 80% / 65%. Training at 32 photos 6–8 minutes |
| D2. Learning loop, new label names (added after D, before its run) | D gave the same answers at 8 and 16 photos: Ultralytics starts the model with COCO's own "cat" and "dog" knowledge when the labels carry those names ("Remapped 2/2 cls head rows from pretrained weights by class name"), so D shows the loop works but not that it learns. D2: the same photos and outlines, labels "feline" and "canine". Proposals right / objects found: 8 photos 40% / 20%, 16 photos 60% / 40%, 32 photos 75% / 60% |
| E. Export | Every outline IoU ≥ 0.95 with what went in (small objects lowest, from tracing pixel edges); counts exact; split 23 / 6 / 3; one line per object; `data.yaml` accepted. *Added while writing the check, still before the run:* the export's `data.yaml` says `path: .`, which Ultralytics resolves against the folder training is started from, not the yaml's folder (`ultralytics/data/utils.py`, `check_det_dataset`), so started from anywhere else it should not find the images |
| F. Odd files | Rotated, greyscale, transparent, CMYK, palette, BMP, capitals, non-English and same-name files: work (click IoU within 0.02 of the plain photo). Damaged, WebP, empty, text: skipped by name. **Expected problems:** 16-bit files reach the AI washed out (PIL clips them to white), so the click fails; TIFF is accepted but Edge cannot display TIFF, so the annotator shows no image. 8000×6000: first click several seconds |

## Result (laptop, CPU only, 2026-11-29)

Full tables in `results.md`; per object, photo and file in `results/*.json`. IoU = how much the outline overlaps the true one (1 = identical).

| Set | Result | Prediction |
|---|---|---|
| A. Click | IoU after 1 / 3 / 5 clicks: **0.61 / 0.79 / 0.85**; median 3 clicks to 85%; 85% of objects reach 85% within 20 clicks. Small 0.56 → 0.79, medium 0.68 → 0.84, **large 0.58 → 0.91**. Thin, in-pieces and low-contrast objects 0.16, 0.11 and 0.20 below the rest after 1 click. 0.06–0.09 s per click (90% of first clicks under 1.7 s: those that zoom in) | 0.67 after 1 (large 0.80), 0.82 after 5, median 4 clicks: roughly right, **except large objects** |
| A. Box | Exact box 0.79 (small 0.73, large 0.86); sloppy box 0.75 | 0.80 (small 0.60); sloppy −0.05: right |
| B. Find my labels | Found **69% of medium and large objects**, 24% of small ones (57% overall); 60% of finds right. Dogs 4/4, cars 18/26, chairs 11/24, bicycles 5/13. First press 7 s, then median 0.75 s | 65% / 15%; 70% right; under 0.5 s: about right |
| C. Label suggestion | **85% of shown suggestions right**; pre-selected only 6 times in 55 (5 right). **"Maybe a new label?" on 66% of ordinary objects** (4/4 first objects) | 85% right: right. False notes 10%: **far off** |
| D. Learning loop (labels "cat", "dog") | 79% / 65% (proposals right / objects found) after 8 photos, the same after 16, 75% / 71% after 32. Training 2.1 / 3.6 / 6.8 min | Better than predicted, but see D2 |
| D2. Learning loop (labels "feline", "canine") | **0% / 0% after 8 photos, 17% / 18% after 16, 20% / 18% after 32**; same training times | 40/20, 60/40, 75/60: **far off** |
| E. Export | 43 of 43 objects in COCO and YOLO; outlines identical to what went in (median IoU 1.000, lowest 0.992; boxes 0.986 / 0.945); split 23 / 6 / 3; one YOLO line per object; Ultralytics accepts `data.yaml` (after the fix below) | Right; the suspected `data.yaml` problem was real |
| F. Odd files | After the fix below, all 19 accepted files work (box IoU 0.935–0.939 on full-size copies; the browser shows the same pixels the AI gets, mean difference 5–8 of 255) and the 4 bad files are skipped by name. 8000×6000 is fine (box 1.0 s) | Right, including both expected problems |

**What it found, and what was done (all fixes checked by rerunning the set and by `app/backend/test_app.py`):**

1. **TIFF showed no image, and 16-bit images reached the AI pure white** (F). Edge and Chrome can't show TIFF; PIL clips 16-bit values to 255. Before the fix: browser 0×0 for both TIFFs; the AI's picture differed from the person's by 133 of 255 on average (a click scored IoU 0.09). Now TIFF and 16-bit uploads are stored as 8-bit PNG, scaled the way browsers show them.
2. **The YOLO export's `data.yaml` pointed at the folder training is started from** (E). With `path: .`, Ultralytics looked for `images/valid` in its own working folder and refused the dataset; without the line it reads the folders next to `data.yaml`. Checked both ways on the same export.
3. **A training crash closed the whole app** (D, first run). Windows logged an access violation inside polars (`_polars_runtime.pyd`), which Ultralytics uses to read its `results.csv` after each epoch; once only, at the first epoch of the second training in the same server process, not reproduced in a standalone process. Training now runs in a process of its own: a crash fails that training ("training stopped unexpectedly", log in `loop/train.log`) and the app keeps running. Test: a training process that dies leaves the app answering, and training again works. Cost: about 10 s of start-up per training.
4. **The "new label" default does not carry over from defects** (C). Ordinary objects sit at a median closeness of 0.605 to their own label's average; the VisA threshold is 0.659, so two in three get the note, which also blocks pre-selection. Set the VisA way (at most 5 in 100 false notes) on these objects it would be 0.34. One fixed number cannot serve both kinds of image; **decided: left as it is and reported** (Decisions below).
5. **First click on large objects picks a part** (A). 15 of 34 large objects score under 0.5 after the first click (a clock's face, a stop sign's lettering); the second click fixes 12 of them. The first-mask rule (SAM's highest score) was set on defects; this is its cross-domain check. **Tested in the follow-up below: no other rule does better overall, so it stays.**
6. **The learning loop learns a new label only weakly on these settings** (D2). D's good numbers come from COCO: with the labels "cat" and "dog", Ultralytics starts the model from COCO's own cat and dog knowledge. With names COCO doesn't know, 30 epochs on up to 32 photos find 3 of 17 objects. **For the report:** the loop works end to end, but its proposals help only on labels close to what the model was pretrained on, unless it trains longer or on more photos.

Not a problem: the odd file at 64 px scores lower (0.78) because the photo is 64 px wide; the test client's first attempt at D failed on a dropped connection (uvicorn closes idle connections after 5 s), fixed with one retry in `testbench.py`.

## Decisions (mine, 2026-11-29)

- **"Maybe a new label?" (finding 4): "Leave it, report it".** No change; a limitation in the report.
- **Learning loop on new labels (finding 6): "Report as a limitation".**
- **First click on large objects (finding 5): "Test rules first".** Below.

## Follow-up: which first-click mask for whole objects? (prediction written before the run)

Set A's 102 objects again, offline, through the app's own outline code (`ai.Outline`, its whole-object path with zoom), the same simulated clicks; only the choice among SAM's 3 first-click masks changes:

- **score** (now): SAM's most confident mask.
- **largest:** the biggest of the 3.
- **near:** the biggest whose confidence is within 0.1 of the most confident (prefer the whole object when SAM is about as sure).
- **best of 3:** the one closest to the true outline (peeks at the answer: the most any rule could get).

Rule, written before the run: switch the app to another rule only if it raises IoU after 1 click over all objects by at least 0.05 without lowering small objects by more than 0.02. **Prediction:** "score" reproduces set A (0.61 after 1 click); "largest" lifts large objects to about 0.80 but drops small ones to about 0.45 (it grabs the table under the bottle); "near" lifts large objects to about 0.75 and keeps small ones at 0.55, about 0.66 overall, and passes the rule; best of 3 about 0.75.

**Result (2026-11-29, `results.md`, `results/rules.json`):** "score" offline gives set A's number exactly (0.607 after 1 click, as through the API), so the offline path is the app's.

| IoU after 1 click (all / small / medium / large) | after 5 clicks (all) |
|---|---|
| score (now): 0.61 / 0.56 / 0.68 / 0.58 | 0.85 |
| largest: 0.51 / **0.28** / 0.48 / **0.78** | 0.84 |
| near: 0.62 / 0.57 / 0.69 / 0.60 | 0.84 |
| best of 3 (peeks): 0.75 / 0.68 / 0.77 / 0.79 | 0.85 |

"Largest" fixes large objects but grabs whatever surrounds a small one (better than "score" on 22 objects, worse on 39); "near" changes little (better on 6, worse on 2). **By the rule: no switch; "score" stays.** Prediction: right for "score", "largest" on large objects and best of 3; wrong for "near" (predicted to pass) and for how far "largest" drops small objects (0.28, not 0.45). After 5 clicks every rule ends at 0.84–0.85: the choice only matters for the first click, where Bigger / Smaller (Tab) already lets the person step to the whole object. The gap to best of 3 (0.14) shows room for a rule that knows the object's size, not tested.

## Follow-up 2: is the learning loop's weak result the cut-off or too little training? (prediction written before the run)

Asked 2026-11-29: "is the learning loop really viable?"; chose "Quick check first". The 32-image model from D2 (labels "feline", "canine"; still on disk) proposes on the same 10 unseen photos, now with every confidence kept; scored as in D at the app's cut-off (0.25) and lower ones (0.1, 0.05, 0.01). **Prediction:** partly the cut-off: at 0.05 it finds about 8 of 17 objects, but only about 30% of its proposals are right; at 0.01 it finds about 11 with mostly wrong proposals. If so, the objects are there but the model is unsure (too little training); if even 0.01 finds under 5, it has not learned the labels at all.

**Result (2026-11-29, `results/loopconf.md`):**

| Cut-off | Proposals right | Objects found | Found, label ignored |
|---|---|---|---|
| 0.25 (the app's) | 3/15 (20%) | 3/17 | 7/17 |
| 0.1 | 4/32 (12%) | 4/17 | |
| 0.05 | 4/45 (9%) | 4/17 | 10/17 |
| 0.01 | 6/200 (3%) | 6/17 | |

**The cut-off is not the problem:** lowering it adds wrong proposals far faster than right ones, and 11 of the 17 objects get no right proposal at any confidence. Ignoring the label, it finds 7 of 17 at the app's cut-off: the model has partly learned where the objects are, but mostly gives the wrong one of the two labels. Prediction wrong (4 found at 0.05, not 8). Reading: too little training for labels new to the model (30 epochs on about 25 photos is roughly 100 update steps); more epochs or more photos may help, not measured. For the report: the loop works end to end but is not yet a time-saver for new labels in the first few dozen images.

## Follow-up 3: does longer training fix it? (prediction and rule written before the run)

Asked 2026-11-29 after follow-up 2 ("sure run it but give me an estimate first", then "yes"). D2's 32 images, the same split and the app's training code (`ai.train_detector`), **100 epochs instead of 30**, into a separate folder; scored like follow-up 2 on the same 10 unseen photos. **Rule:** at least 9 of 17 objects found with the right label at the app's cut-off (0.25) → propose that the app trains longer when it has few images (with the time cost); 5 or fewer → the limitation stands; in between → "more training helps somewhat". **Prediction:** about 22 minutes of training; 8 of 17 found with the right label, about 55% of proposals right, 11 of 17 found with the label ignored ("helps somewhat").

**Result (2026-11-29, `results/longer100.md`):** trained in 22.9 minutes (prediction right).

| Cut-off | 30 epochs: proposals right / found / found, label ignored | 100 epochs: the same |
|---|---|---|
| 0.25 (the app's) | 3/15 (20%) / 3/17 / 7/17 | 4/15 (27%) / **4/17** / 6/17 |
| 0.05 | 4/45 (9%) / 4/17 / 10/17 | 5/22 (23%) / 5/17 / 8/17 |
| 0.01 | 6/200 (3%) / 6/17 / – | 6/37 (16%) / 6/17 / 11/17 |

**By the rule: 4 of 17, so the limitation stands.** Three times the training gives one more object; the model gets more selective (37 proposals at 0.01 instead of 200) but not better at finding. Its own score on its 6 held-out photos rose from 0.55 to 0.79 mAP50 while the 10 unseen photos barely moved: with so few photos it fits the ones it has. Prediction wrong (8 of 17 expected). **For the report:** on labels new to its model, the learning loop doesn't become useful within the first 32 images, with 30 or 100 epochs on a CPU; what it would take (hundreds of images, a GPU, or another approach) is not measured.

## Follow-up 4: does a small-data training recipe fix the learning loop? (prediction and rule written before the run)

Asked 2026-11-30 after reading another team's project for the same course (ideas only, re-measured here): their controlled check found Ultralytics' automatic settings ruin a pretrained detector on a few dozen images, and a small fixed learning rate with an update after every batch keeps it. Checked on ours: Ultralytics adds up gradients until it has seen 64 images (its nominal batch size) before each update, so with about 26 training images in batches of 8 our 30-epoch run made **only about 15 updates** (100 epochs: about 50), at the automatic learning rate (AdamW, 0.0017). D2's 32 images, split and starting model again, with: batch 4 and an update after every batch, at least 300 updates (43 epochs), AdamW at a fixed 5·10⁻⁵ with about 100 warm-up steps, the backbone frozen (under 50 images). Scored like follow-ups 2 and 3. **Rule:** at least 9 of 17 objects found with the right label at the app's cut-off → adopt the recipe in the app and drop "experimental"; 5 or fewer → the limitation stands. **Prediction:** 10 of 17 found, 60% of proposals right; about 10 minutes of training.

**Result (2026-11-30, `results/recipe.md`):** trained in 13.4 minutes (43 epochs of 7 updates each).

| At the app's cut-off (0.25) | Ultralytics' automatic settings, 30 epochs / 100 epochs | Small-data settings |
|---|---|---|
| Objects found with the right label | 3 / 17, 4 / 17 | **11 / 17 (65%)** |
| Proposals right | 20%, 27% | **61%** (11 of 18) |
| Found, label ignored | 7 / 17, 6 / 17 | 14 / 17 |
| Found at cut-off 0.05 | 4 / 17, 5 / 17 | 15 / 17 (33% of proposals right) |

**By the rule: adopted.** The learning loop's weakness was its training settings (about 15 updates at a high learning rate), not the approach. Prediction right (10 of 17 and 60% predicted; 11 of 17 and 61%). The app now trains with these settings (`ai.loop_args`; the test bench calls the same function), and the learning loop is no longer marked experimental. Not re-measured with the new settings: 8 and 16 images, and labels COCO knows.

**On the GPU (prediction written before the run, 2026-11-30):** the app now uses the laptop's RTX 3060 when present, where the settings take batches of 13 instead of 4 (the same rule: half the training images, at most 16 on a GPU), so the run is repeated there. Prediction: 9–13 of 17 found (about the CPU's 11), training about 3 minutes.

**Result on the GPU (`results/recipe_gpu.md`):** the same quality, 11 of 17 found and 61% of proposals right (label ignored: 15 of 17), in **6.6 minutes** instead of 13.4. Quality as predicted; time not: batches of 13 mean 2 updates per epoch, so 300 updates take 150 epochs, and Ultralytics checks its held-out photos after every epoch.

## Follow-up 5: effort without a stopwatch (counting actions)

Idea from the same project: compare the clicks the app needs with the fewest polygon points a *perfect* manual annotator would need for the same overlap (the true outline simplified as far as it allows, Douglas-Peucker; a lower bound for real hands, so it favours manual drawing). On set A's 102 objects, against the clicks measured in set A (20 when a bar was never reached). *No prediction was written before this run (my slip); the result is reported as it came.* `results/counting.md`, `results/counting.json`.

| Objects | Manual points for 85% (mean / median) | App clicks for 85% (mean) | Fewer actions | Only objects the app got to 85% (n) | For 90%: points / clicks |
|---|---|---|---|---|---|
| All | 8.9 / 7.5 | 6.6 | **1.4×** | 2.0× (87) | 10.9 / 12.2 |
| Small | 7.2 / 6.5 | 10.8 | **0.7×** | 0.8× (25) | 8.8 / 18.4 |
| Medium | 9.8 / 8 | 6.4 | 1.5× | 2.3× (29) | 12.1 / 12.4 |
| Large | 9.8 / 9 | 2.6 | **3.8×** | 4.7× (33) | 11.9 / 5.8 |

Even against a perfect hand, the app needs far fewer actions on large and medium objects (3.8× and 1.5×). On small objects it needs more (0.7×): they rarely reach 85% (COCO's hand-drawn polygons are coarse there) and hit the 20-click cap; at the stricter 90% bar the app needs more actions overall. An action is not a second: a click is a rough point, a polygon point must sit on the edge; for scale, COCO's polygon outlines took about 79 s per object (Lin et al., 2014, as derived by Cheng et al., CVPR 2022), extreme clicking about 7 s per box (Papadopoulos et al., ICCV 2017). The timed test measures seconds.

## How to run

```
python experiments/app-testbench/testbench.py build          # ~25 MB of photos into data/testbench/
# the app with its own data folder, so test projects stay out of yours:
$env:DATA_DIR = "data/testbench/app_data"; cd app/backend; ../../.venv/Scripts/python -m uvicorn main:app --port 8010
python experiments/app-testbench/testbench.py run A B C D D2 E F   # writes results.md (about 45 min on a laptop CPU)
```

A rerun refuses to reuse an existing test project: delete `data/testbench/app_data/` first.
