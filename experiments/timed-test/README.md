# Timed test: manual vs AI-assisted

The app's Timed test tab (project page) times one person annotating the same kind of images with the AI off and on; the protocol is in the main `README.md` and `docs/app_notes.md`.

## The photos (picked 2026-11-30)

60 everyday photos (COCO val2017, chosen by the user; in the repository as `data/timed_test/everyday_60.zip`, with the timed sets `everyday_20/` and `visa_10_heldout/` and each photo's licence in `data/timed_test/CREDITS.md`) were cut to 30, since all 60 would take too long (asked: "can we do maybe 30? can you curate it so that we have a diverse photos not repetative?"). `pick.py` does it; `photos.json` lists the 30 with their COCO objects and categories, and what was left out and why.

1. **Left out first (8):** photos that would decide the test's time on their own: 2 COCO crowd photos (13 skiers; a room with 13 bottles and 7 chairs), 4 with more than 12 objects (13 to 23), and 2 with nothing of at least 32 × 32 px to outline.
2. **Picked from the other 52:** each next photo adds the most COCO categories not yet in the set; ties go to the photo least like any picked one by look (DINOv2 features of the whole photo, the app's own label model).

| 30 photos | Categories (of 52) | Look-alike pairs (similarity > 0.8 / > 0.7) | COCO objects |
|---|---|---|---|
| **Picked by content (used)** | **52** | **0 / 0** | 162 (122 of 32 px or more) |
| Picked by look only (farthest-point) | 42 | 0 / 0 | 125 |
| Random, 2,000 draws (median, 5–95%) | 40 (36–44) | 0 (0–1) / 2 (0–4) | 146 (126–165) |

Predictions, written before each run: by look about 48 categories against about 44 at random (got 42 against 40: barely better than random, since it favours plain, odd-looking photos); by content about 50 categories with more objects, about 150 (got 52 and 162). The 0.8 look-alike line was set before the run; it turned out to separate only one pair in all 60 (two tennis players, 0.85), so 0.7 was added after seeing the closest pairs (two stop signs, two bathrooms, two baseball scenes); neither picked set has a pair above it.

**Cut to 20** (asked: "for the manual annotation reduce the pictures to like 20 please or its gonna take way too long"): 20 photos give 10 manual images instead of 15. From the 30, each next photo adds the most new categories per object to outline (32 px or more), ties to fewer objects (`photos_20.json`, `data/timed_test/everyday_20`):

| 20 of the 30 | Categories (of 52) | Objects of 32 px or more (all) | Busiest photo |
|---|---|---|---|
| **New categories per object (used)** | **44** | **65** (94) | 7 |
| Most new categories | 44 | 67 (97) | 9 |
| Fewest objects | 33 | 52 (74) | 5 |

Run: `python experiments/timed-test/pick.py` (repo root, the app's `.venv`; `--look` copies the look-only set instead; writes the 30 and the 20). It needs `data/coco/annotations_trainval2017.zip`.

## One rule per dataset (decided 2026-11-30)

Asked: "i was thinking i'll outlne as much as possible or whats the standard should there be a rule according to the dataset? ... the type of data matters for annotations some want more indepth annotation some don't they are selecitive". The standard is a written rule per dataset, the same for every image: PASCAL VOC labels every object of its classes and flags tiny or hidden ones "difficult"; COCO labels every instance of 80 classes and groups the rest after 10–15 as a crowd; Open Images groups more than 5 overlapping objects; KITTI doesn't score objects under 25 px tall; LVIS labels each class fully on only some images; Cityscapes has a fine level (over 1.5 h per image) and a coarse one (under 7 min); MVTec AD and VisA outline every defect pixel-exact. "As much as possible" is Cityscapes-fine work and would drift between the two modes. Chose "COCO-style, 32 px min" for the everyday photos and a second short test on VisA defects with the Small details setting, to show the original scope (industrial defects) running through the same general app; and scoring accuracy against the ground truth afterwards. The rules are in each project's instructions (`make_projects.py`).

| Project | Setting | Rule (shortened) | Images |
|---|---|---|---|
| Timed test: everyday photos | Whole objects, no preset labels | Every object you can name of at least ~32 px; things, not surfaces; each object on its own, at most 10 alike; visible part of hidden objects | 20 of the 30 above (see below) |
| Timed test: VisA defects (small details) | Small details, label "defect" | Every defect however small, pixel-exact, zoom in; separate defects separate; the Find buttons don't find defects | 10, one per product (`pick_visa.py`, `visa.json`): the image with 1–3 defect regions whose total area is closest to the product's median; 20 regions, 48 to 10,161 px |

## Predictions (written before the test)

- **Everyday photos:** AI-assisted at least 2× faster per object (likely 1.5–4×: Find everything plus clicks against drawing polygons), less per image since AI mode may find more objects; accuracy against COCO's outlines about 0.8 IoU in both modes, AI not worse; AI mode finds more of COCO's objects of 32 px or more.
- **VisA defects:** about the same speed in both modes (0.7–1.5×): the Find buttons don't help, and small objects need several clicks (the counting check found 0.7× on small objects); accuracy about 0.6–0.7 IoU (layer1-zoom: 0.688 after 5 clicks), manual similar or lower on the tiniest defects; the same defects found in both modes, since the person has to spot them either way.

## Accuracy against the ground truth (`score.py`)

After the test: `python experiments/timed-test/score.py <project id> coco|visa`. Each saved outline is paired with at most one ground-truth object (best IoU first); found = IoU of 0.5 or more; only the objects the rule asks for count (COCO 32 × 32 px or more, every VisA defect region); outlines with no partner count as extra (COCO has no trees, poles or signs' backs). Warm-ups are left out, as in the app's report.

Checked before the test (predictions first): on the test bench's Test D project, whose 43 outlines were saved from COCO's own polygons, every one is found with no extras, median IoU 0.97 (lowest 0.93, small dogs): drawing the same polygon twice differs at the edge pixels, so about 0.97 is the ceiling (`results/2acc29a8_accuracy.*`). The VisA path, on a made-up project holding one of candle 017's two defect regions as its only outline: 1 of 2 found, IoU 1.00.

## Results (2026-11-30, one annotator)

Full tables: `results/summary.md` (per object = total active time ÷ objects, ranges from resampling images), the app's reports `results/everyday_report.md` and `results/visa_report.md`, per image and per object CSVs, and the accuracy files `results/39ed1a42_accuracy.md` (everyday) and `results/c91b97bb_accuracy.md` (VisA). Figure: `docs/figures/timed_test.png`.

| | Everyday photos, manual | Everyday photos, AI | VisA defects, manual | VisA defects, AI |
|---|---|---|---|---|
| Timed images | 9 | 9 | 4 | 4 |
| Total active time | 7 min 20 s | 5 min 10 s | 70 s | 65 s |
| Objects outlined | 16 | 33 | 5 | 5 |
| Seconds per object (total ÷ objects) | 27.5 [22.4, 35.1] | 9.4 [5.5, 17.1] | 14.0 [12.7, 16.0] | 13.0 [10.3, 17.0] |
| Clicks per object | 31.9 | 1.5 | 8.4 | 3.4 |
| Found against the ground truth (IoU ≥ 0.5) | 11 of 35 (31%) | 13 of 24 (54%) | 1 of 5 | 5 of 9 |
| IoU of found objects, median | 0.90 | 0.92 | 0.63 | 0.73 |

- **Everyday photos:** AI 2.9× faster per object [1.6, 5.5], 1.8× per image [1.0, 2.7]; prediction "at least 2×, likely 1.5–4×": right. As accurate (prediction about 0.8 in both: both higher) and more of COCO's objects covered (prediction right).
- **VisA defects (held out):** 1.1× per object [0.8, 1.4]; prediction "about the same, 0.7–1.5×": right. Accuracy 0.73 vs 0.63 (prediction 0.6–0.7, manual similar or lower: right); "the same defects found in both modes": wrong, AI matched more at the 0.5 bar. Small sample (5 and 9 defects).
- **The app's median seconds per object is not used:** accepting several suggestions in a row gives each about 0 s, so the median collapsed (21.5 vs 1.0 s on the everyday photos); total time ÷ objects and time per image are unaffected.
- **Sets dropped on the way:** the first VisA set was annotated without the test running (Start annotating opened the images outside it; fixed); the second came from the ten products the zoom and first-click settings were tuned on (tuning leakage), so the defect test moved to the held-out fryum and pipe fryum (`fetch_heldout.py`, `pick_visa.py heldout`, `visa_heldout.json`).
