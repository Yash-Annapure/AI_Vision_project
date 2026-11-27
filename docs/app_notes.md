# App notes: what the experiments decided the app must do

Collected while the experiments run, so nothing is lost before the app is built. Each line says where it was decided.

## Scope: a general-purpose platform (professor's clarification, decided 2026-11-27)

Any images, labels defined per project, AI that still helps on new image types and new classes (`report_notes.md`). Industrial defects remain the in-depth test case (the hardest: tiny, faint objects); the app itself assumes no dataset.

- **Wording:** neutral throughout ("image", "object", "label"); inspection words only inside the optional inspection module.
- **Labels per project:** set at creation, added while annotating, renamed (annotations and layer 3's track record follow; renaming onto another label merges them), deleted only when unused (no annotation is lost).
- **Layer 1, Bigger / Smaller (Tab / Shift+Tab):** right after the first click the person steps through SAM's 3 candidate masks (a wheel, or the whole car?); bigger than the zoomed window's biggest, or a candidate cut off by the window, means a look at the whole image (one more model pass). The default stays the smallest (tuned on defects).
- **Layer 2 = optional inspection module:** off unless normal images are uploaded; its panel is hidden otherwise.
- **Layer 3:** learns any label from the person's saves (DINOv2 is a general-purpose model); cross-domain check planned.

## Quality checks inside the app, decided 2026-11-13 (`report_notes.md`)

Every check, because they are also good internal feedback data ("its really good internal feedback data"):

- **Gold items:** images with a known answer (VisA ground truth) mixed invisibly into the queue; measures each person's accuracy with the tool.
- **Accepted without change:** log every AI suggestion accepted unchanged, and send a sample of them to review (the standard guard against automation bias).
- **Dismissals and overrides logged:** a rising rate is the early sign that people stop trusting the highlights.
- **Double labeling of a share of images:** agreement between people per defect type; low agreement points to unclear guidelines.
- **Routing:** highlight only when unsure, offered outline when sure (layer 2 below).
- **Outside the app:** the customer's own checks (for example sampling on the line, ISO 2859-1); the report says how the tool fits into them.

**Realistic failure test:** the classmate study measures **person alone vs person + AI**: share of defects found (per defect type), outline quality against the ground truth, time, and how often a bad suggestion was accepted. The reference point from the literature: a person alone catches about 80% of defects.

## Layer 2 (proposals), decided 2026-11-13 (`docs/layer1_limitations.md`)

- **Model: PatchCore tiled** (decided 2026-11-15, `experiments/layer2-choice/README.md`): WideResNet-50 features on 2×2 overlapping tiles, 1% coreset memory per tile, built per product from good photos; handles 82% of photos correctly (balanced) on all 10 products, catches 76% of defects; lighter and about 4× faster than AnomalyDINO tiled, which caught 1.6 points more (within the 5-point margin). Open: the false-alarm budget needs more threshold photos (10% instead of 5% with 50).

- **Highlight, not a message:** areas that differ from good parts get a visual glow; no defect name at that moment.
- **No automatically offered outlines (decided 2026-11-15):** tested twice (`experiments/layer2-handover/`, `experiments/layer2-handover2/`): no offer rule reached the 70% bar (best 48%); about three quarters of layer 2's hottest spots sit on no defect. Layer 2 points (flag, glow, golden sample); the person outlines with layer 1 (clicks or the box tool). Offered outlines are future work.
- **When nothing is found:** "No anomalies found. Small or faint defects can still be missed."
- **"Not a defect" button** on highlights; a dismissal adds that area to layer 2's memory of normal (training-free memory-bank correction), so the same false alarm doesn't come back.
- **Quality-of-life features (chosen 2026-11-13, options 1, 2, 3, 5, 6, 7 of the research in `report_notes.md`):**
  1. **Golden-sample view:** a matching good photo next to the flagged one (side by side, 1 s toggle, or see-through overlay), picked from several good photos.
  2. **"Why flagged":** the few good patches that look closest to the flagged area.
  3. **Sensitivity as a false-alarm budget:** "at most N false highlights per 100 good photos"; the threshold is set from good photos to keep that promise.
  5. **Most suspicious photos first** in the work queue, with a random share kept (ranking alone under-samples small, faint defects).
  6. **Drift check:** watch the scores of good photos over time and warn when they shift, so the threshold gets reset.
  7. **Speed:** a small memory of good patches (about 1%), layer 2 runs when the photo opens, CPU export.
  Not chosen: option 4 (extra highlight tidying beyond each method's own default smoothing).
- **Success rules (from established methods, `report_notes.md`):** alarm threshold set from good photos only (MVTec AD 2 rule: mean + 3 standard deviations of the anomaly scores on defect-free photos); worth having if it handles at least 7 of 10 photos correctly (below about 70% an aid is worse than none, Wickens & Dixon 2007); catch rate reported per defect type, especially layer 1's weak types.

## Layer 3 (defect type), decided 2026-11-16 (`experiments/layer3-choice/README.md`)

- **When:** after the person saves an outline (layer 1), layer 3 suggests its type; it names the type only (not filtering layer 2's highlights).
- **Model: DINOv2 ViT-S/14** at 448 px on a **zoomed crop** around the outline (layer 1's box rule: 1.4 × the outline's longer side, at least 256 px; the whole photo was clearly worse, `experiments/layer3-look/`); features averaged inside the outline. On the replayed work queue, all 10 products: shown suggestions right 87% per type (89% overall), against 80% for WideResNet; about 0.35 s per saved outline on a laptop CPU. A second model next to layer 2's WideResNet.
- **Learns from every saved label, no training:** each product keeps one average per type of the saved examples; saving a label updates that average at once. The suggestion is the closest average.
- **What the person sees:** the product's type list sorted by closeness, always. **Pre-selected only per type, when reliable** ("pre-select per type", decided 2026-11-16): a type is pre-selected only while its own suggestions have been right at least 70% of the time. Claude's default for that, to confirm when building: counted over that type's last 10 suggestions; fewer than 5 suggestions so far, the sorted list only.
- **A type nobody has saved yet can't be suggested:** the person picks it from the list or adds it (1–6% of a product's defects in the queue, almost all in the first 20 photos).
- **Known weak types (DINOv2):** pcb4 Burnt 50%, Extra 51%, Damage 61%; candle Chunk of Wax Missing and Wax Melded 68%: the per-type rule keeps these from being pre-selected while they stay below 70%.
- **Accepted unchanged:** logged like layer 2's (anchoring guard, quality checks above); a wrongly accepted type also spoils that type's average, so the review sample matters here too.
- **Track record shown (decided 2026-11-26, "do 1 and 2"):** next to the closest type, "right 7 of last 10" (how often the person kept that type when it was suggested), or "no track record yet": showing how often the AI was right helps people judge when to rely on it (research in `report_notes.md`).
- **"Maybe a new type?" flag (on, decided 2026-11-26, `experiments/layer3-variants/`):** a defect whose closeness to the nearest type average is below 0.659 gets a note and is never pre-selected. On held-out products it caught 58% of first-of-type defects while flagging 4% of known types; the other 42% still get a wrong suggestion without a note (a limitation). Without it, the first defect of an unsaved type gets the closest saved type, always wrong (pcb4 replay: 6 of 7 such defects).
- **Kept: each type's plain average** (centring and nearest single example tested, neither clearly better per type).
- **Checked inside the app (pcb4 replay, `app/backend/check_layer3.py`):** reproduces the experiment (89.0% vs 89.3% shown suggestions right); pre-selected types were right 95.5% of the time.

## Layer 1 (outline from clicks)

- **Model:** SAM 2.1 tiny (`experiments/layer1-head-to-head/README.md`).
- **Zoom, always on:** grow window starting at 256 px around the first click, doubling to 512 px until the mask leaves about 14% room, otherwise the whole photo. Keep the smallest of the 3 first-click masks. When a positive click lands outside the window, cut a new box window (1.4 × the box around the mask and the positive clicks) and ask SAM for one mask from all clicks (`experiments/layer1-zoom/README.md`).
- **Read the whole photo in the background when a photo opens,** so the growth cap's jump to the whole photo adds no wait (zoom README, growth cap).
- **Box tool (optional, next to the click):** the person can drag a box instead of clicking, for when the first click grabs the wrong thing (eye-catching neighbour, whole object). The box sets the zoom window directly (1.4 × its longer side, at least 256 px, the whole photo above 512 px), so it never waits for the window to grow. The box stays as a prompt for the later clicks: it works as a fence that stops the mask spilling onto the surroundings (look E). Clicking stays the default: the box fills small blob-like defects and ends up behind after 5 interactions overall (decided 2026-11-13, `experiments/layer1-extras/README.md`).
- **No automatic cleanup of the mask:** removing pieces that don't touch a click gave no gain and sometimes dropped a real part of a defect (same README).
- **Undo the last click:** reverses the rare late collapses and any misclick (zoom README, v2).
- **View controls for the person: contrast and sharpness.** Brighter, higher-contrast, sharper display so faint defects are easier to see and click. Display only: the model's input is unchanged, because neither filter on the model's view passed the bar set before the look (decided 2026-11-13, `experiments/layer1-extras/README.md`, `report_notes.md`).
