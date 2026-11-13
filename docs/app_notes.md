# App notes: what the experiments decided the app must do

Collected while the experiments run, so nothing is lost before the app is built. Each line says where it was decided.

## Layer 2 (proposals), decided 2026-11-13 (`docs/layer1_limitations.md`)

- **Highlight, not a message:** areas that differ from good parts get a visual glow; no defect name at that moment.
- **Offered outline only when good enough:** accept / adjust / reject, shown only if adjusting is easier than drawing from scratch; otherwise the highlight only.
- **When nothing is found:** "No anomalies found. Small or faint defects can still be missed."
- Suggested, to confirm: a "not a defect" button on glow-only highlights.

## Layer 1 (outline from clicks)

- **Model:** SAM 2.1 tiny (`experiments/layer1-head-to-head/README.md`).
- **Zoom, always on:** grow window starting at 256 px around the first click, doubling to 512 px until the mask leaves about 14% room, otherwise the whole photo. Keep the smallest of the 3 first-click masks. When a positive click lands outside the window, cut a new box window (1.4 × the box around the mask and the positive clicks) and ask SAM for one mask from all clicks (`experiments/layer1-zoom/README.md`).
- **Read the whole photo in the background when a photo opens,** so the growth cap's jump to the whole photo adds no wait (zoom README, growth cap).
- **Box tool (optional, next to the click):** the person can drag a box instead of clicking, for when the first click grabs the wrong thing (eye-catching neighbour, whole object). The box sets the zoom window directly (1.4 × its longer side, at least 256 px, the whole photo above 512 px), so it never waits for the window to grow. The box stays as a prompt for the later clicks: it works as a fence that stops the mask spilling onto the surroundings (look E). Clicking stays the default: the box fills small blob-like defects and ends up behind after 5 interactions overall (decided 2026-11-13, `experiments/layer1-extras/README.md`).
- **No automatic cleanup of the mask:** removing pieces that don't touch a click gave no gain and sometimes dropped a real part of a defect (same README).
- **Undo the last click:** reverses the rare late collapses and any misclick (zoom README, v2).
- **View controls for the person: contrast and sharpness.** Brighter, higher-contrast, sharper display so faint defects are easier to see and click. Display only: the model's input is unchanged, because neither filter on the model's view passed the bar set before the look (decided 2026-11-13, `experiments/layer1-extras/README.md`, `report_notes.md`).
