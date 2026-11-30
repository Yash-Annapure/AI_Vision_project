# Timed test: manual vs AI-assisted

The app's Timed test tab (project page) times one person annotating the same kind of images with the AI off and on; the protocol is in the main `README.md` and `docs/app_notes.md`.

## The photos (picked 2026-11-30)

60 everyday photos (COCO val2017, chosen by the user, `data/timed_test/everyday_60`, git-ignored) were cut to 30, since all 60 would take too long (asked: "can we do maybe 30? can you curate it so that we have a diverse photos not repetative?"). `pick.py` does it; `photos.json` lists the 30 with their COCO objects and categories, and what was left out and why.

1. **Left out first (8):** photos that would decide the test's time on their own: 2 COCO crowd photos (13 skiers; a room with 13 bottles and 7 chairs), 4 with more than 12 objects (13 to 23), and 2 with nothing of at least 32 × 32 px to outline.
2. **Picked from the other 52:** each next photo adds the most COCO categories not yet in the set; ties go to the photo least like any picked one by look (DINOv2 features of the whole photo, the app's own label model).

| 30 photos | Categories (of 52) | Look-alike pairs (similarity > 0.8 / > 0.7) | COCO objects |
|---|---|---|---|
| **Picked by content (used)** | **52** | **0 / 0** | 162 (122 of 32 px or more) |
| Picked by look only (farthest-point) | 42 | 0 / 0 | 125 |
| Random, 2,000 draws (median, 5–95%) | 40 (36–44) | 0 (0–1) / 2 (0–4) | 146 (126–165) |

Predictions, written before each run: by look about 48 categories against about 44 at random (got 42 against 40: barely better than random, since it favours plain, odd-looking photos); by content about 50 categories with more objects, about 150 (got 52 and 162). The 0.8 look-alike line was set before the run; it turned out to separate only one pair in all 60 (two tennis players, 0.85), so 0.7 was added after seeing the closest pairs (two stop signs, two bathrooms, two baseball scenes); neither picked set has a pair above it.

Run: `python experiments/timed-test/pick.py` (repo root, the app's `.venv`; `--look` copies the look-only set instead). It needs `data/coco/annotations_trainval2017.zip`.
