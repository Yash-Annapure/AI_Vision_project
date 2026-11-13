"""Layer 1 extras: a box drag instead of the first click, and a cleanup of the mask the person sees.

Used by layer1_extras.ipynb (looks); the rule and prediction go in README.md before any data-lab run.
  python extras.py    # self-test, no model needed
"""
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer1-zoom"))
import zoom  # noqa: E402  zoom code (window rules, run_arm), which reuses the head-to-head's run.py

run = zoom.run


def loose_box(gt, key):
    """The defect's box drawn loosely, as a person drags it: each side moved out by 2 px plus 0-20% of the box size.
    Random per defect, fixed by `key`, so every run gets the same box."""
    ys, xs = np.nonzero(gt)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    size = np.array([x1 - x0, y1 - y0, x1 - x0, y1 - y0])
    d = 2 + np.random.default_rng(zlib.crc32(key.encode()) + run.SEED).uniform(0, 0.2, 4) * size
    H, W = gt.shape
    return float(max(0, x0 - d[0])), float(max(0, y0 - d[1])), float(min(W, x1 + d[2])), float(min(H, y1 + d[3]))


def cleanup(mask, pts, lbl, box=None, r=3):
    """Keep only the mask pieces touching a positive click (within r px) and, with a box, the pieces inside it.
    If nothing qualifies, the mask is left as it is (never wiped). VisA regions are single connected pieces."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8))
    if n <= 2:  # background + at most one piece: nothing to remove
        return mask
    keep = set()
    for (x, y), positive in zip(pts, lbl):
        if positive:
            keep |= set(np.unique(lab[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]).tolist())
    if box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        keep |= set(np.unique(lab[y0:y1, x0:x1]).tolist())
    keep.discard(0)
    return np.isin(lab, list(keep)) if keep else mask


def selftest():
    m = np.zeros((100, 100), bool)
    m[40:60, 40:60] = True  # the defect
    m[5:8, 5:8] = True  # a stray speck
    c = cleanup(m, [(50, 50)], [1])
    assert c[50, 50] and not c[6, 6]  # speck gone, defect kept
    assert cleanup(m, [(90, 90)], [1]).sum() == m.sum()  # click touches nothing: unchanged
    assert cleanup(m, [(6, 6)], [0]).sum() == m.sum()  # negative clicks don't keep pieces
    c = cleanup(m, [], [], box=(35, 35, 65, 65))
    assert c[50, 50] and not c[6, 6]  # box start: pieces inside the box
    g = np.zeros((100, 100), bool)
    g[40:60, 40:60] = True
    x0, y0, x1, y1 = loose_box(g, "t")
    assert 34 <= x0 <= 38 and 62 <= x1 <= 66 and loose_box(g, "t") == (x0, y0, x1, y1)  # 2-6 px loose, repeatable
    print("selftest ok")


if __name__ == "__main__":
    selftest()
