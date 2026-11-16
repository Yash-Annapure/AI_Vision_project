"""Layer 3 look: do defect types separate when a defect is described by image features averaged inside its outline?

Two feature sources, exactly as layer 2 runs them (look2.Extractor): WideResNet-50 layers 2+3 at 256 px (PatchCore's
features, already computed by layer 2 in the app) and DINOv2 ViT-S/14 at 448 px (AnomalyDINO's). Two ways of reading
the outlined area: the whole photo, or a zoomed crop around the outline (layer 1's box rule: 1.4 x the outline's
longer side, at least 256 px). The simplest classifier that learns from saved labels: each type's average of k saved
examples (nearest prototype, cosine). The outline is VisA's own (layer 1's real outline comes in the experiment).
  python look3.py    # self-test, no model or data needed
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer2-look"))
import look2  # noqa: E402  feature extractors (and run: data paths, defect regions)

run = look2.run
PRODUCTS = ["pcb4", "macaroni1"]  # 7 types incl. layer 1's weakest (Missing); 6 types incl. scratches vs cracks
FEATURES = ["patchcore", "dino"]  # look2.Extractor kinds
READS = ["whole", "crop"]
K, DRAWS, SEED, MIN_SIDE = 5, 50, 0, 256
COLORS = {("patchcore", "whole"): "#9ecae1", ("patchcore", "crop"): "#1f77b4",
          ("dino", "whole"): "#fdd0a2", ("dino", "crop"): "#e6550d"}  # blue = WideResNet, orange = DINOv2; dark = crop
NAMES = {"patchcore": "WideResNet", "dino": "DINOv2"}


def crop_box(mask, H, W, min_side=MIN_SIDE):
    """Square window around the outline: 1.4 x its longer side, at least min_side, shifted to stay inside the photo."""
    ys, xs = np.nonzero(mask)
    side = min(int(max(1.4 * max(np.ptp(ys), np.ptp(xs)) + 1, min_side)), H, W)
    y0 = int(np.clip((ys.min() + ys.max()) // 2 - side // 2, 0, H - side))
    x0 = int(np.clip((xs.min() + xs.max()) // 2 - side // 2, 0, W - side))
    return x0, y0, x0 + side, y0 + side


def pool(grid, mask):
    """Average of the grid's features, each cell weighted by the share of it the outline covers (a defect smaller
    than a cell still counts, with a small weight); unit length."""
    h, w, d = grid.shape
    wts = torch.from_numpy(cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)).flatten()
    assert wts.sum() > 0, "outline vanished on the feature grid"
    return F.normalize((grid.reshape(-1, d).cpu() * wts[:, None]).sum(0) / wts.sum(), dim=0)


def embed(ext, product):
    """One row per defect region (key, type, size) and its pooled feature for each read: (frame, {read: N x d})."""
    rows, feats = [], {r: [] for r in READS}
    for _, path, regs in run.cases(run.DATA, {"skipped": 0}, products={product}):
        rgb = run.rgb_of(path)
        whole = ext(rgb)
        for r, (name, gt) in enumerate(regs):
            x0, y0, x1, y1 = crop_box(gt, *rgb.shape[:2])
            feats["whole"].append(pool(whole, gt))
            feats["crop"].append(pool(ext(rgb[y0:y1, x0:x1]), gt[y0:y1, x0:x1]))
            rows.append(dict(product=product, photo=path.stem, region=r, defect=name, side=float(np.sqrt(gt.sum()))))
    D = pd.DataFrame(rows)
    check_keys(D)
    return D, {r: torch.stack(v) for r, v in feats.items()}


def check_keys(D):
    assert not D.duplicated(["product", "photo", "region"]).any(), "duplicate (product, photo, region) keys"


def episodes(D, X, k=K, draws=DRAWS, seed=SEED):
    """A person who saved k labelled defects of each type (from k different photos) outlines the rest; each defect
    gets the type whose average of saved examples is closest. No photo is on both sides (a photo used for saving
    gives no test defect). Types on fewer than k + 1 photos are left out. One row per (draw, test defect)."""
    rng = np.random.default_rng(seed)
    photos = D.groupby("defect").photo.unique()
    types = sorted(t for t, p in photos.items() if len(p) > k)
    out = []
    for draw in range(draws):
        support = {}
        for t in types:
            for p in rng.choice(photos[t], k, replace=False):
                support.setdefault(t, []).append(rng.choice(D.index[(D.defect == t) & (D.photo == p)]))
        used = set(D.photo[[i for v in support.values() for i in v]])
        test = D.index[D.defect.isin(types) & ~D.photo.isin(used)]
        assert not set(D.photo[test]) & used and not set(test) & {i for v in support.values() for i in v}
        protos = F.normalize(torch.stack([X[support[t]].mean(0) for t in types]), dim=1)
        pred = (X[test] @ protos.T).argmax(1).numpy()
        out.append(D.loc[test, ["product", "photo", "region", "defect"]].assign(draw=draw, pred=np.array(types)[pred]))
    E = pd.concat(out, ignore_index=True)
    assert not E.duplicated(["draw", "product", "photo", "region"]).any()
    return E


def scores(E):
    """Per (product, feature, read, draw): plain accuracy, balanced accuracy (mean of each type's share right) and
    the two baselines (always the most common type; balanced chance = 1 / types)."""
    t = E.assign(right=E.defect == E.pred).groupby(["product", "feature", "read", "draw", "defect"]).right.agg(
        n="size", right="sum").reset_index()
    S = t.assign(rate=t.right / t.n).groupby(["product", "feature", "read", "draw"]).agg(
        right=("right", "sum"), test=("n", "sum"), top=("n", "max"), balanced=("rate", "mean"), types=("n", "size"))
    return S.assign(accuracy=S.right / S.test, commonest=S.top / S.test, chance=1 / S.types).reset_index()


def summarize(E, D, path=HERE / "results.md"):
    """results.md, regions.csv and predictions.csv (next to it). Returns the results.md path."""
    D.to_csv(path.parent / "regions.csv", index=False)
    E.to_csv(path.parent / "predictions.csv", index=False)
    S = scores(E)
    rng = lambda v: "{:.0f}% [{:.0f}, {:.0f}]".format(100 * v.mean(), *np.percentile(100 * v, [2.5, 97.5]))
    rows = [[p, NAMES[f], r, int(s.types.iloc[0]), f"{s.test.mean():.0f}", rng(s.accuracy),
             f"{100 * s.commonest.mean():.0f}%", rng(s.balanced), f"{100 * s.chance.iloc[0]:.0f}%"]
            for (p, f, r), s in S.groupby(["product", "feature", "read"], sort=False)]
    lines = ["# Layer 3 look: results", "",
             f"Generated by `look3.summarize`. A look on two products, not the decision. Each draw simulates a person "
             f"who saved {K} labelled defects of each type (from {K} different photos); every other defect (from other "
             f"photos) gets the type whose average of saved examples is closest. {DRAWS} draws; [ ] = middle 95% of "
             f"the draws (how much the result depends on which {K} examples were saved). Outlines are VisA's own.", "",
             run.md_table(["Product", "Features", "Read", "Types", "Test defects per draw", "Right type",
                           "Always the most common type", "Right type, per type (balanced)", "Chance, per type"], rows),
             "",
             "- **Read:** whole = features of the whole photo; crop = features of a zoomed window around the outline.",
             "- **Right type:** share of test defects that get their true type as the first suggestion.",
             "- **Always the most common type:** what a model that never looks would score on the same defects; "
             "\"right type\" must beat it to mean anything.",
             "- **Right type, per type (balanced):** the share right for each type, averaged over types, so the "
             "common type doesn't hide the rare ones; chance is 1 / number of types.",
             "- Types on fewer than 6 photos are left out (not enough to save 5 and test one)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def selftest():
    m = np.zeros((1000, 1500), bool)
    m[10:20, 1490:1500] = True  # tiny, at the edge
    x0, y0, x1, y1 = crop_box(m, 1000, 1500)
    assert (x1 - x0, y1 - y0) == (256, 256) and x1 == 1500 and y0 == 0  # minimum side, shifted inside
    m[:] = False
    m[100:900, 100:200] = True  # tall: 1.4 x 800 > photo height
    assert crop_box(m, 1000, 1500)[3] - crop_box(m, 1000, 1500)[1] == 1000
    grid = torch.zeros(4, 4, 2)
    grid[0, 0] = torch.tensor([1.0, 0.0])
    grid[3, 3] = torch.tensor([0.0, 1.0])
    m = np.zeros((400, 400), bool)
    m[5:8, 5:8] = True  # 9 px, far smaller than one 100 px cell
    assert torch.allclose(pool(grid, m), torch.tensor([1.0, 0.0]))
    # two well-separated types: every suggestion right, no saved photo in the test set
    rng = np.random.default_rng(1)
    D = pd.DataFrame(dict(product="p", photo=[f"{i:03d}" for i in range(40)], region=0, defect=["a"] * 30 + ["b"] * 10))
    X = F.normalize(torch.tensor(np.r_[rng.normal([5, 0], 1, (30, 2)), rng.normal([0, 5], 1, (10, 2))]).float(), dim=1)
    E = episodes(D, X, draws=3)
    assert (E.defect == E.pred).all() and len(E) == 3 * 30
    S = scores(E.assign(feature="f", read="r"))
    assert np.allclose(S.balanced, 1.0) and np.allclose(S.commonest, 25 / 30) and np.allclose(S.chance, 0.5)
    print("selftest ok")


if __name__ == "__main__":
    selftest()
