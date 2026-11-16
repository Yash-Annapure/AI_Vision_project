"""Layer 3 feature choice: WideResNet (free from layer 2) vs DINOv2 for suggesting a defect's type from its outline,
all 10 tuning products (README.md next to this file).

Reuses the look's crop, pooling and simulated labelling (../layer3-look/look3.py): a person who saved k labelled
defects of each type (k = 1, 3, 5, 10, from k different photos); every defect on the other photos gets the type whose
average of saved examples is closest. Crop only (the look: the whole photo is clearly worse). Two outlines: VisA's
own, and grown by 2 px all round (layer 1's outlines aren't exact). Results keyed by (product, photo, region, feature,
outline, k).
  python choice3.py    # self-test, no model or data needed
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer3-look"))
sys.path.insert(0, str(HERE.parent / "layer2-handover2"))
import look3  # noqa: E402  crop_box, pool, episodes, check_keys (brings look2 and run)
import handover2  # noqa: E402  products(), tiers()

run, look2 = look3.run, look3.look2
FEATURES = CHEAP, OTHER = "patchcore", "dino"  # WideResNet (layer 2 computes it anyway), DINOv2
NAMES = look3.NAMES
OUTLINES, KS = ["visa", "grown"], [1, 3, 5, 10]
K_RULE, BAR, MARGIN = 5, 0.70, 0.05  # decision rule (README)
GROW = 2  # px: mean IoU 0.61 with VisA's outline over all 2,623 defects, a bit sloppier than layer 1 (mIoU@5 0.69)
COLORS = {"patchcore": "#1f77b4", "dino": "#e6550d"}
KEY = ["product", "photo", "region"]


def grow(mask, px=GROW):
    """The outline grown by px all round (a sloppier outline, as layer 1 may give)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def embed(ext, product):
    """One row per defect region and its pooled crop feature for each outline: (frame, {outline: N x d}). Both outlines
    share the crop window from VisA's outline (2 px moves it by a few px only), so one model pass per defect."""
    rows, feats = [], {o: [] for o in OUTLINES}
    for _, path, regs in run.cases(run.DATA, {"skipped": 0}, products={product}):
        rgb = run.rgb_of(path)
        for r, (name, gt) in enumerate(regs):
            x0, y0, x1, y1 = look3.crop_box(gt, *rgb.shape[:2])
            grid = ext(rgb[y0:y1, x0:x1])
            feats["visa"].append(look3.pool(grid, gt[y0:y1, x0:x1]))
            feats["grown"].append(look3.pool(grid, grow(gt)[y0:y1, x0:x1]))
            rows.append(dict(product=product, photo=path.stem, region=r, defect=name, area=int(gt.sum())))
    D = pd.DataFrame(rows)
    look3.check_keys(D)
    return D, {o: torch.stack(v) for o, v in feats.items()}


def tally(E, feature, outline="visa", k=K_RULE):
    """Per test defect: draws as a test defect, draws suggested right."""
    return (E.assign(right=E.defect == E.pred).groupby(KEY + ["defect"]).right.agg(tests="size", right="sum")
            .reset_index().assign(feature=feature, outline=outline, k=k))


def simulate(frames, X):
    """Every (product, feature, outline, k): the look's 50 draws, kept per defect (A: draws as a test defect, draws
    suggested right) plus the confusion counts at k = 5 with VisA's outline (C). Same draws for both features."""
    A, C = [], []
    for p, D in frames.items():
        for f in FEATURES:
            for o in OUTLINES:
                for k in KS:
                    E = look3.episodes(D, X[(p, f, o)], k=k)
                    A.append(tally(E, f, o, k))
                    if k == K_RULE and o == "visa":
                        C.append(E.groupby(["product", "defect", "pred"]).size().rename("count").reset_index()
                                 .assign(feature=f))
    A, C = pd.concat(A, ignore_index=True), pd.concat(C, ignore_index=True)
    assert not A.duplicated(KEY + ["feature", "outline", "k"]).any(), "duplicate keys"
    return A, C


def controls(frames, X, seed=1):
    """Two checks in the decision setting (5 saved labels, VisA outline), through the same draws and scoring.
    Types shuffled within each product: must land at chance; clearly above would mean the suggestion sees something
    it shouldn't (a test defect among the saved ones; a photo on both sides is stopped by an assertion in
    look3.episodes, since shuffling gives defects on one photo unrelated labels). Size only (the outline's area, no
    image): how much of the score the defect's size alone explains."""
    rng, shuffled, size = np.random.default_rng(seed), [], []
    for p, D in frames.items():
        Ds = D.assign(defect=rng.permutation(D.defect.to_numpy()))
        shuffled += [tally(look3.episodes(Ds, X[(p, f, "visa")]), f) for f in FEATURES]
        a = np.log(D.area.to_numpy())
        t = torch.tensor((a - a.min()) / (a.max() - a.min()) * np.pi / 2)
        E = look3.episodes(D, torch.stack([t.cos(), t.sin()], 1).float())  # angle: cosine closeness = log-area closeness
        size += [tally(E, f) for f in FEATURES]  # the same numbers in both columns
    return {"types shuffled": score(wide(pd.concat(shuffled))), "size only, no image": score(wide(pd.concat(size)))}


def wide(A, outline="visa", k=K_RULE):
    """One row per test defect: each feature's share of draws suggested right. Both features must have seen the same
    draws (a level comparison)."""
    w = A[(A.outline == outline) & (A.k == k)].pivot_table(index=KEY + ["defect"], columns="feature",
                                                           values=["tests", "right"])
    assert (w["tests"][CHEAP] == w["tests"][OTHER]).all(), "features must see the same draws"
    return pd.DataFrame({f: w["right"][f] / w["tests"][f] for f in FEATURES}).reset_index()


def boot_balanced(w, n=2000, seed=run.SEED):
    """Right type per type (balanced): each defect's share averaged within its type, then over types (every type of
    every product counts once). For each feature: (value, n values on resamples of whole photos); the same resamples
    for both features, so their difference is paired."""
    photo, typ = (pd.factorize(w["product"] + "/" + w[c])[0] for c in ("photo", "defect"))
    T = np.eye(typ.max() + 1)[typ]  # defect x type, one-hot
    idx = np.random.default_rng(seed).integers(0, photo.max() + 1, (n, photo.max() + 1))
    W = np.zeros((n, photo.max() + 1))
    np.add.at(W, (np.arange(n)[:, None], idx), 1)
    W = W[:, photo]
    out = {}
    for f in FEATURES:
        v = w[f].to_numpy()
        with np.errstate(invalid="ignore"):
            out[f] = ((v @ T) / T.sum(0)).mean(), np.nanmean(((W * v) @ T) / (W @ T), axis=1)
    return out


def score(w):
    """For the defects in w: balanced and plain right-type shares per feature with 95% ranges (whole photos
    resampled), DINOv2 minus WideResNet (balanced, paired), always the most common type, chance per type."""
    b, photos = boot_balanced(w), (w["product"] + "/" + w.photo).to_numpy()
    g = w.groupby(["product", "defect"]).size()
    d = b[OTHER][1] - b[CHEAP][1]
    row = dict(types=len(g), defects=len(w), commonest=g.groupby(level=0).max().sum() / g.sum(),
               chance=(1 / g.groupby(level=0).transform("size")).mean(),
               diff=b[OTHER][0] - b[CHEAP][0], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5))
    for f in FEATURES:
        row.update({f"{f}_bal": b[f][0], f"{f}_bal_lo": np.percentile(b[f][1], 2.5),
                    f"{f}_bal_hi": np.percentile(b[f][1], 97.5), f"{f}_acc": w[f].mean()})
        row[f"{f}_acc_lo"], row[f"{f}_acc_hi"] = run.boot_ci(w[f].to_numpy(), photos)
    return row


def curve(A, tiers):
    """One row per scope: all products at every k and outline; each product, each layer 1 tier at k = 5, VisA."""
    rows = [dict(scope="all", k=k, outline=o, **score(wide(A, o, k))) for o in OUTLINES for k in KS]
    w = wide(A)
    w["tier"] = [tiers.get(t, "rare type") for t in zip(w["product"], w.defect)]
    rows += [dict(scope=p, k=K_RULE, outline="visa", **score(g)) for p, g in w.groupby("product")]
    rows += [dict(scope=t, k=K_RULE, outline="visa", **score(w[w.tier == t]))
             for t in ("strong", "middle", "weak", "rare type") if (w.tier == t).any()]
    return pd.DataFrame(rows)


def decide(S):
    """Step 1: a feature source qualifies if its balanced right-type share (k = 5, VisA outlines, all 10 products) is
    at least 70%. Step 2 (non-inferiority): WideResNet wins if it is at most 5 points below DINOv2 (lower end of the
    95% range of WideResNet minus DINOv2 above -5); otherwise DINOv2."""
    r = S[(S.scope == "all") & (S.k == K_RULE) & (S.outline == "visa")].iloc[0]
    ok = [f for f in FEATURES if r[f"{f}_bal"] >= BAR]
    lines = [f"- Step 1, {NAMES[f]}: right type per type (balanced) {100 * r[f'{f}_bal']:.0f}% -> "
             f"{'meets' if f in ok else 'misses'} the {100 * BAR:.0f}% bar" for f in FEATURES]
    lo = -r.diff_hi  # WideResNet minus DINOv2 = -(DINOv2 minus WideResNet)
    lines.append(f"- Step 2, balanced, WideResNet minus DINOv2: {-100 * r['diff']:+.1f} points [{100 * lo:+.1f}, "
                 f"{-100 * r.diff_lo:+.1f}] on {r.defects} defects; margin {100 * MARGIN:.0f} points")
    verdict = ("neither meets the bar: show the sorted type list, pre-select nothing" if not ok else
               NAMES[ok[0]] if len(ok) == 1 else NAMES[CHEAP] if lo > -MARGIN else NAMES[OTHER])
    lines.append(f"- Rule outcome: **{verdict}** (to be confirmed by me after reading the results)")
    return lines


def summarize(A, C, T, tiers, ctrl, path=HERE / "results.md"):
    """results.md and four CSVs (written next to it); ctrl from controls(). Returns the results.md path."""
    for name, df in (("defects", A), ("confusion", C), ("timing", T)):
        df.to_csv(path.parent / f"{name}.csv", index=False)
    S = curve(A, tiers)
    S.to_csv(path.parent / "scores.csv", index=False)
    pct = lambda r, c: "{:.0f}% [{:.0f}, {:.0f}]".format(*(100 * r[c + s] for s in ("", "_lo", "_hi")))
    pc = lambda v: f"{100 * v:.0f}%"
    W, D = (NAMES[f] for f in FEATURES)
    recs = lambda scopes: S[S.scope.isin(scopes)].to_dict("records")
    t1 = [[r["k"], r["outline"], r["types"], r["defects"], pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal"),
           pc(r["chance"]), pct(r, f"{CHEAP}_acc"), pct(r, f"{OTHER}_acc"), pc(r["commonest"])] for r in recs(["all"])]
    t2 = [[r["scope"], r["types"], r["defects"], pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal"),
           "{:+.0f} [{:+.0f}, {:+.0f}]".format(100 * r["diff"], 100 * r["diff_lo"], 100 * r["diff_hi"]),
           pc(r["chance"]), pc(r[f"{CHEAP}_acc"]), pc(r[f"{OTHER}_acc"]), pc(r["commonest"])]
          for r in recs(handover2.products())]
    t3 = [[r["scope"], r["types"], r["defects"], pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal")]
          for r in recs(["strong", "middle", "weak", "rare type"])]
    pt = wide(A).groupby(["product", "defect"]).agg(n=("photo", "size"), **{f: (f, "mean") for f in FEATURES})
    t4 = [[p, t, tiers.get((p, t), "rare type"), r["n"], pc(r[CHEAP]), pc(r[OTHER])]
          for (p, t), r in pt.to_dict("index").items()]
    t5 = [[NAMES[f], T[T.feature == f].defects.sum(), f"{T[T.feature == f].s_per_defect.mean():.2f}"] for f in FEATURES]
    t6 = [[name, pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal"), pc(r["chance"])] for name, r in ctrl.items()]
    sh = ctrl["types shuffled"]
    at_chance = all(sh[f"{f}_bal_lo"] <= sh["chance"] <= sh[f"{f}_bal_hi"] for f in FEATURES)
    lines = ["# Layer 3 feature choice: results", "",
             f"Generated by `choice3.summarize`. All 10 tuning products, the decision run. Each of 50 draws simulates a "
             f"person who saved k labelled defects of each type (from k different photos); every defect on the other "
             f"photos gets the type whose average of saved examples is closest (zoomed crop around the outline). Every "
             f"share is first averaged over the draws per defect (test defects = defects tested in at least one draw). "
             f"[ ] = 95% range resampling whole photos.", "",
             "## All 10 products: how it grows with saved labels", "",
             run.md_table(["Saved labels per type", "Outline", "Types", "Test defects", f"{W} per type",
                           f"{D} per type", "Chance per type", f"{W} right type", f"{D} right type",
                           "Always the most common type"], t1), "",
             "- **Per type (balanced):** the share suggested right within each type, averaged over all types of all "
             "products (each type counts once, so the common types can't hide the rare ones); chance = 1 / number "
             "of types of the product, averaged.",
             "- **Right type:** share of test defects whose first suggestion is their true type; compare with "
             "**always the most common type** (what a model that never looks would score).",
             f"- **Outline:** visa = VisA's outline; grown = grown by {GROW} px all round (mean IoU 0.61 with VisA's "
             "outline over all defects: a bit sloppier than layer 1's outlines after 5 clicks, plain mIoU@5 0.69).",
             f"- **Types:** a type needs more photos than saved labels (k to save, one to test): at k = 10 the "
             f"rarest types drop out, so that row covers fewer, commoner types.", "",
             f"## Per product (k = {K_RULE}, VisA outline)", "",
             run.md_table(["Product", "Types", "Test defects", f"{W} per type", f"{D} per type",
                           f"{D} minus {W} (points)", "Chance per type", f"{W} right type", f"{D} right type",
                           "Always the most common type"], t2), "",
             f"## By layer 1 tier (k = {K_RULE}, VisA outline)", "",
             "Tier of the defect's type in layer 1's coverage map (strong / middle / weak / rare type).", "",
             run.md_table(["Tier", "Types", "Test defects", f"{W} per type", f"{D} per type"], t3), "",
             f"## Every type (k = {K_RULE}, VisA outline)", "",
             run.md_table(["Product", "Type", "Layer 1 tier", "Test defects", W, D], t4), "",
             f"## Controls (k = {K_RULE}, VisA outline, right type per type)", "",
             run.md_table(["Control", W, D, "Chance per type"], t6), "",
             "- **Types shuffled:** the same pipeline with each product's types shuffled across its defects; it must "
             "land at chance, otherwise the suggestion sees something it shouldn't (a test defect among the saved "
             "ones). A photo on both sides is stopped by an assertion in every draw. Result: " + ("**at chance (chance inside both 95% ranges): no sign of "
                                                         "leakage**." if at_chance else "**NOT at chance: check for "
                                                         "leakage before trusting anything above.**"),
             "- **Size only, no image:** the type suggested from the outline's area alone (same number in both "
             "columns): how much of the score the defect's size explains; the features must clearly beat it.", "",
             "## Time (laptop CPU, one crop pass per defect, photo loading included)", "",
             run.md_table(["Features", "Defects", "s per defect"], t5), "",
             "## Decision rule (fixed before the results, README)", ""] + decide(S)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def selftest():
    m = np.zeros((20, 20), bool)
    m[10, 10] = True
    g = grow(m, 3)
    assert g[10, 10] and g[10, 13] and not g[10, 14] and g.sum() > 20  # 3 px all round
    # two products, a: types x (2 defects on 2 photos) and y (1), b: type z; photo names repeat across products
    w = pd.DataFrame(dict(product=list("aaab"), photo=["0", "1", "2", "0"], region=0, defect=list("xxyz"),
                          patchcore=[1.0, 0.0, 1.0, 1.0], dino=[1.0, 0.0, 1.0, 1.0]))
    b = boot_balanced(w, n=200)
    assert np.isclose(b[CHEAP][0], (0.5 + 1 + 1) / 3)  # per type: x 0.5, y 1, z 1
    assert np.allclose(b[CHEAP][1], b[OTHER][1])  # same resamples, so identical columns differ by exactly 0
    E = pd.DataFrame(dict(product="a", photo=["0", "0", "1"], region=0, defect="x", pred=["x", "y", "x"]))
    A = tally(E, CHEAP)
    assert A.tests.tolist() == [2, 1] and A.right.tolist() == [1, 1]
    A2 = pd.concat([tally(E, f) for f in FEATURES])
    assert wide(A2)[CHEAP].tolist() == [0.5, 1.0]
    S = pd.DataFrame([dict(scope="all", k=K_RULE, outline="visa", defects=10, diff=0.0, diff_lo=-0.02, diff_hi=0.02,
                           patchcore_bal=0.8, dino_bal=0.8)])
    assert "**WideResNet**" in decide(S)[-1]  # tie inside the margin: the cheaper one
    S.loc[0, ["diff", "diff_lo", "diff_hi", "dino_bal"]] = 0.10, 0.07, 0.13, 0.9
    assert "**DINOv2**" in decide(S)[-1]  # clearly better: DINOv2
    S.loc[0, ["patchcore_bal", "dino_bal"]] = 0.5, 0.6
    assert "neither" in decide(S)[-1]
    print("selftest ok")


if __name__ == "__main__":
    selftest()
