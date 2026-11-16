"""Layer 3 feature choice: WideResNet (layer 2 already loads it) vs DINOv2 for suggesting a defect's type from its outline,
all 10 tuning products (README.md next to this file).

Decision setting: the person's work queue replayed (test-then-train, Gama et al. 2013): each product's defect photos
in a random order, defect by defect; each defect gets the type whose average over everything saved so far is closest,
then its true type is saved. Side result: the look's "k labelled defects of every type saved" (k = 1, 3, 5, 10).
Features: zoomed crop around the outline, averaged inside it (../layer3-look/look3.py); crop only (the look: the whole
photo is clearly worse). Two outlines: VisA's own, and grown by 2 px all round (layer 1's outlines aren't exact).
Results keyed by (product, photo, region) plus the setting.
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
FEATURES = CHEAP, OTHER = "patchcore", "dino"  # WideResNet (layer 2 already loads it), DINOv2
NAMES = look3.NAMES
OUTLINES, KS, MEASURES = ["visa", "grown"], [1, 3, 5, 10], ["shown", "first on photo"]
ORDERS, WINDOW = 50, 10  # queue orders per product; photos per step of the queue curve (sliding window, Gama 2013)
BAR, MARGIN = 0.70, 0.05  # decision rule (README)
GROW = 2  # px: mean IoU 0.61 with VisA's outline over all 2,623 defects, a bit sloppier than layer 1 (mIoU@5 0.69)
SEEN_BINS = [(1, 1, "1"), (2, 3, "2-3"), (4, 9, "4-9"), (10, 10**9, "10+")]
TIERS = ("strong", "middle", "weak", "rare type")
COLORS = {"patchcore": "#1f77b4", "dino": "#e6550d"}
KEY = ["product", "photo", "region"]
MAIN = dict(outline="visa", measure="shown")  # the decision setting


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


def queue(D, X, orders=ORDERS, seed=run.SEED):
    """The person's work queue replayed, test-then-train: the product's defect photos in a random order, each photo's
    defects in a random order; each defect gets the type whose average over everything saved so far is closest
    (earlier defects on the same photo included, as in the app), then its true type is saved. A type nobody has saved
    yet can't be suggested (pred ""). The orders depend on D only, so every feature source gets the same ones.
    One row per (order, defect): photo position in the queue (pos), saved examples of its type before it (seen),
    first defect on its photo (first), number of types the app could suggest (cands), the most-saved type so far
    (major: the non-looking baseline)."""
    rng = np.random.default_rng(seed)
    types = sorted(D.defect.unique())
    y = D.defect.map({t: i for i, t in enumerate(types)}).to_numpy()
    on = {p: np.asarray(ix) for p, ix in D.groupby("photo").groups.items()}
    x = X.double().numpy()
    rows = []
    for order in range(orders):
        sums, counts = np.zeros((len(types), x.shape[1])), np.zeros(len(types), int)
        for pos, p in enumerate(rng.permutation(sorted(on))):
            for j, i in enumerate(rng.permutation(on[p])):
                assert counts.sum() == len(rows) - order * len(D)  # only labels saved before this defect
                seen = np.flatnonzero(counts)
                pred = ""
                if len(seen):
                    protos = sums[seen] / np.linalg.norm(sums[seen], axis=1, keepdims=True)
                    pred = types[seen[np.argmax(protos @ x[i])]]
                rows.append((order, i, pos, counts[y[i]], j == 0, len(seen), types[counts.argmax()] if len(seen) else "",
                             pred))
                sums[y[i]] += x[i]
                counts[y[i]] += 1
    order, i, pos, seen, first, cands, major, pred = map(list, zip(*rows))
    return D.loc[i, KEY + ["defect"]].reset_index(drop=True).assign(order=order, pos=pos, seen=seen, first=first,
                                                                   cands=cands, major=major, pred=pred)


def tally(E, **tags):
    """Per test defect: times tested, times suggested right; for the queue also the summed chance among the types
    the app could suggest (1 / cands) and times the most-saved type was right."""
    E = E.assign(right=E.defect == E.pred)
    agg = dict(tests=("right", "size"), right=("right", "sum"))
    if "cands" in E:
        E = E.assign(chance=1 / E.cands, major=E.major == E.defect)
        agg.update(chance=("chance", "sum"), major=("major", "sum"))
    return E.groupby(KEY + ["defect"]).agg(**agg).reset_index().assign(**tags)


def simulate(frames, X):
    """Every product, feature source and outline: the queue (Q: per defect, suggestions shown = its type had a saved
    example; and only the first defect on each photo), the queue curve cells (G), the queue's confusion counts with
    VisA's outline (C), and the side result, k labelled defects of every type (A, the look's 50 draws)."""
    A, Q, G, C = [], [], [], []
    for p, D in frames.items():
        for f in FEATURES:
            for o in OUTLINES:
                E = queue(D, X[(p, f, o)])
                shown = E[E.seen > 0]
                Q += [tally(shown, feature=f, outline=o, measure="shown"),
                      tally(shown[shown["first"]], feature=f, outline=o, measure="first on photo")]
                sbin = np.select([E.seen.between(lo, hi) for lo, hi, _ in SEEN_BINS], [b for *_, b in SEEN_BINS], "0")
                G.append(E.assign(window=E.pos // WINDOW, sbin=sbin, shown=E.seen > 0, right=E.defect == E.pred,
                                  major=E.major == E.defect)
                         .groupby(["product", "defect", "window", "sbin"])
                         .agg(n=("shown", "size"), shown=("shown", "sum"), right=("right", "sum"), major=("major", "sum"))
                         .reset_index().assign(feature=f, outline=o))
                if o == "visa":
                    C.append(shown.groupby(["product", "defect", "pred"]).size().rename("count").reset_index()
                             .assign(feature=f))
                A += [tally(look3.episodes(D, X[(p, f, o)], k=k), feature=f, outline=o, k=k) for k in KS]
    A, Q, G, C = (pd.concat(v, ignore_index=True) for v in (A, Q, G, C))
    assert not A.duplicated(KEY + ["feature", "outline", "k"]).any(), "duplicate keys"
    assert not Q.duplicated(KEY + ["feature", "outline", "measure"]).any(), "duplicate keys"
    return A, Q, G, C


def controls(frames, X, seed=1):
    """Two checks in the decision setting (the queue, VisA outline, suggestions shown), through the same queue and
    scoring. Types shuffled within each product: must land at chance (among the types the app could suggest); clearly
    above would mean the suggestion sees its own label. Size only (the outline's area, no image): how much of the
    score the defect's size alone explains."""
    rng, shuffled, size = np.random.default_rng(seed), [], []
    for p, D in frames.items():
        Ds = D.assign(defect=rng.permutation(D.defect.to_numpy()))
        for f in FEATURES:
            E = queue(Ds, X[(p, f, "visa")])
            shuffled.append(tally(E[E.seen > 0], feature=f, **MAIN))
        a = np.log(D.area.to_numpy())
        t = torch.tensor((a - a.min()) / (a.max() - a.min()) * np.pi / 2)
        E = queue(D, torch.stack([t.cos(), t.sin()], 1))  # an angle: cosine closeness = closeness in log area
        size += [tally(E[E.seen > 0], feature=f, **MAIN) for f in FEATURES]  # the same numbers in both columns
    return {"types shuffled": score(wide(pd.concat(shuffled), **MAIN)),
            "size only, no image": score(wide(pd.concat(size), **MAIN))}


def wide(A, **sel):
    """One row per test defect of one setting (sel, e.g. outline="visa", measure="shown"): each feature's share of
    tests suggested right, plus the per-defect baselines when present. Both features must have seen the same tests
    (a level comparison)."""
    a = A[np.logical_and.reduce([A[c] == v for c, v in sel.items()])]
    extra = [c for c in ("chance", "major") if c in a]
    w = a.pivot_table(index=KEY + ["defect"], columns="feature", values=["tests", "right"] + extra)
    for c in ["tests"] + extra:
        assert (w[c][CHEAP] == w[c][OTHER]).all(), "features must see the same tests"
    out = {f: w["right"][f] / w["tests"][f] for f in FEATURES}
    out.update({c: w[c][CHEAP] / w["tests"][CHEAP] for c in extra})
    return pd.DataFrame(out).reset_index()


def boot_balanced(w, cols=FEATURES, n=2000, seed=run.SEED):
    """Per type (balanced): each defect's share averaged within its type, then over types (every type of every
    product counts once). For each column: (value, n values on resamples of whole photos); the same resamples for
    every column, so differences are paired."""
    photo, typ = (pd.factorize(w["product"] + "/" + w[c])[0] for c in ("photo", "defect"))
    T = np.eye(typ.max() + 1)[typ]  # defect x type, one-hot
    idx = np.random.default_rng(seed).integers(0, photo.max() + 1, (n, photo.max() + 1))
    W = np.zeros((n, photo.max() + 1))
    np.add.at(W, (np.arange(n)[:, None], idx), 1)
    W = W[:, photo]
    out = {}
    for c in cols:
        v = w[c].to_numpy()
        with np.errstate(invalid="ignore"):
            out[c] = ((v @ T) / T.sum(0)).mean(), np.nanmean(((W * v) @ T) / (W @ T), axis=1)
    return out


def score(w):
    """For the defects in w: per type (balanced) and plain right-type shares per feature with 95% ranges (whole
    photos resampled), DINOv2 minus WideResNet (balanced, paired), the non-looking baseline (plain) and chance (per
    type). Queue: baseline = the most-saved type so far, chance = 1 / types the app could suggest at that moment;
    k labels: baseline = always the most common type, chance = 1 / types."""
    b, photos = boot_balanced(w), (w["product"] + "/" + w.photo).to_numpy()
    g = w.groupby(["product", "defect"]).size()
    d = b[OTHER][1] - b[CHEAP][1]
    queue_ = "chance" in w
    row = dict(types=len(g), defects=len(w),
               baseline=w.major.mean() if queue_ else g.groupby(level=0).max().sum() / g.sum(),
               chance=boot_balanced(w, ["chance"], n=1)["chance"][0] if queue_ else
               (1 / g.groupby(level=0).transform("size")).mean(),
               diff=b[OTHER][0] - b[CHEAP][0], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5))
    for f in FEATURES:
        row.update({f"{f}_bal": b[f][0], f"{f}_bal_lo": np.percentile(b[f][1], 2.5),
                    f"{f}_bal_hi": np.percentile(b[f][1], 97.5), f"{f}_acc": w[f].mean()})
        row[f"{f}_acc_lo"], row[f"{f}_acc_hi"] = run.boot_ci(w[f].to_numpy(), photos)
    return row


def table(A, tiers, settings, main):
    """One row per scope: all products for each setting; each product and each layer 1 tier for the main setting."""
    rows = [dict(scope="all", **s, **score(wide(A, **s))) for s in settings]
    w = wide(A, **main)
    w["tier"] = [tiers.get(t, "rare type") for t in zip(w["product"], w.defect)]
    rows += [dict(scope=p, **main, **score(g)) for p, g in w.groupby("product")]
    rows += [dict(scope=t, **main, **score(w[w.tier == t])) for t in TIERS if (w.tier == t).any()]
    return pd.DataFrame(rows)


def until70(G):
    """Per product and feature (VisA outline): share of suggestions shown that are right in each window of WINDOW
    photos (all orders pooled); from which window on every later window stays at the bar (sustained: early in the
    queue few types are saved, so a lucky early window doesn't count); share of defects with no suggestion possible
    (first of their type)."""
    g = G[G.outline == "visa"].groupby(["product", "feature", "window"])[["n", "shown", "right"]].sum().reset_index()
    g["share"] = g.right / g.shown
    rows = []
    for (p, f), s in g.groupby(["product", "feature"]):
        below = s[~(s.share >= BAR)].window  # a window with nothing shown counts as below
        start = below.max() + 1 if len(below) else s.window.min()
        rows.append(dict(product=p, feature=f, none=1 - s.shown.sum() / s.n.sum(),
                         reached=f"from photo {start * WINDOW + 1}" if start <= s.window.max() else "not sustained"))
    return pd.DataFrame(rows)


def decide(SQ):
    """Step 1: a feature source qualifies if its share of shown suggestions that are right, per type (balanced), over
    the whole queue, VisA outlines, all 10 products, is at least 70%. Step 2 (non-inferiority): WideResNet wins if it
    is at most 5 points below DINOv2 (lower end of the 95% range of WideResNet minus DINOv2 above -5); otherwise
    DINOv2."""
    r = SQ[(SQ.scope == "all") & (SQ.outline == MAIN["outline"]) & (SQ.measure == MAIN["measure"])].iloc[0]
    ok = [f for f in FEATURES if r[f"{f}_bal"] >= BAR]
    lines = [f"- Step 1, {NAMES[f]}: shown suggestions right, per type (balanced) {100 * r[f'{f}_bal']:.0f}% -> "
             f"{'meets' if f in ok else 'misses'} the {100 * BAR:.0f}% bar" for f in FEATURES]
    lo = -r.diff_hi  # WideResNet minus DINOv2 = -(DINOv2 minus WideResNet)
    lines.append(f"- Step 2, balanced, WideResNet minus DINOv2: {-100 * r['diff']:+.1f} points [{100 * lo:+.1f}, "
                 f"{-100 * r.diff_lo:+.1f}] on {r.defects} defects; margin {100 * MARGIN:.0f} points")
    verdict = ("neither meets the bar: show the sorted type list, pre-select nothing" if not ok else
               NAMES[ok[0]] if len(ok) == 1 else NAMES[CHEAP] if lo > -MARGIN else NAMES[OTHER])
    lines.append(f"- Rule outcome: **{verdict}** (to be confirmed by me after reading the results)")
    return lines


def summarize(A, Q, G, C, T, tiers, ctrl, path=HERE / "results.md"):
    """results.md and the CSVs (written next to it); ctrl from controls(). Returns the results.md path."""
    SQ = table(Q, tiers, [dict(outline=o, measure=m) for o in OUTLINES for m in MEASURES], MAIN)
    SK = table(A, tiers, [dict(outline=o, k=k) for o in OUTLINES for k in KS], dict(outline="visa", k=5))
    U = until70(G)
    for name, df in (("queue_defects", Q), ("queue_curve", G), ("queue_scores", SQ), ("queue_confusion", C),
                     ("klabels_defects", A), ("klabels_scores", SK), ("timing", T)):
        df.to_csv(path.parent / f"{name}.csv", index=False)
    pct = lambda r, c: "{:.0f}% [{:.0f}, {:.0f}]".format(*(100 * r[c + s] for s in ("", "_lo", "_hi")))
    pc = lambda v: f"{100 * v:.0f}%"
    W, D = (NAMES[f] for f in FEATURES)
    recs = lambda S, scopes: S[S.scope.isin(scopes)].to_dict("records")
    both = lambda r: [pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal"), pc(r["chance"]), pct(r, f"{CHEAP}_acc"),
                      pct(r, f"{OTHER}_acc"), pc(r["baseline"])]
    t1 = [[r["outline"], r["measure"], r["types"], r["defects"]] + both(r) for r in recs(SQ, ["all"])]
    u = U.set_index(["product", "feature"])
    t2 = [[r["scope"], r["types"], r["defects"], pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal"),
           "{:+.0f} [{:+.0f}, {:+.0f}]".format(100 * r["diff"], 100 * r["diff_lo"], 100 * r["diff_hi"]),
           pc(r["chance"]), pc(r[f"{CHEAP}_acc"]), pc(r[f"{OTHER}_acc"]), pc(r["baseline"]),
           pc(u.loc[(r["scope"], CHEAP), "none"]), u.loc[(r["scope"], CHEAP), "reached"],
           u.loc[(r["scope"], OTHER), "reached"]] for r in recs(SQ, handover2.products())]
    gv = G[G.outline == "visa"]
    win = gv.groupby(["window", "feature"])[["n", "shown", "right", "major"]].sum().reset_index()
    t3 = [[f"{w * WINDOW + 1}-{(w + 1) * WINDOW}"] + [pc(s.right.sum() / s.shown.sum()) for f in FEATURES
                                                     for s in [g[g.feature == f]]]
          + [pc(g.major.sum() / g.shown.sum()), pc(1 - g.shown.sum() / g.n.sum())] for w, g in win.groupby("window")]
    sb = gv[gv.sbin != "0"].groupby(["sbin", "feature"])[["shown", "right", "major"]].sum().reset_index()
    t4 = [[b, int(sb[(sb.sbin == b) & (sb.feature == CHEAP)].shown.sum() / ORDERS)]
          + [pc(s.right.sum() / s.shown.sum()) for f in FEATURES for s in [sb[(sb.sbin == b) & (sb.feature == f)]]]
          + [pc(s.major.sum() / s.shown.sum()) for s in [sb[sb.sbin == b]]] for *_, b in SEEN_BINS]
    t5 = [[r["scope"], r["types"], r["defects"], pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal"), pc(r["chance"])]
          for r in recs(SQ, TIERS)]
    pt = wide(Q, **MAIN).groupby(["product", "defect"]).agg(n=("photo", "size"), **{f: (f, "mean") for f in FEATURES})
    t6 = [[p, t, tiers.get((p, t), "rare type"), r["n"], pc(r[CHEAP]), pc(r[OTHER])]
          for (p, t), r in pt.to_dict("index").items()]
    t7 = [[name, pct(r, f"{CHEAP}_bal"), pct(r, f"{OTHER}_bal"), pc(r["chance"])] for name, r in ctrl.items()]
    sh = ctrl["types shuffled"]
    near = all(abs(sh[f"{f}_bal"] - sh["chance"]) <= 0.05 for f in FEATURES)
    t8 = [[r["k"], r["outline"], r["types"], r["defects"]] + both(r) for r in recs(SK, ["all"])]
    t9 = [[NAMES[f], T[T.feature == f].defects.sum(), f"{T[T.feature == f].s_per_defect.mean():.2f}"] for f in FEATURES]
    head = [f"{W} per type", f"{D} per type", "Chance per type", f"{W} right", f"{D} right"]
    lines = ["# Layer 3 feature choice: results", "",
             f"Generated by `choice3.summarize`. All 10 tuning products, the decision run. **The queue** (the decision "
             f"setting): each product's defect photos in {ORDERS} random orders, defect by defect; each defect gets the "
             f"type whose average over everything saved so far is closest (zoomed crop around the outline), then its "
             f"true type is saved. Every share is first averaged over the orders per defect. [ ] = 95% range "
             f"resampling whole photos.", "",
             "## The queue: all 10 products", "",
             run.md_table(["Outline", "Suggestions", "Types", "Defects"] + head + ["Always the most-saved type"], t1), "",
             "- **Suggestions:** shown = every suggestion the person sees (the defect's type had at least one saved "
             "example; a type nobody has saved yet can't be suggested); first on photo = only the first defect the "
             "person outlines on each photo (no help from an earlier label on the same photo).",
             "- **Per type (balanced):** share right within each type, averaged over all types of all products (each "
             "type counts once). **Chance per type:** 1 / the number of types the app could suggest at that moment "
             "(early in the queue few types are saved, so guessing is easier than 1 / all types), averaged the same way.",
             "- **Right:** share of shown suggestions that are right; compare with **always the most-saved type** "
             "(the type saved most often so far: what a model that never looks would suggest).",
             f"- **Outline:** visa = VisA's outline; grown = grown by {GROW} px all round (mean IoU 0.61 with VisA's "
             "outline over all defects: a bit sloppier than layer 1's outlines after 5 clicks, plain mIoU@5 0.69).", "",
             "## Per product (the queue, VisA outline, suggestions shown)", "",
             run.md_table(["Product", "Types", "Defects", f"{W} per type", f"{D} per type", f"{D} minus {W} (points)",
                           "Chance per type", f"{W} right", f"{D} right", "Always the most-saved type",
                           "No suggestion possible", f"{W} reaches 70%", f"{D} reaches 70%"], t2), "",
             f"- **No suggestion possible:** share of the product's defects that were the first of their type in the "
             f"queue. **Reaches 70%:** from which photo on every later window of {WINDOW} photos has at least 70% of "
             f"its shown suggestions right (all orders pooled; sustained, because early in the queue few types are "
             f"saved and a lucky early window would mislead): when the app could start pre-selecting a type.", "",
             f"## As the queue goes on (VisA outline, all products pooled)", "",
             run.md_table(["Photos into the queue", f"{W} right", f"{D} right", "Always the most-saved type",
                           "No suggestion possible"], t3), "",
             "- Early windows look easy because few types are saved yet: read each share against the most-saved "
             "type in the same window.", "",
             "## By saved examples of its type at that moment (VisA outline, all products pooled)", "",
             run.md_table(["Saved examples of its type", "Suggestions per order", f"{W} right", f"{D} right",
                           "Always the most-saved type"], t4), "",
             "- Few saved examples mostly happen early in the queue, when few types compete: read against the "
             "most-saved type in the same row.", "",
             "## By layer 1 tier (the queue, VisA outline, suggestions shown)", "",
             run.md_table(["Tier", "Types", "Defects", f"{W} per type", f"{D} per type", "Chance per type"], t5), "",
             "## Every type (the queue, VisA outline, suggestions shown)", "",
             run.md_table(["Product", "Type", "Layer 1 tier", "Defects", W, D], t6), "",
             "## Controls (the queue, VisA outline, suggestions shown, per type)", "",
             run.md_table(["Control", W, D, "Chance per type"], t7), "",
             "- **Types shuffled:** the same queue with each product's types shuffled across its defects; it must land "
             "at chance, otherwise a suggestion sees its own label. Result: " +
             ("**within 5 points of chance: no sign of leakage**." if near else
              "**NOT near chance: check for leakage before trusting anything above.**"),
             "- **Size only, no image:** the type suggested from the outline's area alone (the same number in both "
             "columns): how much of the score the defect's size explains; the features must clearly beat it.", "",
             "## Side result: k labelled defects of every type saved (the look's setting)", "",
             "Kinder than real use (every type already has k examples); kept to compare with the look.", "",
             run.md_table(["Saved labels per type", "Outline", "Types", "Defects"] + head
                          + ["Always the most common type"], t8), "",
             "## Time (laptop CPU, one crop pass per defect, photo loading included)", "",
             run.md_table(["Features", "Defects", "s per defect"], t9), "",
             "## Decision rule (fixed before the results, README)", ""] + decide(SQ)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def selftest():
    m = np.zeros((20, 20), bool)
    m[10, 10] = True
    g = grow(m, 3)
    assert g[10, 10] and g[10, 13] and not g[10, 14] and g.sum() > 20  # 3 px all round
    # queue on two well-separated types, 3 photos x 2 defects; photo names as in VisA
    D = pd.DataFrame(dict(product="p", photo=["000", "000", "001", "001", "002", "002"], region=[0, 1] * 3,
                          defect=list("aabbab")))
    X = torch.tensor([[1, 0], [1, 0.1], [0, 1], [0.1, 1], [1, 0.05], [0.05, 1]]).float()
    E = queue(D, X, orders=4)
    assert len(E) == 24 and (E.groupby("order").seen.min() == 0).all()  # the very first defect never has a saved type
    assert (E[E.cands == 0].pred == "").all() and (E[E.cands == 0].seen == 0).all()
    s = E[E.seen > 0]
    assert ((s.pred == s.defect) | (s.cands == 1)).all()  # with both types saved, separable features are always right
    E2 = queue(D, -X, orders=4)
    assert E2[["order", "photo", "region", "pos", "seen"]].equals(E[["order", "photo", "region", "pos", "seen"]])
    t = tally(s, feature=CHEAP, outline="visa", measure="shown")
    assert {"chance", "major"} <= set(t) and (t.chance <= t.tests).all()
    # balanced over types, paired resamples; photo names repeat across products
    w = pd.DataFrame(dict(product=list("aaab"), photo=["0", "1", "2", "0"], region=0, defect=list("xxyz"),
                          patchcore=[1.0, 0.0, 1.0, 1.0], dino=[1.0, 0.0, 1.0, 1.0]))
    b = boot_balanced(w, n=200)
    assert np.isclose(b[CHEAP][0], (0.5 + 1 + 1) / 3)  # per type: x 0.5, y 1, z 1
    assert np.allclose(b[CHEAP][1], b[OTHER][1])  # same resamples, so identical columns differ by exactly 0
    Q = pd.concat([tally(s, feature=f, outline="visa", measure="shown") for f in FEATURES])
    wq = wide(Q, **MAIN)
    assert {"chance", "major"} <= set(wq) and score(wq)["chance"] <= 1
    Gt = pd.DataFrame(dict(product="p", defect="a", sbin="1", outline="visa", feature=CHEAP, window=[0, 1, 2, 3],
                           n=10, shown=10, right=[8, 5, 8, 9], major=0))
    assert until70(Gt).reached[0] == "from photo 21"  # the lucky first window doesn't count, only a sustained run
    assert until70(Gt.assign(right=[8, 8, 8, 5])).reached[0] == "not sustained"
    SQ = pd.DataFrame([dict(scope="all", outline="visa", measure="shown", defects=10, diff=0.0, diff_lo=-0.02,
                            diff_hi=0.02, patchcore_bal=0.8, dino_bal=0.8)])
    assert "**WideResNet**" in decide(SQ)[-1]  # tie inside the margin: the cheaper one
    SQ.loc[0, ["diff", "diff_lo", "diff_hi", "dino_bal"]] = 0.10, 0.07, 0.13, 0.9
    assert "**DINOv2**" in decide(SQ)[-1]  # clearly better: DINOv2
    SQ.loc[0, ["patchcore_bal", "dino_bal"]] = 0.5, 0.6
    assert "neither" in decide(SQ)[-1]
    print("selftest ok")


if __name__ == "__main__":
    selftest()
