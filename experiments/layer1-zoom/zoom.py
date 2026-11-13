"""Layer 1 follow-up: zoom. SAM 2.1 tiny looks at a window around the click instead of the whole photo.

What is measured and why: README.md next to this file. Normally driven by layer1_zoom.ipynb; the same
steps work from a terminal:
  python zoom.py selftest                 # window logic on made-up masks, no model needed
  python zoom.py quality --device cuda    # data lab: every defect, 2 window rules x 2 mask choices
  python zoom.py quality --arms grow_smallest_v2 box_smallest_v2   # v2: one mask when a new window is cut
  python zoom.py summarize                # results.md from the CSVs
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer1-head-to-head"))
import run  # noqa: E402  model loading, click simulation, data and drawing from the head-to-head

MODEL, SIDE_MIN, RATIO = "sam2.1-tiny", 256, 1.4
ARMS = [f"{w}_{m}" for w in ("grow", "box") for m in ("smallest", "score")]
V2 = ["grow_smallest_v2", "box_smallest_v2"]  # v2 (README): a new window after several clicks gets SAM's single mask
BASELINE = "none_smallest"  # no zoom, smallest first mask: the best setting from the head-to-head
GAIN_MIN, WAIT_MAX = 0.03, 1  # decision rule (README): mIoU@5 gain needed, median model passes after the first click


def square(cx, cy, side, W, H):
    """Window of `side` px centred on (cx, cy), shifted to stay inside the photo (cut to the photo if bigger)."""
    x0 = int(np.clip(cx - side // 2, 0, max(W - side, 0)))
    y0 = int(np.clip(cy - side // 2, 0, max(H - side, 0)))
    return x0, y0, min(x0 + side, W), min(y0 + side, H)


def box_window(mask, pts, W, H):
    """Box rule: RATIO x the box around the mask and the positive clicks, at least SIDE_MIN."""
    ys, xs = np.nonzero(mask)
    xs, ys = np.append(xs, [p[0] for p in pts]), np.append(ys, [p[1] for p in pts])
    side = max(int(RATIO * max(np.ptp(xs), np.ptp(ys))), SIDE_MIN)
    return square((xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2, side, W, H)


def has_margin(mask, win, W, H):
    """Grow rule's stop test: the mask stays (1 - 1/RATIO) / 2 of the window (~14%) away from every window edge
    that isn't also a photo edge, so it leaves the same room around the defect as the box rule."""
    x0, y0, x1, y1 = win
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if not len(xs):
        return True
    mx, my = (x1 - x0) * (1 - 1 / RATIO) / 2, (y1 - y0) * (1 - 1 / RATIO) / 2
    return ((x0 == 0 or xs.min() >= mx) and (y0 == 0 or ys.min() >= my)
            and (x1 == W or xs.max() < x1 - x0 - mx) and (y1 == H or ys.max() < y1 - y0 - my))


class View:
    """The model looking at one window of the photo. Each new window costs one model pass (the image encoder)."""

    def __init__(self, pred, rgb):
        self.pred, self.rgb, self.win, self.passes = pred, rgb, None, 0
        self.H, self.W = rgb.shape[:2]

    def look(self, win):
        if win != self.win:
            x0, y0, x1, y1 = self.win = win
            self.pred.set_image(self.rgb[y0:y1, x0:x1])
            self.passes += 1

    def inside(self, xy):
        x0, y0, x1, y1 = self.win
        return x0 <= xy[0] < x1 and y0 <= xy[1] < y1

    def predict(self, pts, lbl, prev=None, multi=None, box=None):
        """run.predict on the current window (clicks outside it are left out, a box is cut to it); masks come back on
        the whole photo."""
        x0, y0, x1, y1 = self.win
        keep = [i for i, p in enumerate(pts) if self.inside(p)]
        if box is not None:
            box = (max(box[0], x0) - x0, max(box[1], y0) - y0, min(box[2], x1) - x0, min(box[3], y1) - y0)
        m, s, lo = run.predict(self.pred, [(pts[i][0] - x0, pts[i][1] - y0) for i in keep], [lbl[i] for i in keep],
                               prev, multi, box)
        full = np.zeros((len(m), self.H, self.W), bool)
        full[:, y0:y1, x0:x1] = m
        return full, s, lo


def first_click(view, click, wrule, mrule):
    """Choose the first window by the window rule; return the first-click masks (3 candidates) in it."""
    W, H = view.W, view.H
    if wrule == "none":  # no zoom: the whole photo, exactly as the head-to-head (used by the check)
        view.look((0, 0, W, H))
        return view.predict([click], [1])
    if wrule == "box":
        view.look((0, 0, W, H))  # whole photo, as the app does when the photo opens
        masks, scores, _ = view.predict([click], [1])
        view.look(box_window(masks[run.pick(masks, scores, mrule)], [click], W, H))  # same window = no extra pass
        return view.predict([click], [1])
    side = SIDE_MIN
    while True:
        view.look(square(click[0], click[1], side, W, H))
        masks, scores, lo = view.predict([click], [1])
        if view.win == (0, 0, W, H) or has_margin(masks[run.pick(masks, scores, mrule)], view.win, W, H):
            return masks, scores, lo
        side *= 2


def run_arm(pred, rgb, gt, arm, view_cls=View, box=None, post=None):
    """Same click simulation as the head-to-head, inside the window. Returns the IoU after each click, the model
    passes the person waits for after each click (a whole-photo pass at photo open isn't counted), and the mask
    after 5 clicks (or the last one, if the sequence stopped earlier) for pictures.
    layer1-extras hooks: `view_cls` changes what the model sees; `box` = a box drag instead of the first click (it
    sets the window: 1.4 x its longer side, at least 256 px, the whole photo above 512 px, as the growth cap);
    `post(mask, pts, lbl, box)` cleans the mask the person sees (IoU and the next simulated click use it, the model's
    own feedback doesn't)."""
    wrule, mrule, *v2 = arm.split("_")
    view = view_cls(pred, rgb)
    show = post or (lambda m, *_: m)
    if box is None:
        pts, lbl = [run.deepest(gt)[0]], [1]
        masks, scores, lo = first_click(view, pts[0], wrule, mrule)
        k = run.pick(masks, scores, mrule)
    else:
        pts, lbl = [], []
        side = max(int(RATIO * max(box[2] - box[0], box[3] - box[1])), SIDE_MIN)
        view.look(square(int(box[0] + box[2]) // 2, int(box[1] + box[3]) // 2, side, view.W, view.H)
                  if side <= 2 * SIDE_MIN else (0, 0, view.W, view.H))
        masks, scores, lo = view.predict(pts, lbl, multi=False, box=box)  # a box isn't ambiguous: 1 mask
        k = 0
    mask, prev = show(masks[k], pts, lbl, box), lo[k:k + 1]
    ious = [run.iou(mask, gt)]
    opened = int(wrule in ("box", "none")) if box is None else int(view.win == (0, 0, view.W, view.H))
    waits, shown = [view.passes - opened], mask
    while len(ious) < run.MAX_CLICKS and not (ious[-1] >= 0.90 and len(ious) >= 5) and (mask ^ gt).any():
        xy, positive = run.next_click(mask, gt)
        pts.append(xy)
        lbl.append(positive)
        if view.inside(xy):
            masks, _, lo = view.predict(pts, lbl, prev, box=box)
            k = 0
        else:  # part of the defect lies outside the window: new window around mask + positive clicks (as RITM)
            view.look(box_window(mask, [p for p, ok in zip(pts, lbl) if ok], view.W, view.H))
            # v1: 3 masks and the first-click choice again; v2: SAM's single mask from all clicks (k = 0)
            masks, scores, lo = view.predict(pts, lbl, multi=False if v2 else None, box=box)
            k = run.pick(masks, scores, mrule)
        mask, prev = show(masks[k], pts, lbl, box), lo[k:k + 1]
        ious.append(run.iou(mask, gt))
        waits.append(view.passes - opened)
        if len(ious) <= 5:
            shown = mask
    return ious, waits, shown


# ---------- commands ----------

def quality(args):
    import torch
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # plain float32, like the CPU
    pred = run.load_model(MODEL, args.device)
    for arm in args.arms:
        out = HERE / f"quality_{arm}.csv"
        if out.exists():  # resume: finished arms are skipped
            print(f"skip {arm}: {out.name} exists")
            continue
        rows, t0 = [], time.perf_counter()
        with torch.inference_mode():
            for i, (prod, img_path, regions) in enumerate(run.cases(args.visa, {"skipped": 0})):
                if i % 100 == 0:
                    print(f"{arm}: photo {i}, {time.perf_counter() - t0:.0f} s", flush=True)
                rgb = run.rgb_of(img_path)
                for r, (defect, gt) in enumerate(regions):
                    ious, waits, _ = run_arm(pred, rgb, gt, arm)
                    rows.append(dict(arm=arm, product=prod, image=img_path.stem, region=r, defect=defect,
                                     area_frac=float(gt.mean()), ious=" ".join(f"{v:.4f}" for v in ious),
                                     waits=" ".join(map(str, waits))))
        run.write_csv(out, rows)


def load():
    """One row per arm x defect (the no-zoom rows come from the head-to-head), with derived columns."""
    import pandas as pd
    base = pd.read_csv(run.HERE / "quality_sam2.1-tiny.csv")
    parts = [base.assign(arm=f"none_{rule}", ious=base[f"ious_{rule}"], waits="0") for rule in ("score", "smallest")]
    parts += [pd.read_csv(p) for p in sorted(HERE.glob("quality_*.csv"))]
    cols = ["arm", "product", "image", "region", "defect", "area_frac", "ious", "waits"]
    q = pd.concat([p[cols] for p in parts], ignore_index=True)
    q["img"] = q["product"] + "/" + q["image"].astype(str).str.zfill(3)
    curves = q.ious.astype(str).str.split().map(lambda v: [float(x) for x in v])
    q["curve"] = curves.map(lambda v: v + [v[-1]] * (run.MAX_CLICKS - len(v)))
    for k in (1, 3, 5):
        q[f"miou{k}"] = q.curve.map(lambda v, k=k: v[k - 1])
    q["noc90"] = curves.map(lambda v: run.noc(v, 0.90))
    q["nof90"] = curves.map(lambda v: float(max(v) < 0.90))
    waits = q.waits.astype(str).str.split().map(lambda v: [int(x) for x in v])
    q["wait1"], q["wait5"] = waits.map(lambda v: v[0]), waits.map(lambda v: v[min(4, len(v) - 1)])
    q["size"] = pd.cut(q.area_frac, [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1],
                       labels=["< 0.01%", "0.01-0.03%", "0.03-0.1%", "0.1-0.3%", "0.3-1%", "> 1%"])
    return q


def collapses(d):
    """(new windows cut after the first click, how many dropped the IoU by more than 0.3, how many of those within
    the first 5 clicks), one zoom arm's rows."""
    n = falls = early = 0
    for ious, waits in zip(d.ious.astype(str), d.waits.astype(str)):
        v, w = [float(x) for x in ious.split()], [int(x) for x in waits.split()]
        new = [k for k in range(1, len(v)) if w[k] > w[k - 1]]
        bad = [k for k in new if v[k] < v[k - 1] - 0.3]
        n, falls, early = n + len(new), falls + len(bad), early + sum(k < 5 for k in bad)
    return n, falls, early


def same_before(old, new):
    """Largest IoU difference before v1's first new window: v2 changes nothing before it, so this should be ~0."""
    b, worst = new.set_index(["img", "region"]).ious.astype(str), 0.0
    for key, i1, w1 in zip(zip(old.img, old.region), old.ious.astype(str), old.waits.astype(str)):
        v1, v2, w = [float(x) for x in i1.split()], [float(x) for x in b[key].split()], [int(x) for x in w1.split()]
        k = next((j for j in range(1, len(w)) if w[j] > w[j - 1]), len(w))
        worst = max(worst, max(abs(x - y) for x, y in zip(v1[:k], v2[:k])))
    return worst


def summarize(_args=None):
    import pandas as pd
    from scipy.stats import wilcoxon
    q = load()
    arms = [a for a in ["none_score", "none_smallest"] + ARMS + V2 if a in set(q.arm)]
    by = {a: q[q.arm == a] for a in arms}
    open_s = pd.read_csv(run.HERE / "timing_sam2.1-tiny.csv").open_s.median()
    lines = ["# Layer 1 zoom: results", "",
             "Generated by `zoom.py summarize`. The protocol and the decision rule are in README.md (written before the run). "
             f"SAM 2.1 tiny, {len(by[BASELINE])} defect regions. Arm = window rule + first-mask choice "
             "(none = no zoom, the head-to-head result; score = most confident mask).", "",
             "## 1. Quality and waiting", "",
             "mIoU@k = average outline quality after k clicks (1.0 = perfect); **mIoU@5 is the main measure**. "
             "NoC@90 = clicks to reach 90% overlap (capped at 20); NoF@90 = share never reaching 90%. "
             "Wait = model passes the person waits for after the first click (each about "
             f"{open_s:.2f} s on the laptop CPU, whatever the window size, because the model always resizes to 1,024 px). "
             "Not counted: the whole-photo pass when a photo opens (no zoom and the box rule need it; the app can do it "
             "in the background). [ ] = 95% confidence range.", ""]
    rows = []
    for a, d in by.items():
        lo, hi = run.boot_ci(d.miou5.to_numpy(float), d.img.to_numpy())
        rows.append([a, d.miou1.mean(), d.miou3.mean(), f"{d.miou5.mean():.3f} [{lo:.3f}, {hi:.3f}]", d.noc90.mean(),
                     f"{100 * d.nof90.mean():.1f}%", d.wait1.median(), f"{d.wait1.mean() * open_s:.1f}", d.wait5.mean()])
    lines.append(run.md_table(["Arm", "mIoU@1", "mIoU@3", "mIoU@5 (main)", "NoC@90", "NoF@90",
                               "Wait median (passes)", "Wait mean (s, laptop)", "Passes in 5 clicks"], rows))

    lines += ["", f"## 2. Each zoom arm vs no zoom ({BASELINE}), same defects", "",
              "mIoU@5 difference (positive = zoom better) with its 95% range, wins/losses/ties per defect, and p (Holm) "
              "= chance of a difference this big if there were none, corrected for testing 4 arms; below 0.05 = real.", ""]
    pv = q.pivot_table(index=["img", "region"], columns="arm", values="miou5").dropna()
    groups = pv.index.get_level_values("img").to_numpy()
    zoom_arms = [a for a in ARMS if a in pv]
    raw, rows = [], []
    for a in zoom_arms:
        d = (pv[a] - pv[BASELINE]).to_numpy(float)
        lo, hi = run.boot_ci(d, groups)
        raw.append(wilcoxon(d[d != 0]).pvalue if (d != 0).any() else 1.0)
        rows.append([a, f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())])
    adj = run.holm(np.array(raw)) if raw else []
    for row, p in zip(rows, adj):
        row.append(f"{p:.3g}")
    lines.append(run.md_table(["Arm", "mIoU@5 gain", "Zoom better", "Zoom worse", "Ties", "p (Holm)"], rows))

    lines += ["", "## 3. Gain by defect size (mIoU@5 minus no zoom)", "",
              "Where zoom helps and where it stops helping: this is how \"small\" is defined (README). "
              "Size = share of the photo; if the defect were a square, 0.01% would be about 12 px across, 0.1% about "
              "39 px, 1% about 122 px (thin scratches of the same area are longer and narrower).", ""]
    tab = q.pivot_table(index="size", columns="arm", values="miou5", aggfunc="mean", observed=True)
    counts = by[BASELINE].groupby("size", observed=True).size()
    size_arms = [a for a in ARMS + V2 if a in pv]
    lines.append(run.md_table(["Size", "n", f"{BASELINE} (mIoU@5)"] + [f"{a} gain" for a in size_arms],
                              [[s, int(counts.get(s, 0)), tab.loc[s, BASELINE]]
                               + [f"{tab.loc[s, a] - tab.loc[s, BASELINE]:+.3f}" for a in size_arms] for s in tab.index]))
    if "grow_smallest_v2" in pv:  # the chosen arm (README): how sure each band's gain is, and what it costs in waiting
        a, size = "grow_smallest_v2", by["grow_smallest_v2"].set_index(["img", "region"])["size"].reindex(pv.index)
        rows = []
        for s in size.cat.categories:
            m = (size == s).to_numpy()
            d = (pv[a] - pv[BASELINE]).to_numpy(float)[m]
            lo, hi = run.boot_ci(d, groups[m])
            w = by[a].set_index(["img", "region"]).wait1.reindex(pv.index)[m]
            rows.append([s, int(m.sum()), f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", int((d > 0).sum()), int((d < 0).sum()),
                         f"{100 * (w >= 2).mean():.0f}%"])
        lines += ["", f"{a} by size: gain with its 95% range (a range crossing 0 = no clear gain or loss), and the share "
                  "of defects waiting 2 or more passes after the first click (the window had to grow).", "",
                  run.md_table(["Size", "n", "Gain [95% range]", "Better", "Worse", "Wait 2+ passes"], rows)]

    lines += ["", "## 4. Decision rule applied (from README, fixed before the run)", ""]
    if zoom_arms:
        sig = dict(zip(zoom_arms, adj))
        gain = {a: (pv[a] - pv[BASELINE]).mean() for a in zoom_arms}
        ok = [a for a in zoom_arms if gain[a] >= GAIN_MIN and sig[a] < 0.05 and by[a].wait1.median() <= WAIT_MAX]
        lines.append(f"- Arms with a gain of at least {GAIN_MIN}, significant, and a median wait of at most {WAIT_MAX} "
                     f"pass after the first click: {', '.join(ok) or 'none'}")
        outcome = f"zoom with {max(ok, key=gain.get)}" if ok else "no zoom"
        lines.append(f"- Rule outcome: **{outcome}** (to be confirmed by me after reading the results)")

        a, b = sorted(zoom_arms, key=gain.get, reverse=True)[:2]
        d = (pv[a] - pv[b]).to_numpy(float)
        lo, hi = run.boot_ci(d, groups)
        worst = by["none_score"].nsmallest(8, "miou1")[["img", "region"]]  # head-to-head step 10 failure figure
        fail = q.merge(worst, on=["img", "region"]).groupby("arm").miou5.mean()
        lines += ["", "## 5. Side checks (added after the results; not part of the rule)", "",
                  f"- Top two arms head to head, {a} minus {b}: mIoU@5 {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], "
                  f"{a} better on {(d > 0).sum()}, {b} better on {(d < 0).sum()}, ties {(d == 0).sum()}, "
                  f"Wilcoxon p {wilcoxon(d[d != 0]).pvalue:.3g} (one extra test, no correction)",
                  "- mIoU@5 on the 8 failure-case defects (worst first clicks, `docs/figures/layer1_failures_sam2.1-tiny.png`): "
                  + ", ".join(f"{x} {fail[x]:.2f}" for x in arms)]

    news = [a for a in V2 if a in pv]
    if news:
        lines += ["", "## 6. v2: one mask when a new window is cut (README section \"v2\", rule fixed before the run)", "",
                  "v2 rows are also in table 1. Collapse = a click where a new window was cut and the IoU fell by more "
                  "than 0.3 (the pcb1 \"Missing\" case in the gallery). Change = v2 minus v1 mIoU@5 on the same defects; "
                  "p (Holm) corrected for the 2 tests. Check = largest IoU difference before v1's first new window "
                  "(v2 changes nothing before it, so it should be about 0).", ""]
        rows, stats, ps = [], [], []
        for new in news:
            old = new.removesuffix("_v2")
            d = (pv[new] - pv[old]).to_numpy(float)
            lo, hi = run.boot_ci(d, groups)
            (n1, f1, e1), (n2, f2, e2) = collapses(by[old]), collapses(by[new])
            ps.append(wilcoxon(d[d != 0]).pvalue if (d != 0).any() else 1.0)
            stats.append((old, new, f2 < f1, d.mean()))
            rows.append([old.split("_")[0], f"{f1} of {n1} ({e1} in clicks 2-5)", f"{f2} of {n2} ({e2} in clicks 2-5)",
                         f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]",
                         int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())])
        use = []
        for row, (old, new, fewer, m), p in zip(rows, stats, run.holm(np.array(ps))):
            row += [f"{p:.3g}", f"{same_before(by[old], by[new]):.4f}"]
            use.append(new if fewer and not (m < 0 and p < 0.05) else old)
        lines.append(run.md_table(["Window rule", "Collapses v1 (of new windows)", "Collapses v2", "mIoU@5 change",
                                   "v2 better", "v2 worse", "Ties", "p (Holm)", "Check"], rows))
        g = {a: (pv[a] - pv[BASELINE]).to_numpy(float) for a in use}
        p2 = dict(zip(use, run.holm(np.array([wilcoxon(x[x != 0]).pvalue for x in g.values()]))))
        ok = [a for a in use if g[a].mean() >= GAIN_MIN and p2[a] < 0.05 and by[a].wait1.median() <= WAIT_MAX]
        lines += ["", f"- Step 1, v2 replaces v1 where it has fewer collapses and is not significantly lower: {', '.join(use)}",
                  f"- Step 2, the original rule on those: qualify {', '.join(ok) or 'none'} -> **"
                  + (f"zoom with {max(ok, key=lambda a: g[a].mean())}" if ok else "no zoom")
                  + "** (to be confirmed by me after reading the results)"]
        if len(use) == 2:
            d = (pv[use[0]] - pv[use[1]]).to_numpy(float)
            lo, hi = run.boot_ci(d, groups)
            lines.append(f"- Side check, {use[0]} minus {use[1]}: mIoU@5 {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

    from PIL import Image  # photo sizes (header only), to turn area shares into pixels
    wh = {p.parents[3].name: Image.open(p).size for p in run.DATA.glob("*/Data/Images/Anomaly/*.JPG")}
    arm = "grow_smallest_v2" if "grow_smallest_v2" in by else "grow_smallest"
    d = by[arm]
    side = np.sqrt(d.area_frac * [wh[p][0] * wh[p][1] for p in d["product"]])  # width if the defect were a square
    best, thin = d.curve.map(max), d.defect.str.contains("Scratch|Crack")
    lines += ["", f"## 7. Why so many defects never reach 90% ({arm})", "",
              "IoU is harsh on small and thin shapes. An outline only 1 px too big all round gives (s / (s + 2))^2 for a "
              "square of side s: 0.69 at 10 px, 0.83 at 21 px (the median defect), below 0.90 for anything under 37 px. "
              "On a 3 px wide scratch, 1 px extra on each side gives 3 / 5 = 0.60. "
              f"{100 * (side < 37).mean():.1f}% of the defects are under 37 px (if square). VisA's hand-drawn outlines are "
              "unlikely to be exact to the pixel, so part of \"never reaches 90%\" is edge tolerance, not model failure. "
              "Best IoU = the highest reached within 20 clicks.", "",
              run.md_table(["Defects", "n", "Never reach 90%", "Median best IoU"],
                           [[name, int(m.sum()), f"{100 * d.nof90[m].mean():.1f}%", f"{best[m].median():.2f}"]
                            for name, m in (("all", side > 0), ("under 37 px (if square)", side < 37),
                                            ("37 px or more", side >= 37), ("scratches and cracks", thin),
                                            ("other defect types", ~thin))])]

    if "grow_smallest_v2" in pv:  # growth cap: exact from the stored runs, no new run needed
        a = "grow_smallest_v2"
        g, n = (by[x].set_index(["img", "region"]).reindex(pv.index) for x in (a, BASELINE))
        jump, whole = (g.wait1 >= 3).to_numpy(), (g.wait1 == 4).to_numpy()
        check = max(abs(float(x) - float(y)) for i1, i2 in zip(g.ious[whole].astype(str), n.ious[whole].astype(str))
                    for x, y in zip(i1.split(), i2.split()))
        capped = np.where(jump, pv[BASELINE], pv[a])
        cell = lambda x, f="+.3f": "{:{f}} [{:{f}}, {:{f}}]".format(x.mean(), *run.boot_ci(x, groups), f=f)
        rows = []
        for name, v, w in ((a, pv[a].to_numpy(float), g.wait1.to_numpy()), ("capped", capped, np.minimum(g.wait1, 2))):
            rows.append([name, cell(v, ".3f"), cell(v - pv[BASELINE].to_numpy(float)), cell(v - pv[a].to_numpy(float)),
                         f"{100 * (w == 1).mean():.1f}%", f"{100 * (w == 2).mean():.1f}%", f"{100 * (w >= 3).mean():.1f}%"])
        lines += ["", "## 8. Growth cap: after 512 px, go straight to the whole photo (decided after the results)", "",
                  f"Computed exactly from the stored runs: a defect whose window would grow past 512 px "
                  f"({jump.sum()} of {len(jump)}) jumps to the whole photo, which is exactly the no-zoom path (check: the "
                  f"{whole.sum()} defects that already grew to the whole photo match no zoom, largest IoU difference "
                  f"{check:.5f}). The whole-photo pass is done when the photo opens, so the jump adds no wait after the click. "
                  "Waits = model passes after the first click.", "",
                  run.md_table(["Arm", "mIoU@5 [95% range]", "vs no zoom", f"vs {a}", "1 pass", "2 passes", "3+ passes"], rows)]
    if "grow_smallest_v2" in pv:  # contrast (computed in the head-to-head): still a factor after zoom?
        from scipy.stats import spearmanr
        h = pd.read_csv(run.HERE / "quality_sam2.1-tiny.csv")[["product", "image", "region", "contrast"]]
        c = q[q.arm.isin([BASELINE, "grow_smallest_v2"])].astype({"image": int}).merge(h, on=["product", "image", "region"])
        c["third"] = pd.qcut(c.contrast, 3, labels=["low", "mid", "high"])
        lines += ["", "## 9. Does contrast still matter after zoom?", "",
                  "Contrast = colour difference between the defect and a 7 px ring around it (head-to-head). Spearman = how "
                  "closely contrast and mIoU@5 rise together (0 = no link, 1 = always). Cells: mIoU@5 per size band and "
                  f"contrast third. Contrast vs size: Spearman {spearmanr(c.contrast, c.area_frac).statistic:.2f} "
                  "(nearly unrelated, so contrast is its own factor).", ""]
        for a in (BASELINE, "grow_smallest_v2"):
            x = c[c.arm == a]
            t = x.pivot_table(index="size", columns="third", values="miou5", aggfunc="mean", observed=True)
            lines += [f"**{a}** (Spearman {spearmanr(x.contrast, x.miou5).statistic:.2f})", "",
                      run.md_table(["Size", "low contrast", "mid", "high"], [[s] + list(t.loc[s]) for s in t.index]), ""]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results.md")


def selftest(_args=None):
    W, H = 1000, 800
    assert square(10, 10, 256, W, H) == (0, 0, 256, 256)  # pushed inside the photo
    assert square(990, 790, 256, W, H) == (744, 544, 1000, 800)
    assert square(500, 400, 4096, W, H) == (0, 0, 1000, 800)  # bigger than the photo: the whole photo
    small = np.zeros((H, W), bool)
    small[390:410, 490:510] = True  # 20 px defect
    big = np.zeros((H, W), bool)
    big[300:500, 400:600] = True  # 200 px defect: fits in 256 px, but with no room around it
    corner = np.zeros((H, W), bool)
    corner[0:20, 0:20] = True  # defect in the photo's corner
    assert has_margin(small, square(500, 400, 256, W, H), W, H)
    assert not has_margin(big, square(500, 400, 256, W, H), W, H)  # the PCB-dirt case from the look
    assert has_margin(big, square(500, 400, 512, W, H), W, H)  # one doubling gives it room
    assert has_margin(corner, square(5, 5, 256, W, H), W, H)  # photo edges don't count
    assert box_window(small, [(500, 400)], W, H) == square(499, 399, 256, W, H)  # tiny box: minimum window
    b = box_window(big, [(500, 400)], W, H)
    assert b[2] - b[0] == int(RATIO * 199)  # 1.4 x the box
    fat = np.zeros((H, W), bool)
    fat[389:411, 489:511] = True  # the 20 px defect drawn 1 px too big all round
    assert run.iou(fat, small) < 0.9 and run.tiou(fat, small) == 1.0 and run.tiou(np.zeros_like(small), small) == 0.0
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selftest", "quality", "summarize"])
    ap.add_argument("--visa", type=Path, default=run.DATA, help="folder with the VisA product folders")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS + V2)
    a = ap.parse_args()
    {"selftest": selftest, "quality": quality, "summarize": summarize}[a.cmd](a)
