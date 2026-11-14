"""Layer 2 -> layer 1 handover: layer 2 flags a photo and marks its hottest spots, layer 1 draws an outline from each
spot, and one simple rule decides whether the outline is offered to the person (README.md next to this file).

  Layer 2: the look's two best variants (PatchCore tiled, AnomalyDINO tiled; ../layer2-look/look2.py), same photos and
    thresholds as the look.
  Layer 1: SAM 2.1 tiny's first outline from one click, grow window 256 -> 512 -> whole photo (the growth cap), smallest
    of the 3 masks (../layer1-zoom/README.md).
  Offer rule ("sits on the hot spot"): at least half of the outline lies in the spot's hot core, the pixels at least
    halfway from the good-photo level (the pixel threshold) up to the spot's peak. (Measured from the good-photo level,
    not from zero: anomaly maps never go down to zero, so "half the peak" would cover most of the photo.) The two
    halves are fixed before the run, not tuned.
  python handover.py    # self-test, no model or data needed
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer2-look"))
sys.path.insert(0, str(HERE.parent / "layer1-zoom"))
import look2  # noqa: E402  layer 2 detectors, good photos, wilson
import zoom  # noqa: E402  layer 1 zoom windows (square, has_margin, View)

run = look2.run
VARIANTS = [("patchcore", 2), ("dino", 2)]  # the look's best two (tiled)
K_SPOTS, SEP = 10, 64  # at most 10 hot spots per flagged photo, at least 64 px apart (34-72% of these products'
# defects sit on photos with more than 3 defects, so a small cap would undercount the handover)
NEAR = 16  # a spot "points at" a defect if it lies on it or within 16 px (a thin crack is only 3-5 px wide)
GOOD_TIOU = 0.75  # "near-correct" outline: tolerant IoU 0.75 or more (layer 1's strong/middle tiers)
BAR, MARGIN = 0.70, 0.05  # decision rule (README): offered outlines at least 70% near-correct; PatchCore tiled wins
# if it hands over near-correct outlines for at most 5 points fewer hard defects than AnomalyDINO tiled (non-inferiority)


def spots(smap, thr, k=K_SPOTS, sep=SEP):
    """The k hottest local peaks above the pixel threshold, at least sep px apart: [(x, y), ...]."""
    peak = (smap == maximum_filter(smap, size=2 * sep + 1)) & (smap > thr)
    ys, xs = np.nonzero(peak)
    order = np.argsort(-smap[ys, xs], kind="stable")[:k]
    return [(int(xs[i]), int(ys[i])) for i in order]


def on_hot_spot(mask, smap, xy, thr):
    """The offer rule: at least half of the outline lies in the spot's hot core (at least halfway from the good-photo
    level thr up to the spot's peak)."""
    if not mask.any():
        return False
    core = smap >= thr + 0.5 * (smap[xy[1], xy[0]] - thr)
    return bool((mask & core).sum() >= 0.5 * mask.sum())


def near(gt, xy, r=NEAR):
    """The spot lies on the defect or within r px of it."""
    ys, xs = np.nonzero(gt)
    return bool(len(xs)) and int(((xs - xy[0]) ** 2 + (ys - xy[1]) ** 2).min()) <= r * r


def outline(pred, rgb, xy):
    """Layer 1's first outline from one click at xy (grow window with the growth cap, smallest mask).
    Returns (mask, model passes after the click; the whole-photo pass is read when the photo opens)."""
    view = zoom.View(pred, rgb)
    W, H = view.W, view.H
    for side in (zoom.SIDE_MIN, 2 * zoom.SIDE_MIN, None):
        view.look(zoom.square(xy[0], xy[1], side, W, H) if side else (0, 0, W, H))
        masks, scores, _ = view.predict([xy], [1])
        m = masks[run.pick(masks, scores, "smallest")]
        if side is None or view.win == (0, 0, W, H) or zoom.has_margin(m, view.win, W, H):
            return m, view.passes - int(view.win == (0, 0, W, H))


def handover(det, pred, rgb, regs, keep_masks=False):
    """One photo: layer 2's decision and spots, layer 1's outline from each spot, the offer rule, and each outline's
    best IoU against the photo's defect regions (0 on a good photo). Returns (photo dict, list of outline dicts);
    masks only with keep_masks (pictures), since a full run would hold gigabytes of them."""
    smap, s = det.score(rgb)
    flagged = s > det.img_thr
    rows = []
    for rank, xy in enumerate(spots(smap, det.pix_thr) if flagged else []):
        m, passes = outline(pred, rgb, xy)
        ious = [(run.iou(m, gt), run.tiou(m, gt), r) for r, (_, gt) in enumerate(regs or [])]
        iou, tiou, region = max(ious) if ious else (0.0, 0.0, -1)
        region = region if tiou > 0 else -1  # an outline that overlaps no defect belongs to none
        rows.append(dict(rank=rank, x=xy[0], y=xy[1], offered=on_hot_spot(m, smap, xy, det.pix_thr), iou=iou,
                         tiou=tiou, region=region, spot_near_defect=any(near(gt, xy) for _, gt in (regs or [])),
                         area=float(m.mean()), passes=passes, **({"mask": m} if keep_masks else {})))
    return dict(score=s, flagged=flagged, n_spots=len(rows), smap=smap if keep_masks else None), rows


def ideal(pred, rgb, gt):
    """Reference: layer 1's first outline from a perfect click (the defect's deepest point), as in the layer 1 runs."""
    m, _ = outline(pred, rgb, run.deepest(gt)[0])
    return run.iou(m, gt), run.tiou(m, gt)


def ideals(pred, product):
    """Layer 1 from a perfect click, once per product: {(photo, region): (iou, tiou)}."""
    out = {}
    for _, path, regs in run.cases(run.DATA, {"skipped": 0}, products={product}):
        rgb = run.rgb_of(path)
        for k, (_, gt) in enumerate(regs):
            out[("defect/" + Path(path).stem, k)] = ideal(pred, rgb, gt)
    return out


def evaluate(det, pred, product, test_good, ref):
    """Every check photo and defect photo of the product, as the person would see it.
    Returns (photos, outlines, regions) as lists of dicts; ref = ideals(pred, product)."""
    photos, outlines, regions = [], [], []
    items = [(p, None) for p in test_good]
    items += [(path, regs) for _, path, regs in run.cases(run.DATA, {"skipped": 0}, products={product})]
    for path, regs in items:
        photo = ("defect/" if regs is not None else "good/") + Path(path).stem
        p, rows = handover(det, pred, run.rgb_of(path), regs)
        photos.append(dict(product=product, photo=photo, defect=regs is not None, score=p["score"],
                           flagged=p["flagged"], n_spots=p["n_spots"], n_offered=sum(r["offered"] for r in rows),
                           passes=sum(r["passes"] for r in rows)))
        outlines += [dict(r, product=product, photo=photo, defect_photo=regs is not None) for r in rows]
        for k, (name, gt) in enumerate(regs or []):
            mine = [r for r in rows if r["region"] == k]
            offered = [r["tiou"] for r in mine if r["offered"]]
            regions.append(dict(product=product, photo=photo, region=k, defect=name,
                                weak=name == look2.PRODUCTS[product], side=float(np.sqrt(gt.sum())),
                                flagged=p["flagged"], spot_near=any(near(gt, (r["x"], r["y"])) for r in rows),
                                best_offered=max(offered, default=0.0),
                                best_any=max((r["tiou"] for r in mine), default=0.0),
                                ideal_iou=ref[(photo, k)][0], ideal_tiou=ref[(photo, k)][1]))
    return photos, outlines, regions


def summarize(Ph, O, Rg, path=HERE / "results.md"):
    """results.md and three CSVs (next to it), with plain meanings. Returns the results.md path."""
    for name, df in (("photos", Ph), ("outlines", O), ("regions", Rg)):
        df.to_csv(path.parent / f"{name}.csv", index=False)
    pct = lambda k, n: "{:.0f}% [{:.0f}, {:.0f}]".format(100 * k / n, *(100 * v for v in look2.wilson(k, n))) if n else "n/a"
    rows = []
    keys = [(k, g) for k, g in Rg.groupby(["product", "variant"], sort=False)]
    keys += [(("all", v), g) for v, g in Rg.groupby("variant", sort=False)]
    for (product, variant), r in keys:
        sel = lambda df: df[(df.variant == variant) & ((df["product"] == product) | (product == "all"))]
        ph, o = sel(Ph), sel(O).astype({"offered": bool, "tiou": float})  # typed: an empty column would filter wrongly
        good_ph, bad_ph, w = ph[~ph.defect], ph[ph.defect], r[r.weak]
        off = o[o.offered]
        near = o[o.tiou >= GOOD_TIOU]
        key = lambda df: df["product"] + "/" + df.photo  # photo names repeat across products ("defect/000")
        photo_hit = set(key(off[off.tiou >= GOOD_TIOU]))
        rows.append([product, variant, pct(bad_ph.flagged.sum(), len(bad_ph)),
                     pct(key(bad_ph).isin(photo_hit).sum(), len(bad_ph)),
                     pct(r.spot_near.sum(), len(r)),
                     pct((r.best_offered >= GOOD_TIOU).sum(), len(r)), pct((w.best_offered >= GOOD_TIOU).sum(), len(w)),
                     pct((r.ideal_tiou >= GOOD_TIOU).sum(), len(r)), pct((w.ideal_tiou >= GOOD_TIOU).sum(), len(w)),
                     pct((off.tiou >= GOOD_TIOU).sum(), len(off)), pct(near.offered.sum(), len(near)),
                     f"{good_ph.n_offered.mean():.2f}",
                     f"{bad_ph[bad_ph.flagged].n_offered.mean():.1f}" if bad_ph.flagged.any() else "n/a",
                     f"{ph[ph.flagged].passes.mean():.1f}" if ph.flagged.any() else "n/a"])
    lines = ["# Layer 2 -> layer 1 handover: results", "",
             "Generated by `handover.summarize`. Layer 2 (the look's photos, memories and thresholds) flags a photo and "
             f"marks up to {K_SPOTS} hot spots; layer 1 (SAM 2.1 tiny, grow window with the growth cap) draws an outline from each "
             "spot; the outline is **offered** if at least half of it lies in the spot's hot core (at least halfway from "
             f"the good-photo level up to the spot's peak). Near-correct = tolerant IoU {GOOD_TIOU} or more (1 px of edge "
             "forgiven). [ ] = 95% range (Wilson).", "",
             run.md_table(["Product", "Variant", "Defect photos flagged",
                           "Defect photos with a near-correct offered outline", "Spot on or next to the defect",
                           "Defects with a near-correct offered outline", "Weak type: same",
                           "Perfect click: near-correct first outline", "Weak type: same",
                           "Offered outlines that are near-correct", "Near-correct outlines that were offered",
                           "Offers per good photo", "Offers per flagged defect photo",
                           "Layer 1 passes per flagged photo"], rows), "",
             "- **Defect photos flagged:** layer 2 tells the person about the photo (same thresholds as the look).",
             "- **Defect photos with a near-correct offered outline:** the photo gets at least one offered outline that "
             "is near-correct (per photo; many photos hold several defects).",
             f"- **Spot on or next to the defect:** at least one of layer 2's hot spots lies on the defect or within {NEAR} "
             "px of it (is it pointing at the right place? a thin crack is only 3-5 px wide, so 'exactly inside' would "
             "undercount).",
             "- **Defects with a near-correct offered outline:** the person is handed an outline of this defect that is "
             "already near-correct, before any click. **Weak type:** the same for layer 1's hard type on that product.",
             "- **Perfect click: near-correct first outline:** reference, layer 1 alone from the ideal click (the "
             "defect's deepest point), as in the layer 1 runs, with the same window rule. It needs no flag (the person "
             "clicks), while the handover needs layer 2 to flag the photo and place a spot; the gap between the two is "
             "everything starting from layer 2 costs.",
             "- **Offered outlines that are near-correct:** of everything offered, how much was right (the trust "
             "number; the 70% bar: below it an aid does more harm than good, Wickens & Dixon 2007).",
             "- **Near-correct outlines that were offered:** how many good outlines the rule let through (the rest the "
             "person never sees, only the glow).",
             "- **Offers per good photo:** outlines offered on good photos (false offers), per photo.",
             f"- **Offers per flagged defect photo:** how many outlines a flagged defect photo shows (clutter; at most "
             f"{K_SPOTS} spots per photo, at least {SEP} px apart).",
             "- **Layer 1 passes per flagged photo:** model passes for the outlines (about 1.6 s each on a laptop CPU)."]
    lines += ["", "## Decision rule (fixed before the results, README)", ""] + decide(O, Rg)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def decide(O, Rg, cheap="patchcore tiled", other="dino tiled"):
    """Step 1: a variant qualifies if at least 70% of its offered outlines are near-correct. Step 2 (non-inferiority):
    the cheaper variant wins if, on the hard defects, its share handed a near-correct outline is at most 5 points below
    the other's (lower end of the 95% range of the paired difference, resampling whole photos); otherwise the other."""
    lines, ok = [], []
    for v in (cheap, other):
        off = O[(O.variant == v) & O.offered.astype(bool)]
        k, n = int((off.tiou.astype(float) >= GOOD_TIOU).sum()), len(off)
        share = k / n if n else 0.0
        lo, hi = look2.wilson(k, n) if n else (0.0, 0.0)
        ok += [v] if share >= BAR else []
        lines.append(f"- Step 1, {v}: {100 * share:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] of {n} offered outlines are "
                     f"near-correct -> {'meets' if share >= BAR else 'misses'} the {100 * BAR:.0f}% bar")
    hit = Rg.assign(hit=(Rg.best_offered >= GOOD_TIOU).astype(float))
    pv = hit[hit.weak].pivot_table(index=["product", "photo", "region"], columns="variant", values="hit").dropna()
    d = (pv[cheap] - pv[other]).to_numpy()
    lo, hi = run.boot_ci(d, np.array([f"{p}/{ph}" for p, ph, _ in pv.index]))
    lines.append(f"- Step 2, hard defects handed a near-correct outline, {cheap} minus {other}: "
                 f"{100 * d.mean():+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}] on {len(d)} defects; margin "
                 f"{100 * MARGIN:.0f} points")
    if not ok:
        verdict = "no variant meets the bar: the app offers no outlines (glow only) until the rule is improved"
    elif len(ok) == 1:
        verdict = f"only {ok[0]} meets the bar: {ok[0]}"
    else:
        verdict = cheap if lo > -MARGIN else other
        verdict += (" (not worse than the other by more than the margin, and lighter)" if lo > -MARGIN
                    else f" ({cheap} may be more than {100 * MARGIN:.0f} points worse)")
    lines.append(f"- Rule outcome: **{verdict}** (to be confirmed by me after reading the results)")
    return lines


def selftest():
    smap = np.zeros((300, 300), np.float32)
    smap[50, 50], smap[60, 60], smap[200, 200] = 5.0, 4.0, 3.0  # two peaks close together, one far away
    assert spots(smap, 1.0, k=3, sep=64) == [(50, 50), (200, 200)]  # the near second peak is suppressed
    assert spots(smap, 4.5) == [(50, 50)]  # only peaks above the threshold
    glow = np.full((100, 100), 0.6, np.float32)  # maps never go down to zero: normal areas at 0.6, the spot at 1.0
    glow[40:60, 40:60] = 1.0
    inside, spill = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
    inside[45:55, 45:55] = True
    spill[0:100, 30:70] = True  # mostly outside the hot square
    assert on_hot_spot(inside, glow, (50, 50), 0.7) and not on_hot_spot(spill, glow, (50, 50), 0.7)
    assert not on_hot_spot(np.zeros((100, 100), bool), glow, (50, 50), 0.7)
    assert on_hot_spot(spill, glow, (50, 50), 0.0)  # measured from zero, the 0.6 baseline counts as hot: the flaw
    crack = np.zeros((100, 100), bool)
    crack[20:80, 50:53] = True  # a 3 px crack
    assert near(crack, (60, 40)) and not near(crack, (80, 40)) and not near(np.zeros_like(crack), (50, 50))
    print("selftest ok")


if __name__ == "__main__":
    selftest()
