"""Layer 2 -> layer 1 handover v2: all 10 products, a better prompt, and an offer rule chosen on calibration photos
and judged on separate test photos (README.md next to this file).

  Layer 2: PatchCore tiled (../layer2-look/look2.py), same rules as the look.
  Spots: as v1 (../layer2-handover/handover.py): up to 10 peaks above the pixel threshold, at least 64 px apart.
  Arm "click" (v1): one click at the spot; grow window 256 -> 512 -> whole photo; smallest of SAM's 3 masks.
  Arm "box+points" (new): the spot's hot region gives a box (the app's box tool window: 1.4x its longer side, at least
    256 px, the whole photo above 512 px), a positive point at the spot and 2 negative points at the coldest places of
    a ring just outside the hot region (CLIP-SAM cascaded prompts; ClipSAM: box + points together); of SAM's 3 masks
    keep the one that best isolates the hot area (highest anomaly contrast; SAA-style mask selection).
  Offer evidence, independent of where the click sits: SAM's predicted IoU, SAM's stability score (on its low-res
    logits, offset 1), and anomaly contrast (mean anomaly inside the outline / mean in a ring around it). The signal
    and its cut-off are chosen on the calibration half (selective prediction: at least 70% near-correct, as many
    near-correct offers as possible) and judged once on the test half.
  Results are keyed by (product, photo, region) and (product, photo, arm, rank); summarize() asserts the keys are
  unique, because photo names repeat across products.
  python handover2.py    # self-test, no model or data needed
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer2-handover"))
sys.path.insert(0, str(HERE.parent / "layer1-extras"))
import handover  # noqa: E402  v1: spots, click outline, near, on_hot_spot, ideal, GOOD_TIOU, BAR, MARGIN

look2, run, zoom = handover.look2, handover.run, handover.zoom
GOOD_TIOU, BAR, MARGIN = handover.GOOD_TIOU, handover.BAR, handover.MARGIN
ARMS = ["click", "box+points"]
SIGNALS = ["sam_score", "stability", "contrast"]
N_NEG, RING, MIN_OFFERS = 2, 16, 20  # negative points, ring width (px), fewest calibration offers to trust a cut-off


def products():
    """The 10 tuning products (held-out Fryum and Pipe fryum left out)."""
    return sorted(p.name for p in run.DATA.iterdir()
                  if (p / "Data/Images/Anomaly").is_dir() and p.name not in run.HELD_OUT)


def tiers():
    """Layer 1's tier for each (product, defect type) from the layer 1 coverage map (tolerant mIoU@5: strong >= 0.90,
    middle 0.75-0.90, weak < 0.75); types with fewer than 15 defects are 'rare type'."""
    import extras
    cov = extras.coverage(extras.load()[0])
    return {k: t for k, t in cov.tier.items()}


def hot_region(smap, xy, thr):
    """The spot's connected hot core: pixels at least halfway from the good-photo level up to the spot's peak."""
    core = (smap >= thr + 0.5 * (smap[xy[1], xy[0]] - thr)).astype(np.uint8)
    lab = cv2.connectedComponents(core)[1]
    return lab == lab[xy[1], xy[0]]


def ring_of(mask, width):
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask


def prompts(smap, region, xy, n_neg=N_NEG, ring=RING):
    """Box around the hot region, a positive point at the spot, n_neg negative points at the coldest places of a ring
    just outside the region (kept at least 2*ring px apart)."""
    ys, xs = np.nonzero(region)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    ry, rx = np.nonzero(ring_of(region, ring))
    negs = []
    for i in np.argsort(smap[ry, rx], kind="stable"):
        p = (int(rx[i]), int(ry[i]))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= (2 * ring) ** 2 for q in negs):
            negs.append(p)
        if len(negs) == n_neg:
            break
    return box, [xy] + negs, [1] + [0] * len(negs)


def contrast(mask, smap, width=10):
    """Mean anomaly inside the outline / mean in a ring around it (>1 = the outline isolates a hotter area)."""
    r = ring_of(mask, width)
    if not mask.any() or not r.any():
        return 0.0
    return float(smap[mask].mean() / max(float(smap[r].mean()), 1e-6))


def stability(lo, offset=1.0):
    """SAM's stability score on its low-res logits: area above +offset / area above -offset."""
    big = int((lo > -offset).sum())
    return float((lo > offset).sum() / big) if big else 0.0


def _passes(view):
    return view.passes - int(view.win == (0, 0, view.W, view.H))  # the whole photo is read when it opens


def outline_click(pred, rgb, xy):
    """Arm "click" (v1): one click, grow window with the growth cap, smallest mask.
    Returns (mask, SAM predicted IoU, stability, passes)."""
    view = zoom.View(pred, rgb)
    W, H = view.W, view.H
    for side in (zoom.SIDE_MIN, 2 * zoom.SIDE_MIN, None):
        view.look(zoom.square(xy[0], xy[1], side, W, H) if side else (0, 0, W, H))
        masks, scores, lo = view.predict([xy], [1])
        k = run.pick(masks, scores, "smallest")
        if side is None or view.win == (0, 0, W, H) or zoom.has_margin(masks[k], view.win, W, H):
            return masks[k], float(scores[k]), stability(lo[k]), _passes(view)


def outline_box(pred, rgb, box, pts, lbl, smap):
    """Arm "box+points": the box sets the window, SAM gets box + points, keep the mask with the highest contrast.
    Returns (mask, SAM predicted IoU, stability, passes)."""
    view = zoom.View(pred, rgb)
    W, H = view.W, view.H
    side = max(int(zoom.RATIO * max(box[2] - box[0], box[3] - box[1])), zoom.SIDE_MIN)
    view.look(zoom.square((box[0] + box[2]) // 2, (box[1] + box[3]) // 2, side, W, H)
              if side <= 2 * zoom.SIDE_MIN else (0, 0, W, H))
    masks, scores, lo = view.predict(pts, lbl, multi=True, box=box)
    k = max(range(len(masks)), key=lambda i: (contrast(masks[i], smap), -masks[i].sum()))
    return masks[k], float(scores[k]), stability(lo[k]), _passes(view)


def photo_outlines(det, pred, rgb, regs, keep=False):
    """One photo: layer 2's flag and spots; for each spot both arms' outline, their evidence and best match to the
    photo's defects (0 on a good photo). keep=True also returns masks, smap and prompts (pictures)."""
    smap, s = det.score(rgb)
    flagged = s > det.img_thr
    rows = []
    for rank, xy in enumerate(handover.spots(smap, det.pix_thr) if flagged else []):
        box, pts, lbl = prompts(smap, hot_region(smap, xy, det.pix_thr), xy)
        for arm, (m, sc, st, passes) in (("click", outline_click(pred, rgb, xy)),
                                          ("box+points", outline_box(pred, rgb, box, pts, lbl, smap))):
            ious = [(run.iou(m, gt), run.tiou(m, gt), r) for r, (_, gt) in enumerate(regs or [])]
            iou, tiou, region = max(ious) if ious else (0.0, 0.0, -1)
            rows.append(dict(arm=arm, rank=rank, x=xy[0], y=xy[1], iou=iou, tiou=tiou,
                             region=region if tiou > 0 else -1, sam_score=sc, stability=st, contrast=contrast(m, smap),
                             hot_rule=handover.on_hot_spot(m, smap, xy, det.pix_thr), passes=passes,
                             spot_near=any(handover.near(gt, xy) for _, gt in (regs or [])),
                             **({"mask": m, "box": box, "pts": pts, "lbl": lbl} if keep else {})))
    return dict(score=s, flagged=flagged, smap=smap if keep else None), rows


def evaluate(det, pred, product, good_check, ref, tier):
    """Every check photo and defect photo of the product. Alternate photos go to the calibration and test halves.
    Returns (photos, outlines, regions) as lists of dicts."""
    photos, outlines, regions = [], [], []
    items = [(p, None, ("cal", "test")[i % 2]) for i, p in enumerate(good_check)]
    items += [(path, regs, ("cal", "test")[i % 2]) for i, (_, path, regs)
              in enumerate(run.cases(run.DATA, {"skipped": 0}, products={product}))]
    for path, regs, split in items:
        photo = ("defect/" if regs is not None else "good/") + Path(path).stem
        p, rows = photo_outlines(det, pred, run.rgb_of(path), regs)
        photos.append(dict(product=product, photo=photo, split=split, defect=regs is not None, score=p["score"],
                           flagged=p["flagged"]))
        outlines += [dict(r, product=product, photo=photo, split=split, defect_photo=regs is not None) for r in rows]
        for k, (name, gt) in enumerate(regs or []):
            regions.append(dict(product=product, photo=photo, region=k, split=split, defect=name,
                                tier=tier.get((product, name), "rare type"), side=float(np.sqrt(gt.sum())),
                                flagged=p["flagged"], ideal_tiou=ref[(photo, k)][1]))
    return photos, outlines, regions


def check_keys(Ph, O, Rg):
    """Photo names repeat across products: every table must be keyed by product as well (memory rule)."""
    for df, keys in ((Ph, ["product", "photo"]), (O, ["product", "photo", "arm", "rank"]),
                     (Rg, ["product", "photo", "region"])):
        assert not df.duplicated(keys).any(), f"duplicate keys {keys}"


def curve(o, signal):
    """Risk-coverage for one arm and signal: for every cut-off t (offer if signal >= t), the number of offers and the
    share near-correct. Returns a list of (t, offers, near-correct offers, share)."""
    vals = o[signal].to_numpy(float)
    good = (o.tiou.to_numpy(float) >= GOOD_TIOU)
    order = np.argsort(-vals, kind="stable")
    v, g = vals[order], np.cumsum(good[order])
    out = []
    for i in range(len(v)):
        if i + 1 == len(v) or v[i + 1] < v[i]:  # last offer at this cut-off
            out.append((float(v[i]), i + 1, int(g[i]), g[i] / (i + 1)))
    return out


def choose_gate(o_cal):
    """Selective prediction on the calibration half: the (signal, cut-off) with at least 70% near-correct offers (and
    at least MIN_OFFERS offers) that gives the most near-correct offers. None if no signal gets there."""
    best = None
    for s in SIGNALS:
        for t, n, k, share in curve(o_cal, s):
            if n >= MIN_OFFERS and share >= BAR and (best is None or k > best[3]):
                best = (s, t, n, k, share)
    return best


def summarize(Ph, O, Rg, path=HERE / "results.md"):
    """Choose each arm's offer rule on the calibration half, judge it on the test half. results.md + CSVs."""
    import pandas as pd
    check_keys(Ph, O, Rg)
    for name, df in (("photos", Ph), ("outlines", O), ("regions", Rg)):
        df.to_csv(path.parent / f"{name}.csv", index=False)
    O = O.astype({"tiou": float})
    pct = lambda k, n: "{:.0f}% [{:.0f}, {:.0f}]".format(100 * k / n, *(100 * v for v in look2.wilson(k, n))) if n else "n/a"
    gates, rows, tier_rows = {}, [], []
    tiers_seen = [t for t in ("strong", "middle", "weak", "rare type") if t in set(Rg.tier)]
    test_r, test_ph = Rg[Rg.split == "test"], Ph[Ph.split == "test"]
    for arm in ARMS:
        gates[arm] = g = choose_gate(O[(O.arm == arm) & (O.split == "cal")])
        o = O[(O.arm == arm) & (O.split == "test")]
        off = o[o[g[0]] >= g[1]] if g else o.iloc[:0]
        hit = off[off.tiou >= GOOD_TIOU]
        covered = set(zip(hit["product"], hit.photo, hit.region))
        is_cov = lambda r: [(p, ph, k) in covered for p, ph, k in zip(r["product"], r.photo, r.region)]
        old = o[o.hot_rule.astype(bool)]
        good_ph = test_ph[~test_ph.defect]
        false_offers = off[~off.defect_photo.astype(bool)]
        rows.append([arm, f"{g[0]} >= {g[1]:.3f} ({100 * g[4]:.0f}% of {g[2]} calibration offers)" if g else "none reaches 70%",
                     pct(int((off.tiou >= GOOD_TIOU).sum()), len(off)), pct(int(sum(is_cov(test_r))), len(test_r)),
                     f"{len(false_offers) / max(len(good_ph), 1):.2f}",
                     pct(int((old.tiou >= GOOD_TIOU).sum()), len(old)), f"{o.passes.mean():.2f}" if len(o) else "n/a"])
        for t in tiers_seen:
            r = test_r[test_r.tier == t]
            tier_rows.append([arm, t, len(r), pct(int(sum(is_cov(r))), len(r)),
                              pct(int((r.ideal_tiou >= GOOD_TIOU).sum()), len(r))])
    lines = ["# Layer 2 -> layer 1 handover v2: results", "",
             "Generated by `handover2.summarize`. All 10 tuning products, PatchCore tiled. Each product's photos alternate "
             "between a calibration half and a test half. Each arm's offer rule (an evidence signal and cut-off) is "
             "chosen on the calibration half (at least 70% near-correct, as many near-correct offers as possible, at "
             f"least {MIN_OFFERS} offers) and judged once on the test half; every number below is from the **test half**. "
             f"Near-correct = tolerant IoU {GOOD_TIOU} or more after one prompt. [ ] = 95% range (Wilson). Keys checked "
             "unique (product, photo, region).", "",
             "## 1. Offer rule and its result (test half)", "",
             run.md_table(["Arm", "Offer rule (chosen on calibration)", "Offered outlines that are near-correct",
                           "Defects handed a near-correct outline", "False offers per good photo",
                           "Old rule (hot core): offered near-correct", "Layer 1 passes per outline"], rows), "",
             "## 2. Where it helps: by layer 1's tier (test half)", "",
             "Tier = how well layer 1 outlines that defect type after 5 clicks (layer 1 coverage map): strong 0.90 or "
             "more, middle 0.75-0.90, weak under 0.75, rare type = fewer than 15 defects.", "",
             run.md_table(["Arm", "Tier", "Defects", "Handed a near-correct outline", "Perfect click: near-correct"],
                          tier_rows), "",
             "- **Offered outlines that are near-correct:** of everything offered on the test half, how much was right "
             "(the trust number, against the 70% bar).",
             "- **Defects handed a near-correct outline:** share of the test half's defects the person is handed a "
             "near-correct outline for, before any click (the photo must be flagged).",
             "- **False offers per good photo:** outlines offered on good test photos.",
             "- **Old rule:** v1's 'sits on the hot spot', on the same outlines, for comparison.",
             "- **Layer 1 passes per outline:** model passes to draw one outline (about 1.6 s each on a laptop CPU; the "
             "whole-photo pass is read when the photo opens and not counted).",
             "- **Perfect click:** layer 1 from the ideal click (no flag needed), the best one click can do."]
    lines += ["", "## 3. Decision rule (fixed before the results, README)", ""] + decide(O, Rg, gates)
    lines += ["", "## 4. Diagnosis (both halves; why the rule did or didn't find offers)", ""] + diagnose(O)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def diagnose(O):
    """Where the outlines go wrong: is layer 2's spot on a defect at all, and how good is the outline when it is?
    Plus the best share near-correct any signal reaches on the calibration half (at least MIN_OFFERS offers)."""
    lines = []
    for arm in ARMS:
        o = O[O.arm == arm].astype({"spot_near": bool})
        ok = o.tiou >= GOOD_TIOU
        best = []
        for s in SIGNALS:
            cv = [x for x in curve(o[o.split == "cal"], s) if x[1] >= MIN_OFFERS]
            if cv:
                t, n, k, share = max(cv, key=lambda x: x[3])
                best.append(f"{s} {100 * share:.0f}% ({k}/{n})")
        lines.append(f"- **{arm}:** {len(o)} outlines; spot on or within {handover.NEAR} px of a defect for "
                     f"{100 * o.spot_near.mean():.0f}%; near-correct {100 * ok[o.spot_near].mean():.0f}% when the spot is "
                     f"near a defect, {100 * ok[~o.spot_near].mean():.1f}% when it isn't; best calibration share "
                     f"near-correct by signal: {', '.join(best) or 'n/a'}")
    return lines


def decide(O, Rg, gates, simple="click", other="box+points"):
    """Step 1: an arm qualifies if, on the test half, at least 70% of its offered outlines are near-correct.
    Step 2 (non-inferiority): the simpler arm (click) wins if its share of test defects handed a near-correct outline
    is at most 5 points below the other's (lower end of the 95% range of the paired difference, resampling photos)."""
    lines, ok, hit = [], [], {}
    test_r = Rg[Rg.split == "test"]
    for arm in (simple, other):
        g, o = gates[arm], O[(O.arm == arm) & (O.split == "test")]
        off = o[o[g[0]] >= g[1]] if g else o.iloc[:0]
        k, n = int((off.tiou >= GOOD_TIOU).sum()), len(off)
        share = k / n if n else 0.0
        ok += [arm] if (g and n and share >= BAR) else []  # nothing offered never counts as meeting the bar
        cov = set(zip(*(off[off.tiou >= GOOD_TIOU][c] for c in ("product", "photo", "region"))))
        hit[arm] = np.array([(p, ph, r) in cov for p, ph, r in zip(test_r["product"], test_r.photo, test_r.region)], float)
        lines.append(f"- Step 1, {arm}: {100 * share:.0f}% of {n} offered outlines near-correct -> "
                     f"{'meets' if arm in ok else 'misses'} the {100 * BAR:.0f}% bar")
    d = hit[simple] - hit[other]
    lo, hi = run.boot_ci(d, np.array([f"{p}/{ph}" for p, ph in zip(test_r["product"], test_r.photo)]))
    lines.append(f"- Step 2, defects handed a near-correct outline, {simple} minus {other}: {100 * d.mean():+.1f} points "
                 f"[{100 * lo:+.1f}, {100 * hi:+.1f}] on {len(d)} test defects; margin {100 * MARGIN:.0f} points")
    if not ok:
        verdict = "no arm meets the bar: the app offers no outlines (glow only)"
    elif len(ok) == 1:
        verdict = f"only {ok[0]} meets the bar: offer outlines with {ok[0]}"
    else:
        verdict = f"offer outlines with {simple if lo > -MARGIN else other}"
    lines.append(f"- Rule outcome: **{verdict}** (to be confirmed by me after reading the results)")
    return lines


def selftest():
    smap = np.full((200, 200), 0.6, np.float32)
    smap[80:120, 80:120] = 1.0
    region = hot_region(smap, (100, 100), 0.7)
    assert region.sum() == 1600 and region[100, 100] and not region[10, 10]
    box, pts, lbl = prompts(smap, region, (100, 100))
    assert box == (80, 80, 120, 120) and lbl == [1, 0, 0] and pts[0] == (100, 100)
    for x, y in pts[1:]:
        assert not region[y, x] and abs(x - 100) <= 40 and abs(y - 100) <= 40  # negatives just outside the region
    inside, spill = np.zeros((200, 200), bool), np.zeros((200, 200), bool)
    inside[85:115, 85:115] = True
    spill[0:200, 60:140] = True
    assert contrast(inside, smap) > contrast(spill, smap) > 0  # an outline on the hot square isolates it better
    lo = np.full((10, 10), -5.0)
    lo[2:8, 2:8] = 5.0
    assert stability(lo) == 1.0  # sharp logits: the mask doesn't change with the threshold
    lo[2:8, 2:8] = 0.5
    assert stability(lo) == 0.0  # weak logits: the mask vanishes at +1
    import pandas as pd
    o = pd.DataFrame({"sam_score": [0.9, 0.8, 0.7, 0.6], "stability": [0, 0, 0, 0], "contrast": [0, 0, 0, 0],
                      "tiou": [1.0, 1.0, 0.0, 0.0]})
    assert curve(o, "sam_score")[1] == (0.8, 2, 2, 1.0)  # cut-off 0.8: 2 offers, both near-correct
    print("selftest ok")


if __name__ == "__main__":
    selftest()
