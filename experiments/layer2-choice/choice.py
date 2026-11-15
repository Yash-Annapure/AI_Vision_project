"""Layer 2 model choice: PatchCore tiled vs AnomalyDINO tiled, judged on pointing (flagging photos and touching
defects as the person sees it), all 10 tuning products (README.md next to this file).

Reuses the look's detectors, person-view evaluation and summary (../layer2-look/look2.py) with weak = layer 1's weak
tier (../layer2-handover2/handover2.py tiers()). Results keyed by (product, photo, region, variant).
  python choice.py    # self-test, no model or data needed
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer2-handover2"))
import handover2  # noqa: E402  products(), tiers(); brings look2 and run

look2, run = handover2.look2, handover2.run
VARIANTS = [("patchcore", 2), ("dino", 2)]  # the look's two best, both tiled
CHEAP, OTHER = "patchcore tiled", "dino tiled"
BAR, MARGIN = 0.70, 0.05  # decision rule (README): 7-of-10 bar; non-inferiority margin of 5 points


def evaluate(det, product, tier):
    """look2's person-view evaluation of one product, with each defect's layer 1 tier and weak = weak tier."""
    regs, photos, sec = look2.evaluate(det, product, look2.good_photos(product)[2])
    for r in regs:
        r["tier"] = tier.get((product, r["defect"]), "rare type")
        r["weak"] = r["tier"] == "weak"
    return regs, photos, sec


def check_keys(R, P):
    """Photo names repeat across products: keys include the product (memory rule)."""
    assert not R.duplicated(["product", "photo", "region", "variant"]).any(), "duplicate region keys"
    assert not P.duplicated(["product", "photo", "variant"]).any(), "duplicate photo keys"


def balanced(R, P, variant):
    """Photos handled correctly (balanced): mean of 'defect photo flagged and a defect caught' and 'good photo not
    flagged', keyed by (product, photo)."""
    r, p = R[R.variant == variant], P[P.variant == variant]
    hit = set(zip(r[r.caught.astype(bool)]["product"], r[r.caught.astype(bool)].photo))
    bad, good = p[p.defect.astype(bool)], p[~p.defect.astype(bool)]
    bad_ok = np.array([(a, b) in hit for a, b in zip(bad["product"], bad.photo)], float)
    return 0.5 * (bad_ok.mean() + (~good.flagged.astype(bool)).mean())


def decide(R, P):
    """Step 1: a variant qualifies if it handles at least 70% of photos correctly (balanced). Step 2 (non-inferiority):
    PatchCore tiled wins if its share of defects caught is at most 5 points below AnomalyDINO tiled's (lower end of the
    95% range of the paired difference, resampling whole photos); otherwise AnomalyDINO tiled."""
    lines, ok = [], []
    for v in (CHEAP, OTHER):
        b = balanced(R, P, v)
        ok += [v] if b >= BAR else []
        lines.append(f"- Step 1, {v}: photos handled correctly (balanced) {100 * b:.0f}% -> "
                     f"{'meets' if b >= BAR else 'misses'} the {100 * BAR:.0f}% bar")
    pv = R.assign(c=R.caught.astype(float)).pivot_table(index=["product", "photo", "region"], columns="variant",
                                                        values="c").dropna()
    d = (pv[CHEAP] - pv[OTHER]).to_numpy()
    lo, hi = run.boot_ci(d, np.array([f"{p}/{ph}" for p, ph, _ in pv.index]))
    lines.append(f"- Step 2, defects caught, {CHEAP} minus {OTHER}: {100 * d.mean():+.1f} points "
                 f"[{100 * lo:+.1f}, {100 * hi:+.1f}] on {len(d)} defects; margin {100 * MARGIN:.0f} points")
    if not ok:
        verdict = "neither meets the bar: layer 2 isn't worth having yet"
    elif len(ok) == 1:
        verdict = ok[0]
    else:
        verdict = CHEAP if lo > -MARGIN else OTHER
    lines.append(f"- Rule outcome: **{verdict}** (to be confirmed by me after reading the results)")
    return lines


def summarize(R, P, T, path=HERE / "results.md"):
    """The look's person-view table for all 10 products, a table by layer 1 tier, and the decision."""
    check_keys(R, P)
    path = look2.summarize(R, P, T, path=path)
    pct = lambda k, n: "{:.0f}% [{:.0f}, {:.0f}]".format(100 * k / n, *(100 * v for v in look2.wilson(k, n))) if n else "n/a"
    rows = [[v, t, int(((R.variant == v) & (R.tier == t)).sum()),
             pct(int(R[(R.variant == v) & (R.tier == t)].caught.sum()), int(((R.variant == v) & (R.tier == t)).sum()))]
            for v in (CHEAP, OTHER) for t in ("strong", "middle", "weak", "rare type") if (R.tier == t).any()]
    text = path.read_text(encoding="utf-8").replace("# Layer 2 look: results", "# Layer 2 model choice: results", 1)
    text = text.replace("A look on three products, not the decision.", "All 10 tuning products, the decision run.", 1)
    text += "\n".join(["", "## By layer 1 tier", "", "Defects caught (flagged and touched) by the tier of the defect's "
                       "type in layer 1's coverage map (strong / middle / weak / rare type).", "",
                       run.md_table(["Variant", "Tier", "Defects", "Defects caught"], rows), "",
                       "## Decision rule (fixed before the results, README)", ""] + decide(R, P)) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def selftest():
    import pandas as pd
    R = pd.DataFrame([dict(product=p, photo="defect/000", region=0, variant=v, caught=c)
                      for p in ("a", "b") for v, c in ((CHEAP, True), (OTHER, True))])
    P = pd.DataFrame([dict(product=p, photo=ph, variant=v, defect=ph.startswith("defect"), flagged=ph.startswith("defect"))
                      for p in ("a", "b") for ph in ("defect/000", "good/000") for v in (CHEAP, OTHER)])
    check_keys(R, P)
    assert balanced(R, P, CHEAP) == 1.0
    P2 = P.copy()
    P2.loc[(P2["product"] == "b") & (P2.photo == "good/000"), "flagged"] = True  # one false alarm out of 2 good photos
    assert balanced(R, P2, CHEAP) == 0.75
    try:
        check_keys(pd.concat([R, R.iloc[:1]]), P)
        raise AssertionError("duplicate keys not caught")
    except AssertionError as e:
        assert "duplicate region keys" in str(e)
    print("selftest ok")


if __name__ == "__main__":
    selftest()
