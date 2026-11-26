"""Layer 3 variants, offline on the cached features (data/layer3_features.pkl, written by experiments/layer3-choice):
the same replayed work queue (50 orders per product, same random draws), DINOv2, VisA's outline, three ways to pick
the type (README.md next to this file):
  mean      each type's average of the saved examples (the app now; must reproduce experiments/layer3-choice)
  centered  SimpleShot (Wang et al. 2019): subtract the mean of everything saved so far on the product, normalise
            again, then the closest average
  nearest   the single closest saved example (each example its own prototype, Prototypical Networks' other extreme)
and the "maybe a new type?" flag: closeness to the suggested type below a threshold that flags at most 5 in 100
suggestions of types already saved; set on half the products, checked on the other half.
  python variants.py    # self-test, no data needed
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer3-choice"))
import choice3  # noqa: E402  tally, boot_balanced, KEY (brings run)

run = choice3.run
VARIANTS = ["mean", "centered", "nearest"]
BUDGET = 0.05  # at most 5 in 100 suggestions of saved types flagged "maybe a new type?"
CATCH_MIN, FALSE_MAX = 0.5, 0.10  # flag rule (README), on the check products


def replay(D, X, variant, orders=choice3.ORDERS, seed=run.SEED):
    """choice3.queue with the type picked by `variant` (the same random calls, so the same orders). Adds `top`: the
    closeness of the defect to the suggested type (the flag's input)."""
    rng = np.random.default_rng(seed)
    types = sorted(D.defect.unique())
    y = D.defect.map({t: i for i, t in enumerate(types)}).to_numpy()
    on = {p: np.asarray(ix) for p, ix in D.groupby("photo").groups.items()}
    x = X.double().numpy()
    rows = []
    for order in range(orders):
        saved, sums, counts = [], np.zeros((len(types), x.shape[1])), np.zeros(len(types), int)
        for pos, p in enumerate(rng.permutation(sorted(on))):
            for j, i in enumerate(rng.permutation(on[p])):
                assert counts.sum() == len(saved)  # only labels saved before this defect
                seen, pred, top = np.flatnonzero(counts), "", np.nan
                if len(seen):
                    if variant == "mean" or (variant == "centered" and len(saved) < 2):
                        sims = (sums[seen] / np.linalg.norm(sums[seen], axis=1, keepdims=True)) @ x[i]
                    else:
                        S, q = x[saved], x[i]
                        if variant == "centered":
                            mu = S.mean(0)
                            S, q = S - mu, q - mu
                            S = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
                            q = q / max(np.linalg.norm(q), 1e-9)
                        per, Y = S @ q, y[saved]
                        sims = np.array([per[Y == t].max() if variant == "nearest" else
                                         S[Y == t].sum(0) @ q / np.linalg.norm(S[Y == t].sum(0)) for t in seen])
                    k = int(np.argmax(sims))
                    pred, top = types[seen[k]], float(sims[k])
                rows.append((order, i, pos, counts[y[i]], j == 0, len(seen),
                             types[counts.argmax()] if len(seen) else "", pred, top))
                saved.append(i)
                sums[y[i]] += x[i]
                counts[y[i]] += 1
    order, i, pos, seen, first, cands, major, pred, top = map(list, zip(*rows))
    return D.loc[i, choice3.KEY + ["defect"]].reset_index(drop=True).assign(
        order=order, pos=pos, seen=seen, first=first, cands=cands, major=major, pred=pred, top=top)


def compare(Es):
    """Per variant: balanced and plain share of shown suggestions right, with the paired difference to `mean`
    (95% range, whole photos resampled). Es: {variant: replay rows of all products}."""
    w = None
    for v, E in Es.items():
        t = choice3.tally(E[E.seen > 0]).rename(columns={"tests": f"tests_{v}", "right": f"right_{v}"})
        w = t if w is None else w.merge(t, on=choice3.KEY + ["defect"], how="outer", validate="1:1")
    for v in Es:
        assert (w[f"tests_{v}"] == w["tests_mean"]).all(), "variants must see the same suggestions"
        w[v] = w[f"right_{v}"] / w[f"tests_{v}"]
    b = choice3.boot_balanced(w, cols=list(Es))
    rows = []
    for v in Es:
        d = b[v][1] - b["mean"][1]
        rows.append(dict(variant=v, balanced=b[v][0], lo=np.percentile(b[v][1], 2.5), hi=np.percentile(b[v][1], 97.5),
                         plain=w[v].mean(), diff=b[v][0] - b["mean"][0], diff_lo=np.percentile(d, 2.5),
                         diff_hi=np.percentile(d, 97.5)))
    return pd.DataFrame(rows), w


def flag(E, tune):
    """The new-type threshold (closeness) set on the `tune` products: at most BUDGET of their suggestions of saved
    types fall below it. Returns (threshold, per product group: share of saved-type suggestions flagged (false) and
    share of first-of-type defects flagged (caught))."""
    known, new = E[E.seen > 0], E[(E.seen == 0) & (E.cands > 0)]  # new: its type unsaved, another type suggested
    v = np.sort(known[known["product"].isin(tune)].top.to_numpy())
    thr = float(v[int(BUDGET * len(v))])  # at most BUDGET of these lie strictly below it, at any sample size
    out = {}
    for name, sel in (("tune", lambda d: d["product"].isin(tune)), ("check", lambda d: ~d["product"].isin(tune))):
        k, n = known[sel(known)], new[sel(new)]
        out[name] = dict(false=float((k.top < thr).mean()), caught=float((n.top < thr).mean()), new=len(n) // choice3.ORDERS)
    return thr, out


def selftest():
    import torch
    rng = np.random.default_rng(1)
    D = pd.DataFrame(dict(product="p", photo=[f"{i:03d}" for i in range(30)], region=0,
                          defect=["a"] * 12 + ["b"] * 12 + ["c"] * 6))
    centres = {"a": [5, 0, 0], "b": [0, 5, 0], "c": [0, 0, 5]}
    X = torch.tensor(np.array([rng.normal(centres[t], 1) for t in D.defect]))
    X = X / X.norm(dim=1, keepdim=True)
    ref = choice3.queue(D, X.float(), orders=3)
    Es = {v: replay(D, X, v, orders=3) for v in VARIANTS}
    assert Es["mean"][["order", "photo", "pos", "seen", "pred"]].equals(ref[["order", "photo", "pos", "seen", "pred"]])
    for E in Es.values():  # same orders for every variant; separable types are named right once all are saved
        assert E[["order", "photo", "seen"]].equals(Es["mean"][["order", "photo", "seen"]])
        s = E[(E.seen > 0) & (E.cands == 3)]
        assert (s.pred == s.defect).mean() > 0.95
    C, _ = compare(Es)
    assert np.isclose(C.set_index("variant").loc["mean", "diff"], 0)
    E = Es["mean"].assign(product=lambda d: np.where(d.photo < "015", "p1", "p2"))
    thr, out = flag(E, ["p1"])
    assert out["tune"]["false"] <= BUDGET + 1e-9 and 0 <= out["check"]["caught"] <= 1
    print("selftest ok")


if __name__ == "__main__":
    selftest()
