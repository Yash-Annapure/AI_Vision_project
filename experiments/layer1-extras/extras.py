"""Layer 1 extras: a box drag instead of the first click, a cleanup of the mask the person sees, and the data-lab run
that measures plain and tolerant IoU on every defect for the chosen setup.

Used by layer1_extras.ipynb; the plan and prediction go in README.md before the data-lab run.
  python extras.py selftest               # no model needed
  python extras.py quality --device cuda  # data lab: no zoom and the chosen zoom, plain + tolerant IoU per click
  python extras.py summarize              # results.md from the CSVs
"""
import argparse
import sys
import time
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


ARMS = ["none_smallest", "grow_smallest_v2"]  # no zoom and the chosen zoom; the capped setup is built from both


def quality(args):
    """Data lab: every defect, both arms, plain and tolerant IoU after every click (same clicks as the stored runs)."""
    import torch
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # plain float32, as every run
    pred = run.load_model(zoom.MODEL, args.device)
    for arm in ARMS:
        out = HERE / f"tolerant_{arm}.csv"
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
                    tol = []

                    def record(m, *_):  # tolerant IoU of every mask the person sees; the mask itself is unchanged
                        tol.append(run.tiou(m, gt))
                        return m

                    ious, waits, _ = zoom.run_arm(pred, rgb, gt, arm, post=record)
                    rows.append(dict(arm=arm, product=prod, image=img_path.stem, region=r, defect=defect,
                                     area_frac=float(gt.mean()), ious=" ".join(f"{v:.4f}" for v in ious),
                                     tious=" ".join(f"{v:.4f}" for v in tol), waits=" ".join(map(str, waits))))
        run.write_csv(out, rows)


def load():
    """One row per defect: plain and tolerant IoU after 5 clicks for no zoom, the chosen zoom and the capped setup
    (the chosen zoom, or no zoom where its window would grow past 512 px; zoom README, growth cap)."""
    import pandas as pd
    from PIL import Image
    t = pd.concat([pd.read_csv(p) for p in sorted(HERE.glob("tolerant_*.csv"))], ignore_index=True)
    at5 = lambda s: (v := [float(x) for x in str(s).split()])[min(4, len(v) - 1)]  # stopped early: the last value
    t["plain"], t["tolerant"] = t.ious.map(at5), t.tious.map(at5)
    t["wait1"] = t.waits.astype(str).str.split().str[0].astype(int)
    d = t.pivot_table(index=["product", "image", "region"], columns="arm", values=["plain", "tolerant", "wait1"])
    out = pd.DataFrame(index=d.index)
    jump = d[("wait1", "grow_smallest_v2")] >= 3
    for m in ("plain", "tolerant"):
        out[f"{m} none"], out[f"{m} zoom"] = d[(m, "none_smallest")], d[(m, "grow_smallest_v2")]
        out[f"{m} chosen"] = out[f"{m} zoom"].where(~jump, out[f"{m} none"])
    info = t[t.arm == ARMS[1]].set_index(["product", "image", "region"]).loc[out.index]
    wh = {p.parents[3].name: Image.open(p).size for p in run.DATA.glob("*/Data/Images/Anomaly/*.JPG")}
    out["side"] = [(a * wh[p][0] * wh[p][1]) ** 0.5 for a, (p, _, _) in zip(info.area_frac, out.index)]
    out["defect"] = info.defect.to_numpy()
    out["thin"] = info.defect.str.contains("Scratch|Crack").to_numpy()
    out["img"] = [f"{p}/{int(i):03d}" for p, i, _ in out.index]
    return out.reset_index(), t


def coverage(d, by=("product", "defect"), min_n=15):
    """Chosen setup per group: n, plain and tolerant mIoU@5, share reaching tolerant 0.90, median width, tier."""
    import pandas as pd
    g = d.groupby(list(by)).apply(lambda x: pd.Series({
        "n": len(x), "plain": x["plain chosen"].mean(), "tolerant": x["tolerant chosen"].mean(),
        "reach": (x["tolerant chosen"] >= 0.9).mean(), "px": x.side.median()}))
    g = g[g.n >= min_n].sort_values("tolerant", ascending=False)
    g["tier"] = pd.cut(g.tolerant, [0, 0.75, 0.9, 1.01], right=False, labels=["weak", "middle", "strong"]).astype(str)
    return g


def summarize(_args=None):
    import pandas as pd
    d, t = load()
    q = zoom.load()  # stored runs (zoom experiment): the plain IoU here must be the same
    q["image"] = q["image"].astype(int)
    check = 0.0
    for arm in ARMS:
        a = t[t.arm == arm].astype({"image": int}).merge(q[q.arm == arm], on=["product", "image", "region"])
        check = max(check, max(abs(float(x) - float(y)) for i1, i2 in zip(a.ious_x.astype(str), a.ious_y.astype(str))
                               for x, y in zip(i1.split(), i2.split())))
    g = d.img.to_numpy()
    ci = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(v.mean(), *run.boot_ci(v.to_numpy(float), g))
    gain = lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(v.mean(), *run.boot_ci(v.to_numpy(float), g))
    share = lambda v: f"{100 * (v >= 0.9).mean():.1f}%"
    lines = ["# Layer 1 extras: plain and tolerant IoU on every defect", "",
             "Generated by `extras.py summarize`. Plain IoU counts every pixel of disagreement with VisA's hand-drawn "
             "outline; tolerant IoU forgives mistakes within 1 px of the other outline (`run.tiou`). Both after 5 clicks. "
             "Chosen = SAM 2.1 tiny with grow_smallest_v2 and the growth cap. [ ] = 95% confidence range. "
             f"Check: the plain IoU here reproduces the stored zoom runs (largest difference {check:.5f}).", "",
             "## 1. All defects", "",
             run.md_table(["Setup", "Plain mIoU@5", "Tolerant mIoU@5", "Plain >= 0.90", "Tolerant >= 0.90"],
                          [[name, ci(d[f"plain {k}"]), ci(d[f"tolerant {k}"]), share(d[f"plain {k}"]),
                            share(d[f"tolerant {k}"])] for name, k in (("no zoom", "none"), ("zoom, uncapped", "zoom"),
                                                                       ("chosen", "chosen"))]),
             "", "## 2. Zoom's gain under each measure (chosen minus no zoom, same defects)", "",
             run.md_table(["Measure", "Gain [95% range]"],
                          [[m, gain(d[f"{m} chosen"] - d[f"{m} none"])] for m in ("plain", "tolerant")]),
             "", "## 3. Chosen setup by defect group", "",
             "Size = the defect's width if it were a square; under 37 px, plain IoU can't reach 0.90 with even 1 px of "
             "disagreement all round (zoom results section 7).", "",
             run.md_table(["Defects", "n", "Plain mIoU@5", "Tolerant mIoU@5", "Plain >= 0.90", "Tolerant >= 0.90"],
                          [[name, int(m.sum()), f"{d['plain chosen'][m].mean():.3f}", f"{d['tolerant chosen'][m].mean():.3f}",
                            share(d["plain chosen"][m]), share(d["tolerant chosen"][m])]
                           for name, m in (("all", d.side > 0), ("under 37 px", d.side < 37), ("37 px or more", d.side >= 37),
                                           ("scratches and cracks", d.thin), ("other defect types", ~d.thin))])]

    cov = coverage(d)
    tiers = cov.groupby("tier", sort=False).n.agg(["count", "sum"])
    row = lambda k, r: [k, int(r.n), f"{r.plain:.2f}", f"{r.tolerant:.2f}", f"{100 * r.reach:.0f}%", f"{r.px:.0f}"]
    lines += ["", "## 4. Coverage: chosen setup by product and by defect type", "",
              "Tolerant mIoU@5 sorts the rows. Reach 90% = share of defects at tolerant IoU 0.90 or more after 5 clicks. "
              "Median px = typical defect width if it were a square. Tier (by tolerant mIoU@5): strong 0.90 or more, middle "
              "0.75 to 0.90, weak under 0.75. "
              + ", ".join(f"{t}: {int(r['count'])} types, {int(r['sum'])} defects" for t, r in tiers.iterrows())
              + f"; {int((d.groupby(['product', 'defect']).size() < 15).sum())} types with fewer than 15 defects are left out.", "",
              run.md_table(["Product", "n", "Plain mIoU@5", "Tolerant mIoU@5", "Reach 90%", "Median px"],
                           [row(k, r) for k, r in coverage(d, ["product"], 0).iterrows()]), "",
              run.md_table(["Product: defect type", "n", "Plain mIoU@5", "Tolerant mIoU@5", "Reach 90%", "Median px", "Tier"],
                           [row(f"{k[0]}: {k[1]}", r) + [r.tier] for k, r in cov.iterrows()])]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results.md")


def selftest(_args=None):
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selftest", "quality", "summarize"], nargs="?", default="selftest")
    ap.add_argument("--visa", type=Path, default=run.DATA, help="folder with the VisA product folders")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"selftest": selftest, "quality": quality, "summarize": summarize}[a.cmd](a)
