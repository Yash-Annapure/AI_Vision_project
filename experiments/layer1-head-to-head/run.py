"""Layer 1 head-to-head: click-to-mask models on VisA defects.

What is measured and why: README.md next to this file. Normally driven by layer1_head_to_head.ipynb;
the same steps work from a terminal:
  python run.py selftest                  # checks the click logic, no models needed
  python run.py fetch [--timing-only]     # streams VisA, keeps only the defect images we use
  python run.py smoke --device cuda       # each model clicks one defect: install problems show in a minute
  python run.py quality --device cuda     # data lab: every defect, every model
  python run.py timing --threads 8        # laptop CPU: speed, each model in a fresh process
  python run.py summarize                 # results.md from the CSVs
"""
import argparse
import csv
import importlib.util
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA, WEIGHTS = ROOT / "data" / "VisA", ROOT / "weights"
VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
HELD_OUT = {"fryum", "pipe_fryum"}  # untouched until the final unseen-product test
TIMING_IMAGES = {"000", "001", "002"}
MAX_CLICKS, MIN_PX, N_RANDOM, SEED = 20, 16, 5, 0
RULES = ("score", "smallest")  # first-click mask choice used for the click sequences
# Meta's own Hugging Face copies: the original dl.fbaipublicfiles.com/segment_anything_2/092824/ certificate
# expired on 2026-11-11. Same files (same SHA-256 as the copies the quality run used).
FB = "https://huggingface.co/facebook/sam2.1-hiera-{}/resolve/main/"
MODELS = {
    "sam2.1-tiny": ("sam2", "configs/sam2.1/sam2.1_hiera_t.yaml", FB.format("tiny") + "sam2.1_hiera_tiny.pt"),
    "sam2.1-small": ("sam2", "configs/sam2.1/sam2.1_hiera_s.yaml", FB.format("small") + "sam2.1_hiera_small.pt"),
    "mobilesam": ("mobilesam", "vit_t", "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"),
    "efficientvit-sam-l0": ("evit", "efficientvit-sam-l0",
                            "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt"),
}
# Defect-type name per VisA mask value (value 1 = first name). Source: github.com/amazon-science/spot-diff
# utils/id2class.py (Apache 2.0). Held-out products are left out on purpose.
_PCB = ["Bent", "Melt", "Scratch", "Missing"]
CLASSES = {
    "candle": ["Chunk Of Wax Missing", "Damaged Corner of Packaging", "weird candle wick", "Different Colour Spot",
               "Extra Wax in Candle", "Foreign Particals on Candle", "Wax Melded out of the candle", "Other"],
    "capsules": ["Bubble", "Discolor", "Scratch", "Leak", "Misshape"],
    "cashew": ["Burnt", "Corner or Edge Breakage", "Different Colour Spot", "Middle Breakage", "Small Holes",
               "Small Scratches", "Stuck Together", "Same Colour Spot", "Other"],
    "chewinggum": ["Chunk of gum missing", "Corner Missing", "Scratches", "Similar Colour Spot", "Small Cracks", "Other"],
    "macaroni1": ["Chip Around Edge And Corner", "Different Colour Spot", "Middle Breakage", "Similar Colour Spot",
                  "Small Cracks", "Small Scratches", "Other"],
    "macaroni2": ["Breakage down the middle", "Color spot similar to the Object", "Different Color spot",
                  "Small chip around edge", "Small Cracks", "Small Scratches", "Other"],
    "pcb1": _PCB, "pcb2": _PCB, "pcb3": _PCB,
    "pcb4": ["Burnt", "Scratch", "Missing", "Damage", "Extra", "Wrong Place", "Dirt"],
}


# ---------- click simulation (standard protocol, see README) ----------

def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def tiou(mask, gt, tol=1):
    """IoU that forgives mistakes within `tol` px of the other outline (hand-drawn edges aren't pixel-exact; crack
    studies score with a tolerance too). A mask 1 px too big or too small all round scores 1.0."""
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    near_gt, near_mask = (cv2.dilate(x.astype(np.uint8), k).astype(bool) for x in (gt, mask))
    tp, fp, fn = (mask & gt).sum(), (mask & ~near_gt).sum(), (gt & ~near_mask).sum()
    return float(tp / (tp + fp + fn)) if tp + fp + fn else 1.0


def deepest(region):
    """Point farthest from the region's edge (image border counts as edge). Returns ((x, y), distance)."""
    d = cv2.distanceTransform(np.pad(region, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return (int(x), int(y)), float(d.max())


def next_click(pred, gt):
    """Deepest point of the bigger mistake: positive if defect area is missing, negative if extra area is included."""
    (pos, dpos), (neg, dneg) = deepest(gt & ~pred), deepest(pred & ~gt)
    return (pos, 1) if dpos >= dneg else (neg, 0)


def pick(masks, scores, rule, gt=None):
    """Which of the 3 first-click masks to keep."""
    if rule == "score":
        return int(np.argmax(scores))
    if rule == "smallest":
        area = masks.reshape(len(masks), -1).sum(1).astype(float)
        area[area == 0] = np.inf
        return int(np.argmin(area))
    return int(np.argmax([iou(m, gt) for m in masks]))  # "oracle": best of 3, peeks at the answer


def noc(ious, thr):
    return next((i + 1 for i, v in enumerate(ious) if v >= thr), MAX_CLICKS)


def predict(pred, pts, lbl, prev=None, multi=None, box=None):
    """3 masks on the first click; afterwards 1 mask with the previous mask fed back in (SAM's own method).
    `multi` overrides the 3-or-1 choice (zoom v2: 1 mask when a new window is cut after several clicks).
    `box` (x0, y0, x1, y1) adds a box prompt (layer1-extras); with a box, clicks may be empty."""
    m, s, lo = pred.predict(point_coords=np.array(pts, dtype=np.float32) if len(pts) else None,
                            point_labels=np.array(lbl) if len(lbl) else None,
                            box=None if box is None else np.array(box, dtype=np.float32),
                            mask_input=prev, multimask_output=(prev is None) if multi is None else multi)
    return m.astype(bool), s, lo


def run_clicks(pred, gt, rule):
    """IoU after each simulated click. Stops at 20 clicks, or at >= 90% once 5 clicks are done (for mIoU@5)."""
    pts, lbl = [deepest(gt)[0]], [1]
    masks, scores, lo = predict(pred, pts, lbl)
    k = pick(masks, scores, rule)
    mask, prev, ious = masks[k], lo[k:k + 1], [iou(masks[k], gt)]
    while len(ious) < MAX_CLICKS and not (ious[-1] >= 0.90 and len(ious) >= 5) and (mask ^ gt).any():
        xy, positive = next_click(mask, gt)
        pts.append(xy)
        lbl.append(positive)
        masks, _, lo = predict(pred, pts, lbl, prev)
        mask, prev = masks[0], lo[0:1]
        ious.append(iou(mask, gt))
    return ious


# ---------- data and models ----------

def cases(visa, stats, only=None, products=None):
    """Yield (product, image_path, [(defect_type, region_mask), ...]) per defect image of the non-held-out products
    (or only of `products`, layer 2 look)."""
    for prod_dir in sorted(p for p in Path(visa).iterdir() if (p / "Data/Images/Anomaly").is_dir()):
        if prod_dir.name in HELD_OUT or (products and prod_dir.name not in products):
            continue
        for img_path in sorted((prod_dir / "Data/Images/Anomaly").glob("*.JPG")):
            if only and img_path.stem not in only:
                continue
            ids = np.array(Image.open(prod_dir / "Data/Masks/Anomaly" / f"{img_path.stem}.png"))
            assert ids.ndim == 2, f"unexpected mask format: {img_path}"
            regions = []
            for cid in np.unique(ids[ids > 0]):
                n, lab = cv2.connectedComponents((ids == cid).astype(np.uint8))
                for k in range(1, n):
                    region = lab == k
                    if region.sum() < MIN_PX:
                        stats["skipped"] += 1
                        continue
                    names = CLASSES.get(prod_dir.name, [])
                    regions.append((names[cid - 1] if cid <= len(names) else str(cid), region))
            yield prod_dir.name, img_path, regions


def weights(name):
    url = MODELS[name][2]
    ckpt = WEIGHTS / url.rsplit("/", 1)[1]
    if not ckpt.exists():
        import torch
        WEIGHTS.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(url, str(ckpt))
    return ckpt


def load_model(name, device):
    kind, cfg, _ = MODELS[name]
    ckpt = weights(name)
    if kind == "sam2":
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        return SAM2ImagePredictor(build_sam2(cfg, str(ckpt), device=device))
    if kind == "mobilesam":
        from mobile_sam import SamPredictor, sam_model_registry
        return SamPredictor(sam_model_registry[cfg](checkpoint=str(ckpt)).to(device).eval())
    # ponytail: efficientvit's model code imports its training tools (which need onnx, onnxsim, ...) only for a
    # training-time scheduler, and a triton GPU kernel for an RMS-norm layer. SAM inference uses neither, so stub
    # those two efficientvit files instead of installing a training stack. (Stubbing triton itself fooled torch
    # into thinking triton was installed.)
    from unittest.mock import MagicMock
    sys.modules.setdefault("efficientvit.apps.trainer.run_config", MagicMock())
    if importlib.util.find_spec("triton") is None:  # no triton on Windows / CPU-only torch
        sys.modules.setdefault("efficientvit.models.nn.triton_rms_norm", MagicMock())
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    return EfficientViTSamPredictor(create_efficientvit_sam_model(cfg, True, str(ckpt)).to(device).eval())


def find_cases(visa, keys):
    """(product, image_path, defect, mask) for each (product, image, region) key, e.g. rows of a results CSV."""
    keys = {(p, f"{int(i):03d}", int(r)) for p, i, r in keys}
    return [(p, path, d, g) for p, path, regions in cases(visa, {"skipped": 0}, only={k[1] for k in keys})
            for r, (d, g) in enumerate(regions) if (p, path.stem, r) in keys]


def draw(ax, rgb, gt, mask=None, click=None, title=""):
    """Zoom in on a defect: VisA's outline in green, a model mask shaded red, the click as a star.
    Returns the zoom box (x0, y0, x1, y1) so a caller can mark it on the whole photo."""
    ys, xs = np.nonzero(gt)
    pad = max(60, 3 * max(np.ptp(ys), np.ptp(xs)))
    y0, x0, y1, x1 = max(ys.min() - pad, 0), max(xs.min() - pad, 0), ys.max() + pad, xs.max() + pad
    ax.imshow(rgb[y0:y1, x0:x1])
    if mask is not None:
        m = mask[y0:y1, x0:x1].astype(float)
        ax.imshow(np.dstack([m, 0 * m, 0 * m, 0.35 * m]))  # red wash, so a mask filling the whole zoom still shows
        if 0 < m.mean() < 1:
            ax.contour(m, levels=[0.5], colors="red", linewidths=1.5)
    ax.contour(gt[y0:y1, x0:x1], levels=[0.5], colors="lime", linewidths=2)
    if click is not None:
        ax.plot(click[0] - x0, click[1] - y0, marker="*", color="white", markeredgecolor="black", markersize=13)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return x0, y0, x1, y1


def rgb_of(path):
    im = Image.open(path)
    assert im.getexif().get(274, 1) == 1, f"{path} has an EXIF rotation tag, so its mask may not line up"
    return np.array(im.convert("RGB"))


def contrast(lab, region):
    """CIELAB colour difference between the defect and a 7-px ring around it."""
    ring = cv2.dilate(region.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~region
    return float(np.linalg.norm(lab[region].mean(0) - lab[ring].mean(0))) if ring.any() else 0.0


def peak_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux reports KB
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20  # Windows


def write_csv(path, rows):
    if not rows:
        sys.exit(f"nothing to write for {path.name} - is --visa pointing at the extracted VisA folder?")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.name} ({len(rows)} rows)")


# ---------- commands ----------

def fetch(args):
    """Stream the VisA tar and keep only defect images + masks of the products we use (no 1.9 GB file on disk)."""
    have = len(list(Path(args.visa).glob("*/Data/Images/Anomaly/*.JPG")))
    if have >= (30 if args.timing_only else 1000):  # 10 products x 3 timing photos, or x 100 defect photos
        print(f"already have {have} defect photos in {args.visa}, skipping the download (delete it to re-fetch)")
        return
    want = re.compile(r"(?:^|/)(\w+)/Data/(Images|Masks)/Anomaly/(\d+)\.(JPG|png)$")
    safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    kept = 0
    with urllib.request.urlopen(VISA_URL) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
        for m in tar:
            hit = want.search(m.name)
            if not hit or hit[1] in HELD_OUT or (args.timing_only and hit[3] not in TIMING_IMAGES):
                continue
            m.name = f"{hit[1]}/Data/{hit[2]}/Anomaly/{hit[3]}.{hit[4]}"
            tar.extract(m, args.visa, **safe)
            kept += 1
    print(f"kept {kept} files in {args.visa}")


def smoke(args):
    """Load every model and click one defect, so install or format problems show up in a minute, not mid-run."""
    import torch
    prod, img_path, regions = next(c for c in cases(args.visa, {"skipped": 0}) if c[2])
    defect, gt = regions[0]
    for name in args.models:
        pred = load_model(name, args.device)
        with torch.inference_mode():
            pred.set_image(rgb_of(img_path))
            ious = run_clicks(pred, gt, "score")
        print(f"{name}: {prod}/{img_path.name} '{defect}': 1-click IoU {ious[0]:.3f}, {noc(ious, 0.90)} clicks to 90%")


def quality(args):
    import torch
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # plain float32, like the CPU
    for name in args.models:
        out = HERE / f"quality_{name}.csv"
        if out.exists():  # resume: finished models are skipped
            print(f"skip {name}: {out.name} exists")
            continue
        pred, stats, rows, t0 = load_model(name, args.device), {"skipped": 0}, [], time.perf_counter()
        with torch.inference_mode():
            for i, (prod, img_path, regions) in enumerate(cases(args.visa, stats)):
                if i % 100 == 0:
                    print(f"{name}: photo {i}, {time.perf_counter() - t0:.0f} s", flush=True)
                rgb = rgb_of(img_path)
                lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
                pred.set_image(rgb)
                for r, (defect, gt) in enumerate(regions):
                    row = dict(model=name, product=prod, image=img_path.stem, region=r, defect=defect,
                               area_frac=float(gt.mean()), contrast=contrast(lab, gt))
                    masks, scores, _ = predict(pred, [deepest(gt)[0]], [1])
                    for rule in ("score", "smallest", "oracle"):
                        row[f"iou1_{rule}"] = iou(masks[pick(masks, scores, rule, gt)], gt)
                    rng = np.random.default_rng(zlib.crc32(f"{prod}/{img_path.stem}/{r}".encode()) + SEED)
                    ys, xs = np.nonzero(gt)
                    rob = {rule: [] for rule in RULES}
                    for i in rng.choice(len(xs), N_RANDOM, replace=False):
                        m, s, _ = predict(pred, [(int(xs[i]), int(ys[i]))], [1])
                        for rule in RULES:
                            rob[rule].append(iou(m[pick(m, s, rule)], gt))
                    for rule in RULES:
                        row[f"rob1_{rule}"] = float(np.mean(rob[rule]))
                        row[f"ious_{rule}"] = " ".join(f"{v:.4f}" for v in run_clicks(pred, gt, rule))
                    rows.append(row)
        for row in rows:
            row["n_skipped"] = stats["skipped"]
        write_csv(out, rows)


def timing(args):
    if not args.model:  # one fresh process per model, so load time and memory don't mix between models
        for name in args.models:
            r = subprocess.run([sys.executable, __file__, "timing", "--model", name, "--threads", str(args.threads),
                                "--visa", str(args.visa)], capture_output=True, text=True)
            print(r.stdout + r.stderr, flush=True)  # captured, so it shows up in the notebook too
            r.check_returncode()
        return
    import torch
    torch.set_num_threads(args.threads)
    weights(args.model)  # download first, so it never counts as load time
    t0 = time.perf_counter()
    pred = load_model(args.model, "cpu")
    load_s = time.perf_counter() - t0
    items = [c for c in cases(args.visa, {"skipped": 0}, only=TIMING_IMAGES) if c[2]]
    rows, sanity = [], []
    with torch.inference_mode():
        for _ in range(3):  # warm-up, not recorded
            pred.set_image(rgb_of(items[0][1]))
        for prod, img_path, regions in items:
            rgb = rgb_of(img_path)
            t = time.perf_counter()
            pred.set_image(rgb)
            row = dict(model=args.model, product=prod, image=img_path.stem, open_s=time.perf_counter() - t)
            gt, pts, lbl, prev, mask = regions[0][1], [deepest(regions[0][1])[0]], [1], None, None
            for c in range(5):
                if c:
                    xy, positive = next_click(mask, gt)
                    pts.append(xy)
                    lbl.append(positive)
                t = time.perf_counter()
                masks, scores, lo = predict(pred, pts, lbl, prev)
                row[f"click{c + 1}_s"] = time.perf_counter() - t
                k = pick(masks, scores, "score") if prev is None else 0
                mask, prev = masks[k], lo[k:k + 1]
            rows.append(row)
            for r, (_, g) in enumerate(regions):  # same 1-click IoU as the GPU run, to check they match
                m, s, _ = predict(pred, [deepest(g)[0]], [1])
                sanity.append(dict(model=args.model, product=prod, image=img_path.stem, region=r,
                                   iou1_score_cpu=iou(m[pick(m, s, "score")], g)))
    for row in rows:
        row.update(load_s=load_s, peak_mb=peak_mb(), threads=args.threads, torch=torch.__version__)
    write_csv(HERE / f"timing_{args.model}.csv", rows)
    write_csv(HERE / f"sanity_{args.model}.csv", sanity)


def selftest(_args=None):
    yy, xx = np.mgrid[:101, :101]
    r = np.hypot(yy - 50, xx - 50)
    c_shape = (r < 45) & (r > 25) & ~((xx > 50) & (abs(yy - 50) < 12))
    (x, y), _ = deepest(c_shape)
    assert c_shape[y, x] and not c_shape[50, 50], "deepest point must be inside a C-shape; its centre is outside"
    gt = np.zeros((50, 50), bool)
    gt[10:30, 10:30] = True
    (x, y), lab = next_click(np.zeros_like(gt), gt)
    assert lab == 1 and gt[y, x], "empty prediction -> positive click inside the defect"
    pred = gt.copy()
    pred[35:48, 35:48] = True
    (x, y), lab = next_click(pred, gt)
    assert lab == 0 and pred[y, x] and not gt[y, x], "extra area -> negative click on the extra area"
    masks = np.zeros((3, 10, 10), bool)
    masks[0, :5] = True
    masks[1, 0, :3] = True
    assert pick(masks, np.array([.9, .5, .7]), "smallest") == 1, "an empty mask is never the 'smallest'"
    assert pick(masks, np.array([.9, .5, .7]), "score") == 0
    assert noc([.5, .86, .91], .85) == 2 and noc([.5, .86, .91], .90) == 3 and noc([.5], .9) == MAX_CLICKS
    assert iou(gt, gt) == 1.0 and iou(gt, ~gt) == 0.0
    print("selftest ok")


# ---------- summary ----------

def md_table(header, rows):
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows])


def boot_ci(values, groups, n=5000):
    """95% CI of the mean, resampling whole images (defects on the same image aren't independent)."""
    keys, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, weights=values), np.bincount(inv)
    idx = np.random.default_rng(SEED).integers(0, len(keys), (n, len(keys)))
    return np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def load_results():
    """Quality rows (one per model x defect) with the derived columns, plus timing rows (None if not run yet)."""
    import pandas as pd
    q = pd.concat([pd.read_csv(p) for p in sorted(HERE.glob("quality_*.csv"))], ignore_index=True)
    q["img"] = q["product"] + "/" + q["image"].astype(str).str.zfill(3)
    for rule in RULES:
        curves = q[f"ious_{rule}"].astype(str).str.split().map(lambda v: [float(x) for x in v])
        q[f"noc85_{rule}"] = curves.map(lambda v: noc(v, 0.85))
        q[f"noc90_{rule}"] = curves.map(lambda v: noc(v, 0.90))
        q[f"nof90_{rule}"] = curves.map(lambda v: float(max(v) < 0.90))
        # padded to 20 clicks: after a sequence stops (>= 90% or perfect), later clicks keep its last IoU
        q[f"curve_{rule}"] = curves.map(lambda v: v + [v[-1]] * (MAX_CLICKS - len(v)))
        for k in (1, 3, 5):
            q[f"miou{k}_{rule}"] = q[f"curve_{rule}"].map(lambda v, k=k: v[k - 1])
    q["size"] = pd.cut(q.area_frac, [0, 0.001, 0.01, 1], labels=["< 0.1%", "0.1-1%", "> 1%"])
    q["contrast_third"] = pd.qcut(q.contrast, 3, labels=["low", "mid", "high"])  # same defects for every model
    files = sorted(HERE.glob("timing_*.csv"))
    return q, pd.concat([pd.read_csv(p) for p in files], ignore_index=True) if files else None


def summarize(_args):
    import pandas as pd
    from scipy.stats import spearmanr, wilcoxon
    q, t = load_results()
    models = sorted(q.model.unique())
    by = {m: q[q.model == m] for m in models}
    lines = ["# Layer 1 head-to-head: results", "",
             "Generated by `run.py summarize`. The protocol and the decision rule are in README.md (written before the run).",
             "", f"Defects tested: {len(by[models[0]])} regions on {by[models[0]].img.nunique()} images "
             f"(10 products; Fryum + Pipe fryum held out). Regions under {MIN_PX} px skipped: {int(q.n_skipped.iloc[0])}.", ""]

    lines += ["## 1. First click", "",
              "1-click IoU = outline quality after one click (1.0 = perfect). Columns = how the first of the 3 masks is chosen: "
              "*most confident* (SAM default), *smallest* (our trick), *best-of-3* (ceiling, peeks at the answer). "
              "*Robust* = the same, averaged over 5 random click positions inside the defect (forgiveness for imprecise clicks).", ""]
    lines.append(md_table(["Model", "Most confident", "Smallest", "Best-of-3", "Robust (most conf.)", "Robust (smallest)"],
                          [[m, d.iou1_score.mean(), d.iou1_smallest.mean(), d.iou1_oracle.mean(),
                            d.rob1_score.mean(), d.rob1_smallest.mean()] for m, d in by.items()]))

    for rule, title in (("score", "most confident"), ("smallest", "smallest")):
        lines += ["", f"## 2{'a' if rule == 'score' else 'b'}. Clicking effort (first mask: {title})", "",
                  "mIoU@k = average outline quality after k clicks (1.0 = perfect); **mIoU@5 is the main measure**. "
                  "NoC@85 / NoC@90 = clicks needed to reach 85% / 90% overlap (fewer = less work; capped at 20). "
                  "NoF@90 = share of defects that never reach 90% in 20 clicks (a person would draw these by hand). "
                  "[ ] = 95% confidence range.", ""]
        rows = []
        for m, d in by.items():
            lo, hi = boot_ci(d[f"miou5_{rule}"].to_numpy(float), d.img.to_numpy())
            rows.append([m, d[f"miou1_{rule}"].mean(), d[f"miou3_{rule}"].mean(),
                         f"{d[f'miou5_{rule}'].mean():.3f} [{lo:.3f}, {hi:.3f}]", d[f"noc85_{rule}"].mean(),
                         d[f"noc90_{rule}"].mean(), f"{100 * d[f'nof90_{rule}'].mean():.1f}%"])
        lines.append(md_table(["Model", "mIoU@1", "mIoU@3", "mIoU@5 (main)", "NoC@85", "NoC@90", "NoF@90"], rows))

    speed = {}
    if t is not None:
        click_cols = [c for c in t.columns if c.startswith("click")]
        rows = []
        for m, d in t.groupby("model"):
            clicks = d[click_cols].to_numpy().ravel()
            speed[m] = (d.open_s.median(), np.median(clicks))
            rows.append([m, d.open_s.median(), d.open_s.quantile(0.9), np.median(clicks), np.quantile(clicks, 0.9),
                         d.load_s.iloc[0], f"{d.peak_mb.max():.0f}"])
        lines += ["", f"## 3. Speed on the laptop CPU ({int(t.threads.iloc[0])} threads, {len(t) // t.model.nunique()} images)", "",
                  "Open = seconds to prepare one image (once per image). Click = seconds from click to mask (every click). "
                  "Median = typical case; P90 = slow case (9 in 10 are faster). Load = model start-up. "
                  "Usability limits: 0.1 s feels instant, 1 s keeps the flow, 10 s loses attention.", ""]
        lines.append(md_table(["Model", "Open median", "Open P90", "Click median", "Click P90", "Load (s)", "Peak RAM (MB)"], rows))

    lines += ["", "## 4. Model vs model (same defects, most-confident rule)", "",
              "Difference in mIoU@5 (A minus B; positive = A's outlines are better after 5 clicks) with its 95% range, "
              "and how often each wins. p (Holm) = chance of a difference this big if the models were really equal, "
              "corrected for testing 6 pairs; below 0.05 counts as a real difference.", ""]
    pv = q.pivot_table(index=["img", "region"], columns="model", values="miou5_score").dropna()
    groups = pv.index.get_level_values("img").to_numpy()
    pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
    raw, rows = [], []
    for a, b in pairs:
        d = (pv[a] - pv[b]).to_numpy(float)
        lo, hi = boot_ci(d, groups)
        raw.append(wilcoxon(d[d != 0]).pvalue if (d != 0).sum() > 0 else 1.0)
        rows.append([f"{a} vs {b}", f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", int((d > 0).sum()), int((d < 0).sum()),
                     int((d == 0).sum())])
    adj = holm(np.array(raw)) if raw else []
    sig_worse = {}
    for (a, b), row, p in zip(pairs, rows, adj):
        row.append(f"{p:.3g}")
        mean_d = (pv[a] - pv[b]).mean()
        sig_worse[(a, b)], sig_worse[(b, a)] = p < 0.05 and mean_d < 0, p < 0.05 and mean_d > 0
    lines.append(md_table(["Pair", "mIoU@5 difference", "A wins", "B wins", "Ties", "p (Holm)"], rows))

    for col, title, note in (("product", "product", ""), ("size", "defect size (share of the image)", ""),
                             ("defect", "defect type", " Only types with at least 10 regions.")):
        lines += ["", f"## 5. mIoU@5 by {title} (most-confident rule)", "", f"Higher = better outline after 5 clicks.{note}", ""]
        tab = q.pivot_table(index=col, columns="model", values="miou5_score", aggfunc="mean", observed=True)
        counts = q[q.model == models[0]].groupby(col, observed=True).size()
        tab = tab[counts.reindex(tab.index).fillna(0) >= (10 if col == "defect" else 1)]
        lines.append(md_table([title.split(" (")[0].capitalize(), "n"] + models,
                              [[idx, int(counts.get(idx, 0))] + [tab.loc[idx, m] for m in models] for idx in tab.index]))

    lines += ["", "## 6. Does contrast matter?", "",
              "Spearman correlation between the defect's contrast (colour difference to its surroundings) and 1-click IoU. "
              "+1 = higher contrast always gives better outlines, 0 = no link. Plus 1-click IoU per contrast third.", ""]
    lines.append(md_table(["Model", "Spearman rho", "IoU low contrast", "IoU mid", "IoU high"],
                          [[m, spearmanr(d.contrast, d.iou1_score).statistic]
                           + [q[(q.model == m) & (q.contrast_third == t3)].iou1_score.mean() for t3 in ("low", "mid", "high")]
                           for m, d in by.items()]))

    sanity_files = sorted(HERE.glob("sanity_*.csv"))
    if sanity_files:
        s = pd.concat([pd.read_csv(p) for p in sanity_files], ignore_index=True).merge(
            q[["model", "product", "image", "region", "iou1_score"]], on=["model", "product", "image", "region"])
        lines += ["", "## 7. Check: laptop CPU vs data lab GPU", "",
                  "The same 1-click IoU computed on both machines. Differences near 0 mean the GPU quality numbers apply to the CPU too.", ""]
        lines.append(md_table(["Model", "Defects compared", "Mean |difference|", "Max |difference|"],
                              [[m, len(d), (d.iou1_score - d.iou1_score_cpu).abs().mean(),
                                (d.iou1_score - d.iou1_score_cpu).abs().max()] for m, d in s.groupby("model")]))

    lines += ["", "## 8. Decision rule applied (from README, fixed before the run)", ""]
    miou5 = {m: d.miou5_score.mean() for m, d in by.items()}
    passing = [m for m in models if m in speed and speed[m][1] <= 1.0 and speed[m][0] <= 10.0]
    if not passing:
        lines.append("No model has timing results that pass the speed gate yet.")
    else:
        best = max(passing, key=miou5.get)
        lines += [f"- Passed the speed gate (median click <= 1 s, median open <= 10 s): {', '.join(passing)}",
                  f"- Highest mIoU@5: **{best}** ({miou5[best]:.3f})"]
        for margin, label in ((0.02, "official"), (0.05, "speed-friendly check")):
            faster = [m for m in passing if speed[m][0] < speed[best][0] and miou5[m] >= miou5[best] - margin
                      and not sig_worse.get((m, best), False)]
            winner = min(faster, key=lambda m: speed[m][0]) if faster else best
            lines += [f"- Margin {margin} ({label}): faster, at most {margin} lower and not significantly worse: "
                      f"{', '.join(faster) or 'none'} -> **{winner}**"]
        lines.append("- Official outcome = the 0.02 line (to be confirmed by me after reading the results)")
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selftest", "fetch", "smoke", "quality", "timing", "summarize"])
    ap.add_argument("--visa", type=Path, default=DATA, help="folder with the VisA product folders")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--model", help=argparse.SUPPRESS)  # internal: timing runs one model per process
    ap.add_argument("--timing-only", action="store_true", help="fetch only images 000-002 per product")
    a = ap.parse_args()
    {"selftest": selftest, "fetch": fetch, "smoke": smoke, "quality": quality, "timing": timing,
     "summarize": summarize}[a.cmd](a)
