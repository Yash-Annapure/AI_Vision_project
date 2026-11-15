"""Layer 2 look: what PatchCore and AnomalyDINO highlight on layer 1's weak cases, at normal resolution and tiled,
with a golden-sample view and "why flagged" examples. Data lab only (it needs good photos, fetched here).

Both methods are minimal versions of the published ones: a memory of good-photo patches, and a test patch's score is
its distance to the nearest remembered patch. Each runs at its published input size; both give a 32 x 32 patch grid.
  PatchCore (Roth et al., CVPR 2022): WideResNet-50 layers 2+3 at 256 px, 3x3 local averaging, 1% greedy coreset,
    Euclidean distance, image score = highest patch score.
  AnomalyDINO (Damm et al., WACV 2025): DINOv2 ViT-S/14 patch tokens at 448 px, cosine distance, full memory,
    image score = mean of the top 1% patch scores. (Its background masking and rotations are left out: option 4.)
Both maps are smoothed with a Gaussian of half a patch (PatchCore's published sigma 4 at 8 px patches), so the
smoothing is the same for both in photo terms.
Tiled = the tiled-ensemble idea (Rolih et al., CVPRW 2024): 2x2 overlapping tiles, one memory per tile position.
What the person sees: a photo is flagged when its image score passes the image threshold; only flagged photos show
highlights (pixels above the pixel threshold); an unflagged photo shows "No anomalies found" (docs/app_notes.md).
  python look2.py    # self-test, no model or data needed
"""
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer1-head-to-head"))
import run  # noqa: E402  data paths, VisA URL, defect regions, drawing

PRODUCTS = {"pcb4": "Missing", "macaroni1": "Small Cracks", "chewinggum": "Small Cracks"}  # layer 1's weak types
N_BANK, N_CAL, N_TEST = 200, 50, 50  # good photos per product: memory, thresholds, false-alarm check (disjoint)
VARIANTS = [("patchcore", 1), ("patchcore", 2), ("dino", 1), ("dino", 2)]  # (method, tiles per side)
COLORS = {"patchcore": "#1f77b4", "patchcore tiled": "#6baed6", "dino": "#ff7f0e", "dino tiled": "#fdae6b"}


def fetch_good(visa=run.DATA, products=tuple(PRODUCTS), n=N_BANK + N_CAL + N_TEST):
    """Stream the VisA tar once and keep the first n good photos of each product (no 1.9 GB file on disk)."""
    have = {p: len(list((Path(visa) / p / "Data/Images/Normal").glob("*.JPG"))) for p in products}
    if all(v >= n for v in have.values()):
        print("good photos already there:", have)
        return
    want = re.compile(r"(?:^|/)(\w+)/Data/Images/Normal/(\d+)\.JPG$")
    safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    kept = {p: 0 for p in products}
    with urllib.request.urlopen(run.VISA_URL) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
        for m in tar:
            hit = want.search(m.name)
            if hit and hit[1] in kept and kept[hit[1]] < n:
                m.name = f"{hit[1]}/Data/Images/Normal/{hit[2]}.JPG"
                tar.extract(m, visa, **safe)
                kept[hit[1]] += 1
    print("kept good photos:", kept)


def good_photos(product, visa=run.DATA):
    """(memory, thresholds, false-alarm check) lists of good photos, disjoint."""
    p = sorted((Path(visa) / product / "Data/Images/Normal").glob("*.JPG"))
    return p[:N_BANK], p[N_BANK:N_BANK + N_CAL], p[N_BANK + N_CAL:N_BANK + N_CAL + N_TEST]


def tiles(H, W, grid):
    """Whole photo (grid 1), or 2x2 overlapping tiles, each 60% of the side (grid 2)."""
    if grid == 1:
        return [(0, 0, W, H)]
    tw, th = int(W * 0.6), int(H * 0.6)
    return [(x, y, x + tw, y + th) for y in (0, H - th) for x in (0, W - tw)]


def coreset(x, n, proj=128):
    """PatchCore's greedy coreset: repeatedly add the patch farthest from those kept (on a random projection)."""
    z = x @ torch.randn(x.shape[1], proj, device=x.device, generator=torch.Generator(x.device).manual_seed(0))
    sel = torch.zeros(n, dtype=torch.long, device=x.device)
    d = ((z - z[0]) ** 2).sum(1)
    for j in range(1, n):
        sel[j] = d.argmax()
        d = torch.minimum(d, ((z - z[sel[j]]) ** 2).sum(1))
    return sel


def auroc(defect, good):
    """Chance that a random defect photo scores above a random good photo (1 = perfect, 0.5 = guessing)."""
    return float(mannwhitneyu(defect, good).statistic / (len(defect) * len(good)))


def wilson(k, n, z=1.96):
    """95% range of a share k/n (Wilson); with 50 photos a 5% rate can easily show as 0% or 10%."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


class Extractor:
    """Patch features of an image resized to the model's input: a (h, w, d) grid."""

    def __init__(self, kind, device, pretrained=True):
        import timm
        self.kind, self.device = kind, device
        if kind == "patchcore":
            self.size = 256
            self.net = timm.create_model("wide_resnet50_2.tv_in1k", pretrained=pretrained, features_only=True,
                                         out_indices=(2, 3))
        else:
            self.size = 448
            self.net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained, img_size=self.size)
        self.net = self.net.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, rgb):
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, (self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        if self.kind == "patchcore":
            f2, f3 = (F.avg_pool2d(f, 3, 1, 1) for f in self.net(x))  # 3x3 neighbourhood of each patch
            f = torch.cat([f2, F.interpolate(f3, f2.shape[-2:], mode="bilinear", align_corners=False)], 1)
            return f[0].permute(1, 2, 0)  # 32 x 32 x 1536
        t = self.net.forward_features(x)[0, self.net.num_prefix_tokens:]
        g = self.size // 14
        return F.normalize(t, dim=-1).view(g, g, -1)  # 32 x 32 x 384, unit length


class Bank:
    """Good patches of one tile position, with where each came from (photo index, row, column)."""

    def __init__(self, feats, where, cosine, keep=None):
        if keep and keep < len(feats):
            idx = coreset(feats, keep)
            feats, where = feats[idx], where[idx.cpu().numpy()]
        self.feats, self.where, self.cosine = feats, where, cosine

    def nearest(self, q, k=1):
        ds, ix = [], []
        for c in q.split(1024):
            d = (1 - c @ self.feats.T) if self.cosine else torch.cdist(c, self.feats)
            v, i = d.topk(k, largest=False)
            ds.append(v)
            ix.append(i)
        return torch.cat(ds), torch.cat(ix)


class Detector:
    """One product's layer 2: a memory per tile position, a pixel threshold from good photos (MVTec AD 2 rule:
    mean + 3 standard deviations) and an image threshold from a false-alarm budget (option 3)."""

    def __init__(self, ext, grid, bank, cal, budget=0.05):
        self.ext, self.grid, self.paths = ext, grid, list(bank)
        per_tile, descs = None, []
        for i, p in enumerate(self.paths):
            rgb = run.rgb_of(p)
            boxes = tiles(*rgb.shape[:2], grid)
            per_tile = per_tile or [([], []) for _ in boxes]
            fs = []
            for (x0, y0, x1, y1), (feats, where) in zip(boxes, per_tile):
                f = ext(rgb[y0:y1, x0:x1])
                h, w, d = f.shape
                rr, cc = np.mgrid[:h, :w]
                feats.append(f.reshape(-1, d))
                where.append(np.stack([np.full(h * w, i), rr.ravel(), cc.ravel()], 1))
                fs.append(f.reshape(-1, d))
            descs.append(F.normalize(torch.cat(fs).mean(0), dim=0))  # whole-photo summary, for the golden sample
        cosine = ext.kind == "dino"
        self.banks = [Bank(torch.cat(f), np.concatenate(w), cosine,
                           keep=None if cosine else max(1, len(torch.cat(f)) // 100)) for f, w in per_tile]
        self.descs = torch.stack(descs)
        maps, scores = zip(*(self.score(run.rgb_of(p)) for p in cal))
        pix = np.concatenate([m[::4, ::4].ravel() for m in maps])
        self.pix_thr = float(pix.mean() + 3 * pix.std())
        self.img_thr = float(np.quantile(scores, 1 - budget))

    @torch.inference_mode()
    def score(self, rgb):
        """(anomaly map at photo size, image score)."""
        H, W = rgb.shape[:2]
        acc, cnt, patch = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), []
        for (x0, y0, x1, y1), bank in zip(tiles(H, W, self.grid), self.banks):
            f = self.ext(rgb[y0:y1, x0:x1])
            h, w, d = f.shape
            dist = bank.nearest(f.reshape(-1, d))[0][:, 0].view(h, w)
            patch.append(dist.flatten())
            m = F.interpolate(dist[None, None], (self.ext.size, self.ext.size), mode="bilinear", align_corners=False)
            sigma = 0.5 * self.ext.size / h  # half a patch: 4 px for PatchCore (as published), 7 px for AnomalyDINO
            m = cv2.resize(gaussian_filter(m[0, 0].cpu().numpy(), sigma), (x1 - x0, y1 - y0))
            acc[y0:y1, x0:x1] += m
            cnt[y0:y1, x0:x1] += 1
        d = torch.cat(patch)
        img = d.max() if self.ext.kind == "patchcore" else d.topk(max(1, len(d) // 100)).values.mean()
        return acc / cnt, float(img)

    def golden(self, rgb):
        """The most similar good photo of the memory (golden-sample view, option 1)."""
        fs = [self.ext(rgb[y0:y1, x0:x1]) for x0, y0, x1, y1 in tiles(*rgb.shape[:2], self.grid)]
        q = F.normalize(torch.cat([f.reshape(-1, f.shape[-1]) for f in fs]).mean(0), dim=0)
        return self.paths[int((self.descs @ q).argmax())]

    def why(self, rgb, xy, k=3):
        """The k good patches closest to the patch at xy (option 2): [(good photo path, (x, y) centre), ...]."""
        H, W = rgb.shape[:2]
        (x0, y0, x1, y1), bank = next((t, b) for t, b in zip(tiles(H, W, self.grid), self.banks)
                                      if t[0] <= xy[0] < t[2] and t[1] <= xy[1] < t[3])
        f = self.ext(rgb[y0:y1, x0:x1])
        h, w = f.shape[:2]
        r, c = min(int((xy[1] - y0) / (y1 - y0) * h), h - 1), min(int((xy[0] - x0) / (x1 - x0) * w), w - 1)
        out = []
        for j in bank.nearest(f[r, c][None], k)[1][0].tolist():
            i, rr, cc = bank.where[j]
            out.append((self.paths[i], (int(x0 + (cc + 0.5) / w * (x1 - x0)), int(y0 + (rr + 0.5) / h * (y1 - y0)))))
        return out


def evaluate(det, product, test_good):
    """Every check photo and defect photo of the product, as the person would see it.
    Per photo: image score, flagged, highlighted (any pixel above the pixel threshold), share of the photo highlighted.
    Per defect region: touched (the map's highlight touches it, whether or not the photo is flagged: a diagnostic),
    caught (the photo is flagged AND a highlight touches it: what the person sees), share of the region covered.
    Returns (regions, photos, mean seconds per photo); the first photo is scored once untimed (GPU warm-up)."""
    regions, photos, secs = [], [], []
    items = [(p, None) for p in test_good]
    items += [(path, regs) for _, path, regs in run.cases(run.DATA, {"skipped": 0}, products={product})]
    det.score(run.rgb_of(items[0][0]))  # warm-up, not timed
    for path, regs in items:
        rgb = run.rgb_of(path)
        t0 = time.perf_counter()
        smap, s = det.score(rgb)
        secs.append(time.perf_counter() - t0)
        hl, flagged = smap > det.pix_thr, s > det.img_thr
        photo = ("defect/" if regs is not None else "good/") + Path(path).stem
        photos.append(dict(product=product, photo=photo, defect=regs is not None, score=s, flagged=flagged,
                           highlighted=bool(hl.any()), hl_share=float(hl.mean())))
        for r, (name, gt) in enumerate(regs or []):
            touched = bool((hl & gt).any())
            regions.append(dict(product=product, photo=photo, region=r, defect=name, weak=name == PRODUCTS.get(product),
                                touched=touched, caught=flagged and touched, covered=float((hl & gt).sum() / gt.sum()),
                                side=float(np.sqrt(gt.sum()))))
    return regions, photos, float(np.mean(secs))


def summarize(R, P, T, path=HERE / "results.md"):
    """results.md and three CSVs (written next to it) from the per-region, per-photo and timing tables, with plain
    meanings. Returns the results.md path."""
    for name, df in (("regions", R), ("photos", P), ("timing", T)):
        df.to_csv(path.parent / f"{name}.csv", index=False)
    pct = lambda k, n: "{:.0f}% [{:.0f}, {:.0f}]".format(100 * k / n, *(100 * v for v in wilson(k, n))) if n else "n/a"
    rows = []
    groups = [(k, g) for k, g in P.groupby(["product", "variant"], sort=False)]
    groups += [(("all", v), g) for v, g in P.groupby("variant", sort=False)]
    for (product, variant), g in groups:
        pick = (R.variant == variant) if product == "all" else (R["product"] == product) & (R.variant == variant)
        r, t = R[pick], T[(T.variant == variant) & ((T["product"] == product) | (product == "all"))]
        good, bad, weak = g[~g.defect], g[g.defect], R[pick & R.weak]
        key = lambda df: df["product"] + "/" + df.photo  # photo names repeat across products ("defect/000")
        bad_ok = key(bad).map(r.assign(k=key(r)).groupby("k").caught.any()).fillna(False).astype(bool)
        rows.append([product, variant, f"{auroc(bad.score, good.score):.3f}" if product != "all" else "per product",
                     pct(good.flagged.sum(), len(good)), pct(bad.flagged.sum(), len(bad)),
                     pct(r.caught.sum(), len(r)), pct(weak.caught.sum(), len(weak)), f"{100 * r.touched.mean():.0f}%",
                     f"{100 * r[r.caught].covered.median():.0f}%" if r.caught.any() else "n/a",
                     f"{100 * g[g.flagged].hl_share.mean():.2f}%" if g.flagged.any() else "n/a",
                     int((g.flagged & ~g.highlighted).sum()),
                     f"{50 * (bad_ok.mean() + (~good.flagged).mean()):.0f}%", f"{t.s_per_photo.mean():.2f}"])
    lines = ["# Layer 2 look: results", "",
             "Generated by `look2.summarize` (notebook step 3). A look on three products, not the decision. "
             "What the person sees: a photo is flagged when its score passes the image threshold (false-alarm budget "
             "5 per 100 good photos, set on 50 good photos); only flagged photos show highlights (pixel threshold: "
             "mean + 3 standard deviations on the same 50 good photos). Checked on 50 other good photos and all defect "
             "photos of each product. [ ] = 95% range (Wilson): with 50 good photos a 5% rate can show as 0% or 10% "
             "by chance.", "",
             run.md_table(["Product", "Variant", "Image AUROC", "Good photos flagged", "Defect photos flagged",
                           "Defects caught", "Weak type caught", "Map touches defect", "Median covered (caught)",
                           "Highlighted area (flagged photos)", "Flagged, nothing highlighted",
                           "Photos handled correctly (balanced)", "s per photo"], rows), "",
             "- **Image AUROC:** chance that a random defect photo scores above a random good photo (1 = perfect, "
             "0.5 = guessing); threshold-free. Ballpark only against the papers (our memory is 200 good photos, the "
             "official split uses more, and our check set is 50 good photos); not pooled across products (scores "
             "aren't on one scale).",
             "- **Good photos flagged:** false alarms; the budget promised about 5%.",
             "- **Defect photos flagged:** share of defect photos the person is told about.",
             "- **Defects caught:** the photo is flagged and a highlight touches the defect (lenient: touching counts, "
             "so read it with the covered share and the highlighted area). **Weak type caught:** the same for the "
             "type layer 1 struggles with on that product.",
             "- **Map touches defect:** the highlight touches the defect whether or not the photo is flagged; if this "
             "is much higher than caught, the image threshold is what misses.",
             "- **Median covered (caught):** how much of a caught defect the highlight covers.",
             "- **Highlighted area (flagged photos):** share of the photo highlighted; large means clutter.",
             "- **Flagged, nothing highlighted:** photos flagged but with no pixel above the pixel threshold; the "
             "person would be told about a defect without being shown where.",
             "- **Photos handled correctly (balanced):** average of \"defect photo: flagged and a defect caught\" and "
             "\"good photo: not flagged\" (balanced because there are twice as many defect photos), against the "
             "7-of-10 bar.",
             "- **s per photo:** data lab GPU, after a warm-up; relative only (the app runs on a CPU)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def selftest():
    assert tiles(800, 1000, 1) == [(0, 0, 1000, 800)]
    t = tiles(800, 1000, 2)
    cover = np.zeros((800, 1000), bool)
    for x0, y0, x1, y1 in t:
        cover[y0:y1, x0:x1] = True
    assert len(t) == 4 and cover.all()  # the four tiles cover the whole photo
    x = torch.cat([torch.zeros(50, 8), torch.ones(50, 8) * 10, torch.full((1, 8), -10.0)])
    sel = set(coreset(x, 3, proj=8).tolist())
    assert 100 in sel and len(sel) == 3  # the far-out point is kept
    assert auroc([2, 3, 4], [0, 1]) == 1.0 and auroc([0, 1], [2, 3]) == 0.0
    lo, hi = wilson(0, 50)
    assert lo == 0.0 and 0.06 < hi < 0.08  # 0 of 50 still allows up to ~7%
    lo, hi = wilson(25, 50)
    assert 0.36 < lo < 0.37 and 0.63 < hi < 0.64
    print("selftest ok")


if __name__ == "__main__":
    selftest()
