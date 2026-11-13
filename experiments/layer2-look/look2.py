"""Layer 2 look: what PatchCore and AnomalyDINO highlight on layer 1's weak cases, at normal resolution and tiled,
with a golden-sample view and "why flagged" examples. Data lab only (it needs good photos, fetched here).

Both methods are minimal versions of the published ones: a memory of good-photo patches, and a test patch's score is
its distance to the nearest remembered patch.
  PatchCore (Roth et al., CVPR 2022): WideResNet-50 layers 2+3, 3x3 local averaging, 1% greedy coreset, Euclidean
    distance, image score = highest patch score, map smoothed with a Gaussian (sigma 4).
  AnomalyDINO (Damm et al., WACV 2025): DINOv2 ViT-S/14 patch tokens at 448 px, cosine distance, full memory,
    image score = mean of the top 1% patch scores. (Its background masking and rotations are left out: option 4.)
Tiled = the tiled-ensemble idea (Rolih et al., CVPRW 2024): 2x2 overlapping tiles, one memory per tile position.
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
            m = cv2.resize(gaussian_filter(m[0, 0].cpu().numpy(), 4), (x1 - x0, y1 - y0))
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
    """Per defect region: caught (any highlighted pixel inside it); per photo: image score, flagged, highlighted.
    Returns (regions, photos) as lists of dicts, plus the mean seconds per photo."""
    regions, photos, secs = [], [], []
    items = [(p, None) for p in test_good]
    items += [(path, regs) for _, path, regs in run.cases(run.DATA, {"skipped": 0}, products={product})]
    for path, regs in items:
        rgb = run.rgb_of(path)
        t0 = time.perf_counter()
        smap, s = det.score(rgb)
        secs.append(time.perf_counter() - t0)
        hl = smap > det.pix_thr
        photos.append(dict(product=product, photo=Path(path).stem, defect=regs is not None, score=s,
                           flagged=s > det.img_thr, highlighted=bool(hl.any())))
        for r, (name, gt) in enumerate(regs or []):
            regions.append(dict(product=product, photo=Path(path).stem, region=r, defect=name,
                                weak=name == PRODUCTS[product], caught=bool((hl & gt).any()),
                                covered=float((hl & gt).sum() / gt.sum()), side=float(np.sqrt(gt.sum()))))
    return regions, photos, float(np.mean(secs))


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
    print("selftest ok")


if __name__ == "__main__":
    selftest()
