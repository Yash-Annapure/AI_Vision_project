"""Hands-on look: objects proposed from label names. Grounding DINO (IDEA-Research, Apache 2.0, via Hugging Face
transformers) finds boxes for typed label names; SAM 2.1 tiny turns each box into an outline (the app's box tool).
Everyday photos (COCO val2017, with its ground truth) and VisA defect photos. A look, not a decision (README.md).
  python proposals.py    # self-test, no model or data needed
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer1-head-to-head"))
import run  # noqa: E402  data paths, VisA defect regions, SAM loading

COCO = run.ROOT / "data" / "coco"
COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG = "http://images.cocodataset.org/val2017/{}"
MODEL = "IDEA-Research/grounding-dino-tiny"
BOX_THR, TEXT_THR, HIT = 0.35, 0.25, 0.5  # Grounding DINO's usual thresholds; a box counts if IoU >= 0.5


def coco_val():
    """COCO val2017 instances (downloads the annotation zip once, keeps only the val file)."""
    f = COCO / "instances_val2017.json"
    if not f.exists():
        COCO.mkdir(parents=True, exist_ok=True)
        z = COCO / "annotations.zip"
        urllib.request.urlretrieve(COCO_ANN, z)
        with zipfile.ZipFile(z) as zz:
            f.write_bytes(zz.read("annotations/instances_val2017.json"))
        z.unlink()
    return json.loads(f.read_text())


def coco_pick(data, n=6, seed=0):
    """n val images with 2-4 labels and no crowd regions: [(path, [(label, box xyxy)])]; images downloaded once."""
    names = {c["id"]: c["name"] for c in data["categories"]}
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    ok = [i for i in data["images"] if 2 <= len({a["category_id"] for a in by.get(i["id"], [])}) <= 4
          and not any(a["iscrowd"] for a in by[i["id"]])]
    out = []
    for i in np.random.default_rng(seed).choice(ok, n, replace=False):
        p = COCO / "val2017" / i["file_name"]
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(COCO_IMG.format(i["file_name"]), p)
        out.append((p, [(names[a["category_id"]], (a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                                                   a["bbox"][1] + a["bbox"][3])) for a in by[i["id"]]]))
    return out


def visa_pick(products=("pcb4", "macaroni1", "capsules", "candle", "cashew", "chewinggum")):
    """The first defect photo of each product: [(path, [(label, box xyxy)], the product's label names)]."""
    out = []
    for p in products:
        _, path, regs = next(c for c in run.cases(run.DATA, {"skipped": 0}, products={p}) if c[2])
        gt = []
        for name, m in regs:
            ys, xs = np.nonzero(m)
            gt.append((name, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)))
        out.append((path, gt, [n for n in run.CLASSES[p] if n != "Other"]))
    return out


class Proposer:
    """Grounding DINO: boxes for label names. Labels go in lower case, joined by '. ' (the model's prompt format)."""

    def __init__(self, device, native=False):
        """native: never upscale (the app). The processor resizes every photo to a short side of 800 px, so a 588x404
        photo ran at 1200x800, 3.3x the work for the same boxes (app/find-speed study: 8.4 -> 2.5 s per press, the same
        objects found against people's labels). This experiment's own results were made without it."""
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(device).eval()
        self.device, self.native = device, native

    def __call__(self, rgb, labels):
        import torch
        from PIL import Image
        img = Image.fromarray(rgb)
        # at least 320 px: the detector picks its top 900 candidate regions, and a tiny photo (64 px) has fewer (crash)
        s = min(800, max(320, min(rgb.shape[:2]))) if self.native else 800
        inputs = self.proc(images=img, text=". ".join(l.lower() for l in labels) + ".", return_tensors="pt",
                           size={"shortest_edge": s, "longest_edge": round(1333 * s / 800)})
        with torch.inference_mode():
            out = self.model(**inputs.to(self.device))
        kw = dict(text_threshold=TEXT_THR, target_sizes=[img.size[::-1]])
        try:
            r = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=BOX_THR, **kw)[0]
        except TypeError:  # older transformers name it box_threshold
            r = self.proc.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=BOX_THR, **kw)[0]
        names = r.get("text_labels", r.get("labels"))
        return [(str(n), tuple(float(v) for v in b), float(s)) for n, b, s in zip(names, r["boxes"].tolist(),
                                                                                  r["scores"].tolist())]


def iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def same(label, said):
    """The model may return part of a long label name ("foreign" for "Foreign Particals on Candle") or more words."""
    a, b = label.lower().strip(), said.lower().strip()
    return bool(b) and (a in b or b in a)


def match(pred, gt):
    """One-to-one, as detection is usually scored: proposals in order of confidence, each claims the best still
    unclaimed ground-truth object of the same label with IoU >= HIT (a second box on the same object counts as
    wrong). Returns (found per ground-truth object, right per proposal)."""
    found, hit = [False] * len(gt), [False] * len(pred)
    for j in sorted(range(len(pred)), key=lambda j: -pred[j][2]):
        best = max((k for k, (n, b) in enumerate(gt) if not found[k] and same(n, pred[j][0])
                    and iou(b, pred[j][1]) >= HIT), key=lambda k: iou(gt[k][1], pred[j][1]), default=None)
        if best is not None:
            found[best] = hit[j] = True
    return found, hit


def selftest():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1 and iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    gt = [("cat", (0, 0, 10, 10)), ("remote", (50, 50, 60, 60))]
    found, hit = match([("cat", (1, 1, 10, 10), 0.9), ("couch", (0, 0, 100, 100), 0.5)], gt)
    assert found == [True, False] and hit == [True, False]
    dup = [("cat", (0, 0, 10, 10), 0.9), ("cat", (1, 0, 10, 10), 0.8)]  # two boxes on the same cat
    assert match(dup, gt) == ([True, False], [True, False])  # the second one doesn't count
    assert same("Foreign Particals on Candle", "foreign") and not same("cat", "")
    print("selftest ok")


if __name__ == "__main__":
    selftest()
