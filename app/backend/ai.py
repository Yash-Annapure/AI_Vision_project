"""The three AI layers, wrapped for the app. Each wraps the experiments' own code, so the app runs exactly what was
evaluated (experiments/*/README.md, decisions in docs/app_notes.md):
  layer 1 outline  SAM 2.1 tiny, zoomed onto small objects: 'whole objects' projects look at the whole photo first and
                   zoom (one window, at most 512 px) only around an object under 0.3% of the photo, keeping SAM's most
                   confident mask;
                   'small details' projects grow the window 256 -> 512 px -> whole photo around the first click and keep
                   the smallest of the 3 first-click masks (tuned on defects); a positive click outside the window cuts a new
                   window around mask + positive clicks (one mask); a dragged box sets the window and stays as a fence;
                   right after the first click the person can step to SAM's bigger / smaller candidates
  layer 2 pointer  optional, for inspection projects: PatchCore tiled, a memory of normal-image patches per project;
                   flag + glow + golden sample
  layer 3 type     DINOv2 on a zoomed crop, averaged inside the outline; the closest average of the saved labels;
                   a type is pre-selected only while its own suggestions have been right >= 70% (last 10, at least 5)
  found from names on request: Grounding DINO boxes for the project's label names, outlined by SAM
  learning loop    YOLO26n-seg trained on the project's done images proposes outlines with labels
"""
import re
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for d in ("layer1-head-to-head", "layer1-zoom", "layer2-look", "layer3-look", "proposals-look"):
    sys.path.insert(0, str(ROOT / "experiments" / d))
import look2  # noqa: E402
import look3  # noqa: E402
import proposals  # noqa: E402
import run  # noqa: E402
import zoom  # noqa: E402

# an NVIDIA GPU when PyTorch sees one (a CUDA build of torch and a driver: README), otherwise the CPU (slower, the same results)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else None
LOCK = threading.RLock()  # ponytail: one model call at a time (single-user app); a worker queue if many people share one server
PRESELECT_BAR, PRESELECT_LAST, PRESELECT_MIN = 0.70, 10, 5
# "maybe a new type?" below this closeness to the nearest type average: flags at most 5 in 100 suggestions of saved
# types (experiments/layer3-variants, flag.csv, all 10 products; on held-out products it caught 58% of new types)
NEW_TYPE_SIM = 0.659164
_models = {}


def model(name):
    """sam (SAM 2.1 tiny predictor), patchcore (WideResNet-50 features), dino (DINOv2 ViT-S/14 features); loaded once."""
    with LOCK:
        if name not in _models:
            _models[name] = run.load_model("sam2.1-tiny", DEVICE) if name == "sam" else look2.Extractor(name, DEVICE)
        return _models[name]


def polygons(mask):
    """Outer outlines of a mask as [[x, y], ...] lists (display and COCO export). Holes are not kept (COCO polygons
    can't express them; the exact mask is saved as a PNG). A sliver too thin for an outline gets its pixel rectangle,
    so no saved object exports without a shape."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        out.append(c[:, 0, :].tolist() if len(c) >= 3 else [[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return out


def fill(polys, H, W):
    """A mask from polygons (manual drawing)."""
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32) for p in polys if len(p) >= 3], 1)
    return m.astype(bool)


SPECK = 0.05  # ponytail: loose pieces under 5% of the biggest piece are specks; a per-project setting if real parts get lost


def clean(mask, keep=()):
    """Drop loose specks: separate pieces of the mask smaller than SPECK x its biggest piece, unless one of the
    person's positive clicks lies on them. Big separate parts (an object split by a pole) stay; a small one stays once
    clicked."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    area = stats[:, cv2.CC_STAT_AREA]
    ok = area >= SPECK * area[1:].max()
    for x, y in keep:
        ok[lab[y, x]] = True
    ok[0] = False  # background
    return ok[lab]


def stroke(shape, pts, r):
    """The pixels under an eraser stroke: a brush r px either side of the line through pts (one point: a dot)."""
    e = np.zeros(shape, np.uint8)
    for a, b in zip(pts, pts[1:] or pts):
        cv2.line(e, a, b, 1, 2 * r)
    return e.astype(bool)


# ---------- layer 1 ----------

class CachedView(zoom.View):
    """zoom.View that keeps SAM's reading (image encoding) of every window it has seen on this image, so going back to
    a window (undo, Bigger, the next object, the whole image read ahead when the image opened) costs no model pass.
    About 16 MB per window; at most CACHE windows are kept."""
    CACHE = 8

    def __init__(self, pred, rgb):
        super().__init__(pred, rgb)
        self.cache = {}
        self.found = {}  # (labels, tidy) -> Find my labels' result on this image (find)

    def look(self, win):
        """Make SAM's (shared) predictor hold this window's reading: kept from before, or read now (one pass). The
        predictor is checked, not assumed: another image's read-ahead may have used it in between."""
        p, mine = self.pred, self.cache.get(win)
        if win == self.win and mine is not None and p._features is mine[0]:
            return
        if mine is not None:
            p._features, p._orig_hw = mine[0], list(mine[1])
            p._is_image_set, p._is_batch, self.win = True, False, win
            return
        self.win = None  # zoom.View.look skips an unchanged window: force a fresh reading
        super().look(win)
        if len(self.cache) >= self.CACHE:
            self.cache.pop(next(iter(self.cache)))
        self.cache[win] = (p._features, list(p._orig_hw))

    def predict(self, *args, **kwargs):
        self.look(self.win)  # same check before every prediction
        return super().predict(*args, **kwargs)

    def read_whole(self):
        """Read the whole image ahead (when it opens): the growth cap's jump to the whole image then adds no wait."""
        with LOCK:
            win = self.win
            self.look((0, 0, self.W, self.H))
            if win is not None:
                self.look(win)  # back to the window the person was working in (cached: no pass)


FIRST = {"whole": "score", "small": "smallest"}  # project setting -> which of SAM's 3 first-click masks is kept
# zoom helps only objects under 0.3% of the photo (layer1-zoom README, "Small": a clear gain up to 0.3%, no measurable
# gain above it); whole-object projects zoom only then, since the whole-image mask tells the size first
ZOOM_BELOW = 0.003


class Outline:
    """One object being outlined on one image: clicks and an optional box, with undo. Right after the first click the
    person can step through SAM's 3 candidate masks (smaller / bigger): one click is ambiguous (a wheel, or the whole
    car?). The first mask is a project setting: 'whole' objects keep SAM's most confident mask (usually the whole
    object), 'small' details keep the smallest (tuned on tiny defects, layer1-zoom). Objects on an image share one view."""

    def __init__(self, view, detail="whole"):
        self.view, self.rule = view, FIRST.get(detail, "score")
        self.tidy = self.rule == "score"  # specks dropped for whole objects only: on defects it removed real pieces (layer1-extras)
        self.pts, self.lbl, self.box, self.mask, self.prev, self.history = [], [], None, None, None, []
        self.cands = None  # (masks, logits) of the first click, smallest first; None once refined
        self.erased = None  # pixels painted out with the eraser; they stay out through later clicks

    def _save(self):
        self.history.append((list(self.pts), list(self.lbl), self.box, self.mask, self.prev, self.view.win, self.cands,
                             self.erased))

    def final(self):
        """What is shown and saved: SAM's mask with its specks dropped (whole objects), minus exactly the erased pixels
        (like paint: a piece the eraser cuts off stays until erased too). SAM's own mask stays as it is, since the next
        click and Bigger / Smaller build on it."""
        if self.mask is None:
            return None
        m = clean(self.mask, [p for p, ok in zip(self.pts, self.lbl) if ok]) if self.tidy else self.mask
        return m & ~self.erased if self.erased is not None else m

    def erase(self, pts, r):
        """Paint out part of the outline: a brush stroke through pts, r px either side. Undo brings it back."""
        if self.mask is None:
            return
        self._save()
        s = stroke(self.mask.shape, pts, r)
        self.erased = s if self.erased is None else self.erased | s

    def _first(self, masks, lo, k=0):
        """Keep the 3 first-click candidates, smallest first; returns where mask k went."""
        order = np.argsort([m.sum() if m.any() else np.inf for m in masks])
        self.cands = (masks[order], lo[order])
        return int(np.flatnonzero(order == k)[0])

    def can(self):
        """Which steps are possible: (smaller, bigger)."""
        if self.cands is None:
            return False, False
        k = next(i for i, m in enumerate(self.cands[0]) if m is self.mask or np.array_equal(m, self.mask))
        whole = self.view.win == (0, 0, self.view.W, self.view.H)
        return k > 0, k < len(self.cands[0]) - 1 or not whole

    def click(self, xy, positive):
        if self.mask is None and not positive:
            raise ValueError("start with a positive click (left click on the object)")
        W, H = self.view.W, self.view.H
        with LOCK:
            self._save()
            self.pts.append(xy)
            self.lbl.append(int(positive))
            if self.mask is None and self.rule == "score":
                # first click, whole objects: the whole image (read when it opened); a zoomed window (layer1-zoom's box
                # rule, at most 512 px) only when the object is small enough for zoom to help. Measured on my 16 saved
                # everyday objects (2026-11-29): median first click 2.00 s -> 0.07 s, mean IoU 0.71 -> 0.81 (the old
                # growing window cut cars into parts: 0.59 -> 0.99)
                self.view.look((0, 0, W, H))
                masks, scores, lo = self.view.predict(self.pts, self.lbl)
                first = masks[run.pick(masks, scores, self.rule)]
                win = zoom.box_window(first, self.pts, W, H)
                if (first.sum() < ZOOM_BELOW * W * H and max(win[2] - win[0], win[3] - win[1]) <= 2 * zoom.SIDE_MIN
                        and win != (0, 0, W, H)):
                    self.view.look(win)
                    masks, scores, lo = self.view.predict(self.pts, self.lbl)
            elif self.mask is None:  # first click, small details: growing window (zoom v2 + growth cap), tuned on defects
                for side in (zoom.SIDE_MIN, 2 * zoom.SIDE_MIN, None):
                    self.view.look(zoom.square(xy[0], xy[1], side, W, H) if side else (0, 0, W, H))
                    masks, scores, lo = self.view.predict(self.pts, self.lbl)
                    if self.view.win == (0, 0, W, H) or zoom.has_margin(masks[run.pick(masks, scores, self.rule)], self.view.win, W, H):
                        break
            if self.mask is None:  # first click: keep the project's first mask, SAM's 3 candidates stay for Bigger / Smaller
                k = run.pick(masks, scores, self.rule)
                i = self._first(masks, lo, k)
                self.mask, self.prev = self.cands[0][i], self.cands[1][i:i + 1]
                return
            self.cands = None
            if not positive and not self.view.inside(xy):
                return  # a negative click outside the window touches nothing the model sees; kept for later windows
            if self.view.inside(xy):
                (masks, _, lo), k = self.view.predict(self.pts, self.lbl, self.prev, box=self.box), 0
            else:  # part of the object lies outside the window: a new window around mask + positive clicks
                self.view.look(zoom.box_window(self.mask, [p for p, ok in zip(self.pts, self.lbl) if ok], W, H))
                (masks, _, lo), k = self.view.predict(self.pts, self.lbl, multi=False, box=self.box), 0
            self.mask, self.prev = masks[k], lo[k:k + 1]

    def step(self, bigger):
        """The next bigger or smaller of SAM's first-click candidates. Bigger than the biggest in a zoomed window, or a
        candidate cut off by the window edge, means looking at the whole image (one more model pass)."""
        smaller_ok, bigger_ok = self.can()
        if not (bigger_ok if bigger else smaller_ok):
            return
        W, H = self.view.W, self.view.H
        with LOCK:
            self._save()
            masks, lo = self.cands
            k = next(i for i, m in enumerate(masks) if np.array_equal(m, self.mask)) + (1 if bigger else -1)
            whole = self.view.win == (0, 0, W, H)
            if bigger and not whole and (k == len(masks) or not zoom.has_margin(masks[k], self.view.win, W, H)):
                area = self.mask.sum()
                self.view.look((0, 0, W, H))
                m2, _, lo2 = self.view.predict(self.pts, self.lbl)
                self._first(m2, lo2)
                masks, lo = self.cands
                k = next((i for i, m in enumerate(masks) if m.sum() > 1.05 * area), len(masks) - 1)
            self.mask, self.prev = masks[k], lo[k:k + 1]

    def drag_box(self, box):
        """A box instead of the first click: it sets the window (1.4 x its longer side, at least 256 px, the whole photo
        above 512 px) and stays as a prompt for later clicks."""
        W, H = self.view.W, self.view.H
        side = max(int(zoom.RATIO * max(box[2] - box[0], box[3] - box[1])), zoom.SIDE_MIN)
        with LOCK:
            self._save()
            self.pts, self.lbl, self.box, self.cands, self.erased = [], [], tuple(box), None, None  # a redrawn box starts clean
            self.view.look(zoom.square((box[0] + box[2]) // 2, (box[1] + box[3]) // 2, side, W, H)
                           if side <= 2 * zoom.SIDE_MIN else (0, 0, W, H))
            masks, _, lo = self.view.predict([], [], multi=False, box=self.box)
            self.mask, self.prev = masks[0], lo[0:1]

    def undo(self):
        if self.history:
            self.pts, self.lbl, self.box, self.mask, self.prev, win, self.cands, self.erased = self.history.pop()
            if win is not None:
                with LOCK:
                    self.view.look(win)


# ---------- layer 2 ----------

def build_pointer(good_paths):
    """PatchCore tiled from a product's good photos: 4 of 5 for the memory, every 5th for the thresholds (pixel: mean +
    3 SD; image: false-alarm budget 5 per 100). Uses its own feature model, so outlining isn't blocked meanwhile."""
    good = sorted(good_paths)
    det = look2.Detector(look2.Extractor("patchcore", DEVICE), 2, [p for i, p in enumerate(good) if i % 5],
                         good[::5])
    det.paths = [Path(p).name for p in det.paths]  # names, so the project folder can move
    det.ext = None
    return det


def save_pointer(det, path):
    ext, det.ext = det.ext, None
    torch.save(det, path)
    det.ext = ext


def load_pointer(path):
    det = torch.load(path, weights_only=False)  # our own file, written by save_pointer
    det.ext = model("patchcore")
    return det


def point(det, rgb):
    """What the person sees: flagged or not, the glow (pixels above the pixel threshold, only on a flagged photo), the
    image score and the most similar good photo."""
    with LOCK:
        smap, score = det.score(rgb)
        golden = det.golden(rgb)
    flagged = score > det.img_thr
    glow = (smap > det.pix_thr) & flagged
    return dict(flagged=bool(flagged), score=float(score), glow=glow, golden=golden)


# ---------- layer 3 ----------

def embed(rgb, mask):
    """DINOv2 features of the zoomed crop around the outline, averaged inside it (unit length)."""
    x0, y0, x1, y1 = look3.crop_box(mask, *rgb.shape[:2])
    with LOCK:
        grid = model("dino")(rgb[y0:y1, x0:x1])
    return look3.pool(grid, mask[y0:y1, x0:x1]).numpy()


def suggest(emb, types, saved, history, new_type_sim=None):
    """The type list sorted by closeness to each type's average of saved examples (types without one at the end, in
    the project's order); the type to pre-select or None; the top type's track record (right, of: its last
    suggestions, how often the person kept it); and whether the defect looks like a new type (far from every type
    average: then nothing is pre-selected). saved: [(type, embedding)]; history: [(suggested, saved type)]."""
    sums = {}
    for t, e in saved:
        sums[t] = sums.get(t, 0) + e
    score = {t: float(emb @ (s / np.linalg.norm(s))) for t, s in sums.items()}
    ranked = sorted(types, key=lambda t: (t not in score, -score.get(t, 0), types.index(t)))
    top = ranked[0] if ranked and ranked[0] in score else None
    recent = [saved_t == sug for sug, saved_t in history if sug == top][-PRESELECT_LAST:]
    new_type = top is not None and new_type_sim is not None and score[top] < new_type_sim
    pre = top if not new_type and len(recent) >= PRESELECT_MIN and np.mean(recent) >= PRESELECT_BAR else None
    return [dict(type=t, score=score.get(t)) for t in ranked], pre, dict(right=int(sum(recent)), of=len(recent)), new_type


# ---------- found from label names ----------

FIND_CHUNK = 20  # ponytail: label names per Grounding DINO pass (its prompt holds 256 tokens); one pass per 20 labels


def to_label(word, labels):
    """Grounding DINO returns words from the prompt, not label names: the label it names exactly, otherwise the only
    label containing those words; None when several do ("candle" in several candle defect names)."""
    w = word.lower().strip()
    hits = [t for t in labels if t.lower() == w] or [t for t in labels if w and w in t.lower()]
    return hits[0] if len(hits) == 1 else None


FIND_LOCK = threading.Lock()  # the detector has its own lock: a click while Find runs (ahead) shares the CPU, not the wait


def find(view, labels, tidy=True):
    """Objects found from the project's label names (experiments/proposals-look): Grounding DINO boxes (never upscaled:
    small photos ran at 3.3x the work), all turned into outlines by one SAM call with the boxes as prompts on the
    whole-image reading (already read ahead when the image opened); specks dropped if tidy (whole objects). The result
    stays on the view, so a press after the run ahead on open (main.open_image), or a second press, costs nothing.
    Grounding DINO loads on first use only. [(label, mask, score)]"""
    key = (tuple(labels), tidy)
    with FIND_LOCK:  # a press during the run ahead waits for it, then takes its result
        if key in view.found:
            return view.found[key]
        if "names" not in _models:
            _models["names"] = proposals.Proposer(DEVICE, native=True)  # about 0.7 GB, downloaded on first use
        boxes = [b for i in range(0, len(labels), FIND_CHUNK) for b in _models["names"](view.rgb, labels[i:i + FIND_CHUNK])]
        out = outline_boxes(view, [(t, b, s) for w, b, s in boxes if (t := to_label(w, labels)) is not None], tidy)
        view.found[key] = out
    return out


def outline_boxes(view, keep, tidy):
    """[(label, box, score)] -> [(label, mask, score)]: one SAM call with every box as a prompt, on the whole-image
    reading (already read ahead when the image opened); specks dropped if tidy (whole objects)."""
    if not keep:
        return []
    bx = np.array([[round(v) for v in b] for _, b, _ in keep], np.float32)
    bx[:, 0::2], bx[:, 1::2] = bx[:, 0::2].clip(0, view.W), bx[:, 1::2].clip(0, view.H)
    with LOCK:
        win = view.win
        view.look((0, 0, view.W, view.H))
        masks, _, _ = view.pred.predict(box=bx, multimask_output=False)  # one decoder call for every box
        if win is not None:
            view.look(win)  # back to the window of an outline in progress (cached: no pass)
    masks = masks.reshape(len(keep), view.H, view.W) > 0
    return [(t, clean(m) if tidy else m, s) for (t, _, s), m in zip(keep, masks)]


# ---------- found without names: any object the detector knows ----------

EVERYTHING = "yoloe-26s-seg-pf.pt"  # YOLOE-26s prompt-free (Ultralytics, AGPL-3.0): 4,585 built-in names, 38 MB
# street things the object lists below name differently or not at all (the person asked for poles and trees)
EXTRA_THINGS = {"pole", "license plate", "fire hydrant", "hydrant", "tree", "building", "fence", "street sign"}


def plain(name):
    return re.sub(r"\s+", " ", re.sub(r"\(.*?\)|[_/]", " ", name.lower())).strip()


def things():
    """The detector's names that are real objects: names that are also a class in LVIS, Objects365, Open Images or
    COCO (their class lists ship with Ultralytics), plus EXTRA_THINGS. Its other names are words like "remove",
    "magic", "sky" or "parking lot", which it often scores higher than real objects, so a confidence cut can't drop
    them (look on 13 street photos, 2026-11-29: "remove" at 0.95, a bicycle at 0.37); about 1,030 of 4,585 remain."""
    import ultralytics
    import yaml
    cfg, names = Path(ultralytics.__file__).parent / "cfg" / "datasets", set(EXTRA_THINGS)
    for f in ("lvis.yaml", "Objects365.yaml", "open-images-v7.yaml", "coco.yaml"):
        names |= {plain(n) for n in yaml.safe_load((cfg / f).read_text("utf-8"))["names"].values()}
    return names


def find_everything(view, tidy=True, conf=0.25, same=0.7):
    """Objects of any kind the detector knows, each named (lower case) and outlined by SAM: YOLOE prompt-free, its
    names cut to real objects (things()), one per object (when boxes overlap by more than `same`, the more confident
    name stays: it says "car", "SUV" and "sports car" for one car). Loads on first use; kept on the view like find().
    [(name, mask, score)]"""
    key = ("*everything*", tidy)
    with FIND_LOCK:
        if key in view.found:
            return view.found[key]
        if "everything" not in _models:
            from ultralytics import YOLOE
            run.WEIGHTS.mkdir(exist_ok=True)
            _models["everything"] = (YOLOE(str(run.WEIGHTS / EVERYTHING)), things())  # downloads 38 MB once
        det, ok = _models["everything"]
        r = det.predict(np.ascontiguousarray(view.rgb[:, :, ::-1]), conf=conf, imgsz=640, verbose=False,
                        device=0 if DEVICE == "cuda" else "cpu")[0]  # Ultralytics takes arrays as BGR
        keep = []
        for c, b, s in sorted(zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()), key=lambda x: -x[2]):
            name = plain(r.names[int(c)])
            if name in ok and all(box_iou(b, k[1]) <= same for k in keep):
                keep.append((name, b, s))
        out = outline_boxes(view, keep, tidy)
        view.found[key] = out
    return out


def box_iou(a, b):
    iw, ih = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / union if union else 0.0


# ---------- learning loop ----------

LOOP_MODEL, LOOP_EPOCHS, LOOP_IMGSZ, LOOP_CONF = "yolo26n-seg.pt", 30, 640, 0.25


LOOP_MIN_UPDATES, LOOP_WARMUP_UPDATES = 300, 100  # the test sets both to 0 for a short run


def loop_args(n_train, epochs=None, min_updates=None, warmup_updates=None):
    """Training settings for a few dozen images (app-testbench, follow-up 4). Ultralytics' own adds up gradients until
    it has seen 64 images before each update and picks AdamW at about 1.7e-3: on 26 images that was about 15 updates in
    30 epochs, and a label new to the model was found 3 times in 17. Here: an update after every batch, at least 300
    updates (more epochs for small sets), AdamW at a fixed 5e-5 with about 100 warm-up steps, the backbone frozen under
    50 images: 11 of 17 found, 61% of proposals right. (Idea from another team's project for the same course,
    re-measured here.)"""
    epochs = LOOP_EPOCHS if epochs is None else epochs
    min_updates = LOOP_MIN_UPDATES if min_updates is None else min_updates
    warmup_updates = LOOP_WARMUP_UPDATES if warmup_updates is None else warmup_updates
    batch = max(1, min(16 if DEVICE == "cuda" else 4, n_train // 2))
    per_epoch = -(-n_train // batch)
    epochs = max(epochs, -(-min_updates // per_epoch))
    return dict(batch=batch, nbs=batch, epochs=epochs, optimizer="AdamW", lr0=5e-5, lrf=1.0, warmup_bias_lr=0.0,
                warmup_epochs=round(min(warmup_updates / per_epoch, epochs / 3), 2),
                freeze=10 if n_train < 50 else None, patience=epochs)


def train_detector(data_yaml, out_dir, on_epoch=None):
    """YOLO26n-seg (Ultralytics, AGPL-3.0; RF-DETR, Apache 2.0, would be the commercial swap) fine-tuned on the
    project's saved labels, starting from its COCO weights, with loop_args. Returns (best weights, mask mAP50 on the
    held-out images)."""
    from ultralytics import YOLO
    run.WEIGHTS.mkdir(exist_ok=True)
    m = YOLO(str(run.WEIGHTS / LOOP_MODEL))  # downloads the 6.4 MB starting weights once
    if on_epoch:
        m.add_callback("on_fit_epoch_end", lambda tr: on_epoch(tr.epoch + 1, tr.epochs))
    n_train = len(list((Path(data_yaml).parent / "images" / "train").iterdir()))
    m.train(data=str(data_yaml), imgsz=LOOP_IMGSZ, workers=0, seed=0, device=0 if DEVICE == "cuda" else "cpu",
            project=str(out_dir), name="run", exist_ok=True, plots=False, verbose=False, **loop_args(n_train))
    v = (m.trainer.metrics or {}).get("metrics/mAP50(M)")
    return Path(m.trainer.best), (None if v is None or v != v else float(v))  # None, not NaN: NaN isn't valid JSON


class Learned:
    """The project's trained detector: proposed outlines (label index, polygon points, confidence) for an image."""

    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))

    def __call__(self, path):
        r = self.model.predict(str(path), conf=LOOP_CONF, imgsz=LOOP_IMGSZ, verbose=False,
                               device=0 if DEVICE == "cuda" else "cpu")[0]
        if r.masks is None:
            return []
        return [(int(c), p.round().astype(int).tolist(), float(s))
                for c, p, s in zip(r.boxes.cls.tolist(), r.masks.xy, r.boxes.conf.tolist()) if len(p) >= 3]


def selftest():
    class Fake:  # stands in for SAM's predictor: set_image = one model pass
        def set_image(self, img):
            self._features, self._orig_hw, self._is_image_set = dict(shape=img.shape), [img.shape[:2]], True

    v = CachedView(Fake(), np.zeros((600, 800, 3), np.uint8))
    a, b = (0, 0, 256, 256), (100, 100, 612, 612)
    v.look(a), v.look(b), v.look(a)
    assert v.passes == 2 and v.pred._features["shape"][:2] == (256, 256)  # back to a: its reading, no new pass
    v.read_whole()
    assert v.passes == 3 and v.win == a and v.pred._features["shape"][:2] == (256, 256)  # whole read, then back
    v.look((0, 0, 800, 600))
    assert v.passes == 3  # the whole image was read ahead
    other = CachedView(v.pred, np.zeros((300, 400, 3), np.uint8))  # another image's read-ahead uses the predictor
    other.look((0, 0, 400, 300))
    v.look(v.win)
    assert v.pred._features["shape"][:2] == (600, 800) and v.passes == 3  # restored from the cache, no new pass

    m = np.zeros((50, 60), bool)
    m[10:20, 5:25] = True
    assert fill(polygons(m), 50, 60).sum() >= 0.9 * m.sum()
    m[:] = False
    m[30, 30:32] = True  # a 2 px sliver
    assert polygons(m) and len(polygons(m)[0]) == 4  # still exported with a shape
    m[:] = False
    m[5:25, 5:25], m[40, 50] = True, True  # a 400 px object and a 1 px speck
    assert clean(m).sum() == 400 and clean(m, [(50, 40)]).sum() == 401  # the speck goes; kept once clicked
    m[30:45, 5:20] = True  # a second big part (225 px), e.g. the object behind a pole: stays
    assert clean(m).sum() == 625
    assert stroke((50, 60), [(30, 30)], 3)[30, 27:34].all() and stroke((50, 60), [(0, 10), (59, 10)], 2)[10].all()
    e = lambda v: np.array(v, float) / np.linalg.norm(v)
    saved = [("a", e([1, 0])), ("b", e([0, 1]))]
    ranked, pre, rec, new = suggest(e([1, 0.1]), ["c", "b", "a"], saved, [])
    assert [r["type"] for r in ranked] == ["a", "b", "c"] and pre is None and rec == dict(right=0, of=0) and not new
    hist = [("a", "a")] * 4 + [("a", "b")]
    assert suggest(e([1, 0.1]), ["a", "b"], saved, hist)[1:3] == ("a", dict(right=4, of=5))  # 4 of 5 right (80%)
    assert suggest(e([1, 0.1]), ["a", "b"], saved, hist + [("a", "b")] * 2)[1] is None  # 4 of 7 (57%)
    assert suggest(e([1, 0.1]), ["a", "b"], saved, [("a", "a")] * 4)[1] is None  # only 4 suggestions so far
    _, pre, _, new = suggest(e([1, 1]), ["a", "b"], saved, hist, new_type_sim=0.9)  # 0.71 from both averages
    assert new and pre is None  # far from every type: flagged, never pre-selected
    labels = ["Person", "Person on horse", "Wax melted out of the candle", "Chunk of wax missing in the candle"]
    assert to_label("person", labels) == "Person"  # exact name wins over names containing it
    assert to_label("melted", labels) == labels[2] and to_label("candle", labels) is None  # one / several contain it
    print("selftest ok")


if __name__ == "__main__":
    selftest()
