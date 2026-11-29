"""App test bench: COCO val2017 photos (licences that allow sharing) and generated odd files, run through the app's
own API, the same calls the page makes. What is measured and why: README.md next to this file.
  python testbench.py build                         # photos into data/testbench/ (about 25 MB)
  python testbench.py run A B C D E F [--url ...]   # the app must be running (README); writes results.md
"""
import argparse
import io
import json
import random
import statistics as st
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "layer1-head-to-head"))
import run as sim  # noqa: E402  the standard click protocol (deepest point, next click at the bigger mistake), iou

ANN = ROOT / "data" / "coco" / "annotations_trainval2017.zip"
OUT = ROOT / "data" / "testbench"
OPEN = {4, 5, 7, 8}  # COCO licence ids: CC BY, CC BY-SA, no known copyright restrictions, US government work
FIND_LABELS, LOOP_LABELS = ["dog", "car", "bicycle", "chair", "bottle"], ["cat", "dog"]
SMALL, LARGE = 32 ** 2, 96 ** 2  # COCO's size classes (area in px)
LOOP_AT, N_LOOP_TEST = (8, 16, 32), 10


def fill(polys, h, w):
    """Mask from [[x, y], ...] polygons, rasterised exactly like the app does (ai.fill)."""
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32) for p in polys if len(p) >= 3], 1)
    return m.astype(bool)


def size_of(area):
    return "small" if area < SMALL else "large" if area > LARGE else "medium"


# ---------- build ----------

def build(_args):
    d = json.loads(zipfile.ZipFile(ANN).read("annotations/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in d["categories"]}
    imgs = {i["id"]: i for i in d["images"] if i["license"] in OPEN}
    objs = {}
    for a in d["annotations"]:
        if a["image_id"] in imgs:
            objs.setdefault(a["image_id"], []).append(dict(
                label=names[a["category_id"]], crowd=a["iscrowd"], area=a["area"], bbox=a["bbox"],
                polys=None if a["iscrowd"] else [np.array(s).reshape(-1, 2).tolist() for s in a["segmentation"]]))
    ids, rng, used = sorted(imgs), random.Random(0), set()
    rng.shuffle(ids)
    entry = lambda i: dict(file=imgs[i]["file_name"], w=imgs[i]["width"], h=imgs[i]["height"],  # noqa: E731
                           licence=imgs[i]["license"], source=imgs[i]["flickr_url"], objects=objs.get(i, []))

    def with_labels(i, labels, most):
        """Photos with 1..most objects of these labels, at least one medium or large, no crowd region of them."""
        mine = [o for o in objs.get(i, []) if o["label"] in labels]
        return (i not in used and 0 < len(mine) <= most and not any(o["crowd"] for o in mine)
                and any(o["area"] >= SMALL for o in mine))

    loop = [i for i in ids if with_labels(i, LOOP_LABELS, 4)][:32 + N_LOOP_TEST]
    used.update(loop)
    find = []
    for lab in FIND_LABELS:  # each label in at least 4 photos, then any
        find += [i for i in ids if with_labels(i, FIND_LABELS, 8) and i not in find
                 and any(o["label"] == lab for o in objs[i])][:4]
    find += [i for i in ids if with_labels(i, FIND_LABELS, 8) and i not in find][:30 - len(find)]
    used.update(find)

    def clear(i):  # one obvious object for the odd files: one piece, 8-30% of the photo, filling its box
        im = imgs[i]
        return [o for o in objs.get(i, []) if not o["crowd"] and len(o["polys"]) == 1
                and 0.08 < o["area"] / (im["width"] * im["height"]) < 0.3 and o["area"] > 0.6 * o["bbox"][2] * o["bbox"][3]]
    odd = next(i for i in ids if i not in used and clear(i))
    used.add(odd)

    click, quota = [], dict(small=34, medium=34, large=34)
    for i in ids:
        if i in used:
            continue
        cand = [o for o in objs.get(i, []) if not o["crowd"] and o["area"] >= 100 and quota[size_of(o["area"])]]
        if cand:
            o = rng.choice(cand)
            quota[size_of(o["area"])] -= 1
            click.append(dict(entry(i), objects=[o]))
            used.add(i)
        if not any(quota.values()):
            break

    sets = dict(A=click, BC=[entry(i) for i in find], D=dict(train=[entry(i) for i in loop[:32]],
                test=[entry(i) for i in loop[32:]]), F=dict(entry(odd), objects=clear(odd)[:1]))
    (OUT / "photos").mkdir(parents=True, exist_ok=True)
    every = click + sets["BC"] + sets["D"]["train"] + sets["D"]["test"] + [sets["F"]]

    def fetch(e):
        p = OUT / "photos" / e["file"]
        if not p.exists():
            url = f"http://images.cocodataset.org/val2017/{e['file']}"
            p.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "testbench"}),
                                                 timeout=60).read())
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, every))
    for e in click:  # tags of the click set: thin, in pieces, colour contrast to the surroundings
        o, h, w = e["objects"][0], e["h"], e["w"]
        gt = fill(o["polys"], h, w)
        ys, xs = np.nonzero(gt)
        lab = cv2.cvtColor(np.array(Image.open(OUT / "photos" / e["file"]).convert("RGB")), cv2.COLOR_RGB2LAB).astype(float)
        o.update(size=size_of(o["area"]), pieces=len(o["polys"]) > 1, contrast=sim.contrast(lab, gt),
                 thin=bool(gt.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1)) < 0.35))
    sets["F"]["files"] = odd_files(sets["F"])
    (OUT / "sets.json").write_text(json.dumps(sets), "utf-8")
    print(f"photos: click {len(click)}, find+labels {len(sets['BC'])}, loop {len(loop)} "
          f"({len(sets['D']['train'])} to label, {len(sets['D']['test'])} unseen), odd files from {sets['F']['file']}; "
          f"{len(list((OUT / 'photos').iterdir()))} downloaded")


def odd_files(e):
    """Unusual files made from one photo: (upload name, file, expected 'ok' or 'skip', upright size, true mask file)."""
    folder = OUT / "odd"
    folder.mkdir(parents=True, exist_ok=True)
    raw = (OUT / "photos" / e["file"]).read_bytes()
    src = Image.open(io.BytesIO(raw)).convert("RGB")
    W, H = src.size
    gt = Image.fromarray(fill(e["objects"][0]["polys"], H, W).astype(np.uint8) * 255)
    out = []

    def add(name, data=None, im=None, fmt=None, expect="ok", mask=gt, **kw):
        if im is not None:
            b = io.BytesIO()
            im.save(b, fmt, **kw)
            data = b.getvalue()
        f = folder / f"{len(out):02d}{Path(name).suffix}"
        f.write_bytes(data)
        mf = None
        if expect == "ok":
            mf = folder / f"{len(out):02d}_mask.png"
            mask.save(mf)
        out.append(dict(name=name, file=f.name, expect=expect, size=list(mask.size), mask=mf and mf.name))

    add("plain.jpg", raw)
    for tag, turn in ((3, Image.Transpose.ROTATE_180), (6, Image.Transpose.ROTATE_90), (8, Image.Transpose.ROTATE_270)):
        ex = Image.Exif()
        ex[274] = tag  # stored turned; the tag says how to turn it upright, as phones do
        add(f"phone_rotated_{tag}.jpg", im=src.transpose(turn), fmt="JPEG", quality=95, exif=ex.tobytes())
        up = ImageOps.exif_transpose(Image.open(folder / out[-1]["file"]))
        assert up.size == (W, H) and np.abs(np.asarray(up, int) - np.asarray(src, int)).mean() < 8, tag
    add("greyscale.png", im=src.convert("L"), fmt="PNG")
    rgba = src.convert("RGBA")
    a = np.full((H, W), 255, np.uint8)
    a[:30], a[-30:], a[:, :30], a[:, -30:] = 0, 0, 0, 0
    rgba.putalpha(Image.fromarray(a))
    add("transparent_border.png", im=rgba, fmt="PNG")
    deep = Image.fromarray(np.asarray(src.convert("L"), np.uint16) * 257)  # 16-bit greyscale, full range
    add("16bit.png", im=deep, fmt="PNG")
    add("16bit.tif", im=deep, fmt="TIFF")
    add("cmyk.jpg", im=src.convert("CMYK"), fmt="JPEG", quality=95)
    add("palette.png", im=src.convert("P", palette=Image.Palette.ADAPTIVE, colors=256), fmt="PNG")
    add("photo.bmp", im=src, fmt="BMP")
    add("photo_8bit.tif", im=src, fmt="TIFF")
    for name, size in (("huge_8000.jpg", (8000, round(H * 8000 / W))), ("tiny_64.png", (64, round(H * 64 / W))),
                       ("panorama_4000x300.jpg", (4000, 300))):
        add(name, im=src.resize(size, Image.Resampling.BICUBIC), fmt="PNG" if name.endswith("png") else "JPEG",
            mask=gt.resize(size, Image.Resampling.NEAREST), **({} if name.endswith("png") else dict(quality=92)))
    add("PHOTO_CAPITALS.JPG", raw)
    add("café ü 写真.jpg", raw)
    add("same_name.jpg", raw)
    add("same_name.jpg", im=src.transpose(Image.Transpose.FLIP_LEFT_RIGHT), fmt="JPEG", quality=95,
        mask=gt.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    add("damaged.jpg", raw[: len(raw) // 2], expect="skip")
    add("photo.webp", im=src, fmt="WEBP", expect="skip")
    add("empty.jpg", b"", expect="skip")
    add("notes.png", b"this is a text file, not an image\n", expect="skip")
    return out


# ---------- talking to the app ----------

class Api:
    def __init__(self, url):
        self.url, self.http = url.rstrip("/") + "/api", requests.Session()

    def call(self, method, path, ok=(200,), **kw):
        try:
            r = self.http.request(method, self.url + path, timeout=1800, **kw)
        except requests.ConnectionError:  # uvicorn closes idle connections after 5 s; a reused one can be reset
            r = self.http.request(method, self.url + path, timeout=1800, **kw)
        if r.status_code not in ok:
            raise RuntimeError(f"{method} {path}: {r.status_code} {r.text[:300]}")
        return r

    def get(self, path):
        return self.call("GET", path).json()

    def post(self, path, body=None):
        return self.call("POST", path, json=body or {}).json()

    def project(self, name, labels):
        for p in self.get("/projects"):  # a rerun starts clean
            if p["name"] == name:
                raise SystemExit(f"project '{name}' exists: delete data/testbench/app_data/projects/{p['id']} first")
        return self.post("/projects", dict(name=name, types=labels))["id"]

    def upload(self, pid, files):
        """files: [(upload name, path)] -> (new image records in order, skipped names)."""
        r = self.call("POST", f"/projects/{pid}/images",
                      files=[("files", (n, Path(p).read_bytes())) for n, p in files]).json()
        new = len(files) - len(r["skipped"])
        return (r["images"][-new:] if new else []), r["skipped"]


def match(props, gts):
    """Detection-style matching: finds by score, each to the best unmatched true object of its label at IoU >= 0.5.
    props: [(label, mask, score)], gts: [(label, mask)] -> (matched true objects, right flag per find)."""
    taken, right = set(), [False] * len(props)
    for k in sorted(range(len(props)), key=lambda k: -props[k][2]):
        best, j = max(((sim.iou(props[k][1], g), j) for j, (lab, g) in enumerate(gts)
                       if j not in taken and lab == props[k][0]), default=(0, None))
        if best >= 0.5:
            taken.add(j)
            right[k] = True
    return taken, right


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "–"


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


# ---------- A: click and box ----------

def clicks(api, pid, iid, gt):
    """The standard simulated person, through the app: IoU and seconds after each click. Stops at 20 clicks, or at
    >= 90% once 5 clicks are done (so IoU after 1, 3 and 5 clicks is always measured)."""
    (xy, positive), ious, secs = (sim.deepest(gt)[0], 1), [], []
    while True:
        t0 = time.time()
        r = api.post(f"/projects/{pid}/images/{iid}/outline/click", dict(x=xy[0], y=xy[1], positive=bool(positive)))
        secs.append(time.time() - t0)
        m = fill(r["polygons"], *gt.shape)
        ious.append(sim.iou(m, gt))
        if len(ious) >= sim.MAX_CLICKS or (ious[-1] >= 0.9 and len(ious) >= 5) or not (m ^ gt).any():
            return ious + [ious[-1]] * (5 - len(ious)), secs  # a perfect outline before 5 clicks stays perfect
        xy, positive = sim.next_click(m, gt)


def box_iou(api, pid, iid, gt, box):
    r = api.post(f"/projects/{pid}/images/{iid}/outline/box", dict(x0=box[0], y0=box[1], x1=box[2], y1=box[3], replace=False))
    api.post(f"/projects/{pid}/images/{iid}/outline/reset")
    return sim.iou(fill(r["polygons"], *gt.shape), gt)


def run_A(api, sets):
    pid = api.project("Test A: click and box", ["object"])
    imgs, _ = api.upload(pid, [(e["file"], OUT / "photos" / e["file"]) for e in sets["A"]])
    rng, rows = random.Random(0), []
    for n, (e, im) in enumerate(zip(sets["A"], imgs), 1):
        o, iid = e["objects"][0], im["id"]
        gt = fill(o["polys"], e["h"], e["w"])
        api.post(f"/projects/{pid}/images/{iid}/open")
        time.sleep(2)  # a person looks at the photo first; the app reads it meanwhile
        ious, secs = clicks(api, pid, iid, gt)
        api.post(f"/projects/{pid}/images/{iid}/outline/reset")
        x, y, w, h = o["bbox"]
        exact = box_iou(api, pid, iid, gt, (x, y, x + w, y + h))
        j = [rng.uniform(-0.1, 0.1) * s for s in (w, h, w, h)]
        sloppy = box_iou(api, pid, iid, gt, (max(0, x + j[0]), max(0, y + j[1]),
                                             min(e["w"] - 1, x + w + j[2]), min(e["h"] - 1, y + h + j[3])))
        rows.append(dict(file=e["file"], label=o["label"], size=o["size"], thin=o["thin"], pieces=o["pieces"],
                         contrast=round(o["contrast"], 1), iou=[round(v, 4) for v in ious],
                         noc85=sim.noc(ious, 0.85), noc90=sim.noc(ious, 0.90), box=round(exact, 4),
                         sloppy=round(sloppy, 4), secs=[round(s, 3) for s in secs]))
        print(f"A {n}/{len(imgs)} {o['size']:6} {o['label']:14} 1 click {ious[0]:.2f}, 5 clicks {ious[4]:.2f}, "
              f"box {exact:.2f}", flush=True)
    return rows


def summary_A(rows):
    low = sorted(r["contrast"] for r in rows)[len(rows) // 4]
    groups = [("All", rows)] + [(s.capitalize(), [r for r in rows if r["size"] == s]) for s in ("small", "medium", "large")]
    groups += [("Thin", [r for r in rows if r["thin"]]), ("In pieces", [r for r in rows if r["pieces"]]),
               (f"Low contrast (under {low})", [r for r in rows if r["contrast"] < low]),
               ("None of these three", [r for r in rows if not r["thin"] and not r["pieces"] and r["contrast"] >= low])]
    m = lambda rs, f: f"{st.mean(f(r) for r in rs):.2f}" if rs else "–"  # noqa: E731
    out = [table(["Objects", "n", "IoU 1 click", "3 clicks", "5 clicks", "Median clicks to 85%", "Reach 85% in 20",
                  "Box IoU", "Sloppy box IoU"],
                 [[g, len(rs), m(rs, lambda r: r["iou"][0]), m(rs, lambda r: r["iou"][2]), m(rs, lambda r: r["iou"][4]),
                   st.median(r["noc85"] for r in rs) if rs else "–",
                   pct(sum(max(r["iou"]) >= 0.85 for r in rs), len(rs)), m(rs, lambda r: r["box"]),
                   m(rs, lambda r: r["sloppy"])] for g, rs in groups])]
    first, later = [r["secs"][0] for r in rows], [s for r in rows for s in r["secs"][1:]]
    out.append(f"\nSeconds per click (this laptop, CPU, the photo open for 2 s first): first click median "
               f"{st.median(first):.2f} (90% under {sorted(first)[int(0.9 * len(first))]:.2f}); later clicks median "
               f"{st.median(later):.2f} (90% under {sorted(later)[int(0.9 * len(later))]:.2f}).")
    return "\n".join(out)


# ---------- B and C: Find my labels, then label suggestion while saving ----------

def run_BC(api, sets):
    pid = api.project("Test B+C: find my labels and label suggestion", FIND_LABELS)
    imgs, _ = api.upload(pid, [(e["file"], OUT / "photos" / e["file"]) for e in sets["BC"]])
    finds, saves, seen = [], [], set()
    for n, (e, im) in enumerate(zip(sets["BC"], imgs), 1):
        iid, h, w = im["id"], e["h"], e["w"]
        api.post(f"/projects/{pid}/images/{iid}/open")
        time.sleep(4)  # open for 4 s before the press: after the first press the app finds ahead while it is open
        t0 = time.time()
        props = api.post(f"/projects/{pid}/images/{iid}/find")["proposals"]
        sec = time.time() - t0
        gts = [o for o in e["objects"] if o["label"] in FIND_LABELS]
        taken, right = match([(p["label"], fill(p["polygons"], h, w), p["score"]) for p in props],
                             [(o["label"], fill(o["polys"], h, w)) for o in gts])
        finds.append(dict(file=e["file"], seconds=round(sec, 2), finds=len(props), right=sum(right),
                          objects=[dict(label=o["label"], size=size_of(o["area"]), found=j in taken) for j, o in enumerate(gts)]))
        for o in sorted((o for o in gts if o["area"] >= SMALL), key=lambda o: -o["area"]):  # work order: biggest first
            s = api.post(f"/projects/{pid}/images/{iid}/suggest", dict(polygons=o["polys"]))
            top = s["ranked"][0]["type"] if s["ranked"] and s["ranked"][0]["score"] is not None else None
            a = api.post(f"/projects/{pid}/images/{iid}/annotations", dict(type=o["label"], polygons=o["polys"],
                         suggested=top, preselected=s["preselect"], mode="manual"))
            saves.append(dict(label=o["label"], first_of_label=o["label"] not in seen, anything_saved=bool(seen),
                              shown=top, preselected=s["preselect"], note=s["new_type"], replaced=bool(a.get("redrawn"))))
            seen.add(o["label"])
        api.post(f"/projects/{pid}/images/{iid}/done", dict(mode="test"))
        print(f"B {n}/{len(imgs)}: {len(props)} finds, {sum(right)} right, {len(taken)}/{len(gts)} objects found, "
              f"{sec:.1f} s", flush=True)
    return dict(finds=finds, saves=saves)


def summary_B(r):
    objs = [o for f in r["finds"] for o in f["objects"]]
    rows = [[g, pct(sum(o["found"] for o in os_), len(os_))] for g, os_ in
            [("All", objs), ("Medium and large", [o for o in objs if o["size"] != "small"]),
             ("Small", [o for o in objs if o["size"] == "small"])] + [(lab, [o for o in objs if o["label"] == lab]) for lab in FIND_LABELS]]
    nf, nr = sum(f["finds"] for f in r["finds"]), sum(f["right"] for f in r["finds"])
    secs = [f["seconds"] for f in r["finds"]]
    return (table(["True objects", "Found"], rows) + f"\n\nFinds right: {pct(nr, nf)}. Seconds per press: first "
            f"{secs[0]:.1f} (loads the model), then median {st.median(secs[1:]):.2f}, slowest {max(secs[1:]):.2f}.")


def summary_C(r):
    s = r["saves"]
    shown = [x for x in s if x["shown"]]
    pre = [x for x in s if x["preselected"]]
    first = [x for x in s if x["first_of_label"] and x["anything_saved"]]
    later = [x for x in s if not x["first_of_label"]]
    rows = [["Objects saved", len(s)], ["Suggestion shown, and right", pct(sum(x["shown"] == x["label"] for x in shown), len(shown))],
            ["Pre-selected, and right", pct(sum(x["preselected"] == x["label"] for x in pre), len(pre))],
            ["Pre-selected at all", pct(len(pre), len(s))],
            ["\"Maybe a new label?\" on a label's first object", pct(sum(x["note"] for x in first), len(first))],
            ["\"Maybe a new label?\" on later objects (false note)", pct(sum(x["note"] for x in later), len(later))]]
    if any(x["replaced"] for x in s):
        rows.append(["Saves that replaced an overlapping saved object (same-object rule)", sum(x["replaced"] for x in s)])
    return table(["", ""], rows)


# ---------- D: learning loop end to end ----------

def run_D(api, sets, title="Test D: learning loop (cats and dogs)", names=None):
    """names: label names to use instead of COCO's (D2): with COCO's own names Ultralytics starts the model from
    COCO's knowledge of those classes ("Remapped ... cls head rows from pretrained weights by class name")."""
    name = (names or {}).get
    pid = api.project(title, [name(l, l) for l in LOOP_LABELS])
    train, test = sets["D"]["train"], sets["D"]["test"]
    imgs, _ = api.upload(pid, [(e["file"], OUT / "photos" / e["file"]) for e in train + test])
    rounds = []
    for k, (e, im) in enumerate(zip(train, imgs), 1):
        for o in (o for o in e["objects"] if o["label"] in LOOP_LABELS):
            api.post(f"/projects/{pid}/images/{im['id']}/annotations",
                     dict(type=name(o["label"], o["label"]), polygons=o["polys"], mode="manual"))
        api.post(f"/projects/{pid}/images/{im['id']}/done", dict(mode="test"))
        if k not in LOOP_AT:
            continue
        before, t0 = (api.get(f"/projects/{pid}/loop").get("meta") or {}).get("trained"), time.time()
        api.post(f"/projects/{pid}/loop/train")
        while True:
            time.sleep(5)
            s = api.get(f"/projects/{pid}/loop")
            if str(s["status"]).startswith("failed"):
                raise RuntimeError(s["status"])
            if s["status"] == "ready" and (s["meta"] or {}).get("trained") != before:
                break
        minutes, per = (time.time() - t0) / 60, []
        for e2, im2 in zip(test, imgs[len(train):]):
            t1 = time.time()
            props = api.get(f"/projects/{pid}/images/{im2['id']}/proposals")["proposals"]
            gts = [(name(o["label"], o["label"]), fill(o["polys"], e2["h"], e2["w"])) for o in e2["objects"]
                   if o["label"] in LOOP_LABELS]
            taken, right = match([(p["label"], fill(p["polygons"], e2["h"], e2["w"]), p["score"]) for p in props], gts)
            per.append(dict(file=e2["file"], proposals=len(props), right=sum(right), found=len(taken), objects=len(gts),
                            seconds=round(time.time() - t1, 2)))
        rounds.append(dict(photos=k, minutes=round(minutes, 1), meta=s["meta"], test=per))
        print(f"D trained on {k} photos in {minutes:.1f} min: {sum(p['right'] for p in per)}/{sum(p['proposals'] for p in per)} "
              f"proposals right, {sum(p['found'] for p in per)}/{sum(p['objects'] for p in per)} objects found", flush=True)
    return dict(project=pid, rounds=rounds)


def summary_D(r):
    rows = []
    for x in r["rounds"]:
        t = x["test"]
        rows.append([x["photos"], x["meta"]["objects"], pct(sum(p["right"] for p in t), sum(p["proposals"] for p in t)),
                     pct(sum(p["found"] for p in t), sum(p["objects"] for p in t)), x["minutes"],
                     f"{x['meta']['map50']:.2f}" if x["meta"].get("map50") is not None else "–",
                     f"{st.median(p['seconds'] for p in t):.2f}"])
    return table(["Done photos", "Objects learned from", f"Proposals right ({N_LOOP_TEST} unseen photos)", "Objects found",
                  "Training minutes (incl. setup)", "mAP50 on its own held-out photos", "Seconds per photo for proposals"], rows)


# ---------- E: export round trip ----------

def run_E(api, sets):
    pid = next(p["id"] for p in api.get("/projects") if p["name"].startswith("Test D:"))
    truth = {e["file"]: e for e in sets["D"]["train"]}
    want = {f: [o for o in e["objects"] if o["label"] in LOOP_LABELS] for f, e in truth.items()}
    res = dict(objects_in=sum(map(len, want.values())))
    z = {fmt: zipfile.ZipFile(io.BytesIO(api.call("GET", f"/projects/{pid}/export?format={fmt}").content))
         for fmt in ("coco", "yolo-seg", "yolo-det")}
    stored = {}  # stored file stem -> original COCO file name
    ious, n_ann, n_img, split = [], 0, 0, {}
    for name in (n for n in z["coco"].namelist() if n.startswith("annotations/")):
        c = json.loads(z["coco"].read(name))
        cats = {k["id"]: k["name"] for k in c["categories"]}
        imgs = {i["id"]: i for i in c["images"]}
        split[name.split("_")[-1][:-5]] = len(imgs)
        n_img += len(imgs)
        for i in imgs.values():
            stored[Path(i["file_name"]).stem] = i["original_name"]
        for a in c["annotations"]:
            i = imgs[a["image_id"]]
            m = fill([np.array(p).reshape(-1, 2) for p in a["segmentation"]], i["height"], i["width"])
            ious.append(max((sim.iou(m, fill(o["polys"], i["height"], i["width"]))
                             for o in want[i["original_name"]] if o["label"] == cats[a["category_id"]]), default=0))
            n_ann += 1
    res.update(coco=dict(images=n_img, objects=n_ann, split=split, iou_min=min(ious), iou_median=st.median(ious)))
    for fmt in ("yolo-seg", "yolo-det"):
        names = [l.split(":", 1)[1].strip().strip('"') for l in z[fmt].read("data.yaml").decode().splitlines()
                 if l.startswith("  ")]
        vals, lines, images = [], 0, 0
        for n in (n for n in z[fmt].namelist() if n.startswith("labels/")):
            e = truth[stored[Path(n).stem]]
            images += 1
            for line in z[fmt].read(n).decode().split("\n"):
                if not line.strip():
                    continue
                lines += 1
                cls, *xy = line.split()
                xy = np.array(xy, float).reshape(-1, 2) * (e["w"], e["h"])
                cands = [o for o in want[e["file"]] if o["label"] == names[int(cls)]]
                if fmt == "yolo-seg":
                    m = fill([xy], e["h"], e["w"])
                    vals.append(max((sim.iou(m, fill(o["polys"], e["h"], e["w"])) for o in cands), default=0))
                else:
                    (cx, cy), (bw, bh) = xy
                    vals.append(max((box_overlap((cx - bw / 2, cy - bh / 2, bw, bh), o["bbox"]) for o in cands), default=0))
        res[fmt] = dict(images=images, lines=lines, iou_min=min(vals), iou_median=st.median(vals))
    with tempfile.TemporaryDirectory() as tmp:  # does Ultralytics accept the exported data.yaml, started from elsewhere?
        z["yolo-seg"].extractall(tmp)
        try:
            from ultralytics.data.utils import check_det_dataset
            info = check_det_dataset(str(Path(tmp) / "data.yaml"))
            inside = str(Path(info["train"]).resolve()).startswith(str(Path(tmp).resolve()))
            res["ultralytics"] = (f"accepted: {info['nc']} labels, train folder "
                                  + ("inside the export" if inside else f"outside the export: {info['train']}"))
        except Exception as ex:  # the message is the result
            res["ultralytics"] = f"refused: {type(ex).__name__}: {str(ex).splitlines()[0][:200]}"
    return res


def box_overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw, ih = max(0, min(ax + aw, bx + bw) - max(ax, bx)), max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / (aw * ah + bw * bh - iw * ih)


def summary_E(r):
    c = r["coco"]
    rows = [["COCO", f"{c['images']} (split {c['split']})", f"{c['objects']} of {r['objects_in']}",
             f"{c['iou_min']:.3f} / {c['iou_median']:.3f}"]]
    rows += [[f, r[f]["images"], f"{r[f]['lines']} lines of {r['objects_in']} objects", f"{r[f]['iou_min']:.3f} / {r[f]['iou_median']:.3f}"]
             for f in ("yolo-seg", "yolo-det")]
    return (table(["Export", "Images", "Objects", "IoU with what went in, lowest / median"], rows)
            + f"\n\nUltralytics' own dataset check on the unzipped YOLO export, started from another folder: {r['ultralytics']}.")


# ---------- F: odd files ----------

def run_F(api, sets):
    e = sets["F"]
    pid = api.project("Test F: odd files", ["thing"])
    files = e["files"]
    imgs, skipped = api.upload(pid, [(f["name"], OUT / "odd" / f["file"]) for f in files])
    left, it, rows = list(skipped), iter(imgs), []
    for f in files:
        row = dict(name=f["name"], expect=f["expect"])
        if f["name"] in left:
            left.remove(f["name"])
            rows.append(dict(row, got="skipped"))
            continue
        im = next(it)
        gt = np.array(Image.open(OUT / "odd" / f["mask"])) > 0 if f["mask"] else None
        row.update(got="accepted", id=im["id"], mask=f["mask"], stored=[im["width"], im["height"]],
                   size_ok=[im["width"], im["height"]] == f["size"])
        row["path"] = str(OUT / "app_data" / "projects" / pid / "images" / im["file"])
        if gt is not None and row["size_ok"]:  # probe: the object's box (a stable prompt; a click can pick a part)
            api.post(f"/projects/{pid}/images/{im['id']}/open")
            time.sleep(2)
            ys, xs = np.nonzero(gt)
            t0 = time.time()
            c = api.post(f"/projects/{pid}/images/{im['id']}/outline/box",
                         dict(x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()), y1=int(ys.max())))
            row.update(box_s=round(time.time() - t0, 2), box_iou=round(sim.iou(fill(c["polygons"], *gt.shape), gt), 3))
            api.post(f"/projects/{pid}/images/{im['id']}/annotations", dict(type="thing", mode="ai"))
        rows.append(row)
    z = zipfile.ZipFile(io.BytesIO(api.call("GET", f"/projects/{pid}/export?format=coco").content))
    for name in (n for n in z.namelist() if n.startswith("annotations/")):
        c = json.loads(z.read(name))
        for a in c["annotations"]:
            i = next(i for i in c["images"] if i["id"] == a["image_id"])
            row = next(r for r in rows if r.get("id") == Path(i["file_name"]).stem)
            gt = np.array(Image.open(OUT / "odd" / row["mask"])) > 0
            pts = np.concatenate([np.array(p).reshape(-1, 2) for p in a["segmentation"]])
            row.update(export_iou=round(sim.iou(fill([np.array(p).reshape(-1, 2) for p in a["segmentation"]],
                                                     i["height"], i["width"]), gt), 3),
                       export_inside=bool((pts >= 0).all() and (pts[:, 0] <= i["width"]).all() and (pts[:, 1] <= i["height"]).all()))
            row.pop("mask")
    shrink = """(() => { const i = document.querySelector('.layer img'); if (!i.naturalWidth) return [[0, 0], []];
        const w = 64, h = Math.max(1, Math.round(64 * i.naturalHeight / i.naturalWidth)), c = document.createElement('canvas');
        c.width = w; c.height = h; const x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(i, 0, 0, w, h);
        return [[i.naturalWidth, i.naturalHeight], Array.from(x.getImageData(0, 0, w, h).data)]; })()"""
    try:  # what the browser shows (the annotator page, Edge) against what the AI is given (the server's rgb())
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            b = pw.chromium.launch(channel="msedge")
            page = b.new_page(viewport={"width": 1400, "height": 800})
            for r in (r for r in rows if r.get("id")):
                page.goto(f"{api.url[:-4]}/#/p/{pid}/{r['id']}")
                page.wait_for_selector(".layer img", timeout=30000)
                page.wait_for_timeout(1500)
                r["browser"], px = page.evaluate(shrink)
                if px:  # mean difference per colour value (0-255) on the opaque pixels, both shrunk to 64 px wide
                    w = 64
                    h = len(px) // (4 * w)
                    seen = np.array(px).reshape(h, w, 4)
                    ai_in = np.asarray(Image.open(r["path"]).convert("RGB").resize((w, h), Image.Resampling.BOX), int)
                    r["pixel_diff"] = round(float(np.abs(seen[..., :3] - ai_in)[seen[..., 3] == 255].mean()), 1)
            b.close()
    except Exception as ex:  # reported, not fatal: the API checks stand on their own
        print("browser check failed:", ex)
    return rows


def summary_F(rows):
    first = next(r for r in rows if r["name"] == "plain.jpg")
    plain, out = first.get("box_iou"), []
    for r in rows:
        if r["got"] == "skipped":
            verdict = "as expected" if r["expect"] == "skip" else "**PROBLEM: skipped**"
            out.append([r["name"], "skipped (named)", "–", "–", "–", "–", "–", verdict])
            continue
        shown, diff = r.get("browser"), r.get("pixel_diff")
        problems = ([] if r["expect"] == "ok" else ["should be skipped"]) + ([] if r["size_ok"] else ["wrong size"])
        same = r["stored"] == first["stored"]  # resized copies (huge, tiny, panorama) differ by resolution alone
        problems += [f"box IoU {r['box_iou']:.2f} vs {plain:.2f} on the plain photo"] if same and r.get("box_iou") is not None and plain is not None and r["box_iou"] < plain - 0.05 else []
        problems += ["export outline differs"] if r.get("export_iou") is not None and r["export_iou"] < r["box_iou"] - 0.03 else []
        problems += ["export points outside the image"] if r.get("export_inside") is False else []
        problems += ["browser shows no image"] if shown is not None and shown[0] == 0 else []
        problems += ["browser size differs"] if shown and shown[0] and shown != r["stored"] else []
        problems += ["the AI is given different pixels than the person sees"] if diff is not None and diff > 15 else []
        out.append([r["name"], f"{r['stored'][0]}×{r['stored'][1]}", r.get("box_iou", "–"), r.get("box_s", "–"),
                    r.get("export_iou", "–"), f"{shown[0]}×{shown[1]}" if shown else "–", "–" if diff is None else diff,
                    "**PROBLEM: " + "; ".join(problems) + "**" if problems else "works"])
    return table(["File", "Stored as", "Box IoU", "Box s", "Export IoU", "Browser shows",
                  "Browser vs AI pixels (mean difference, 0–255)", "Verdict"], out)


# ---------- follow-up: the first-click mask for whole objects ----------

FIRST_RULES = ("score", "largest", "near", "best of 3")


def rules(_args):
    """Set A again, offline, through the app's own Outline (its whole-object path with zoom) and the same simulated
    clicks; only the choice among SAM's 3 first-click masks changes (README, follow-up)."""
    sys.path.insert(0, str(ROOT / "app" / "backend"))
    import ai
    sets, now, rows = json.loads((OUT / "sets.json").read_text("utf-8")), {}, []
    keep = ai.run.pick

    def pick(masks, scores, rule, gt=None):  # the Outline asks with rule "score"; the rule under test answers
        area = masks.reshape(len(masks), -1).sum(1)
        if now["rule"] == "largest":
            return int(np.argmax(area))
        if now["rule"] == "near":
            return int(np.argmax(np.where(scores >= scores.max() - 0.1, area, -1)))
        if now["rule"] == "best of 3":
            assert masks.shape[1:] == now["gt"].shape  # full-photo masks
            return int(np.argmax([sim.iou(m, now["gt"]) for m in masks]))
        return keep(masks, scores, rule)

    ai.run.pick, sam = pick, ai.model("sam")
    for n, e in enumerate(sets["A"], 1):
        o = e["objects"][0]
        gt = fill(o["polys"], e["h"], e["w"])
        view = ai.CachedView(sam, np.array(Image.open(OUT / "photos" / e["file"]).convert("RGB")))
        view.read_whole()
        row = dict(file=e["file"], size=o["size"])
        for rule in FIRST_RULES:
            now.update(rule=rule, gt=gt)
            out, (xy, positive), ious = ai.Outline(view, "whole"), (sim.deepest(gt)[0], 1), []
            while True:
                out.click(xy, bool(positive))
                m = fill(ai.polygons(out.final()), *gt.shape)  # what the app shows and saves
                ious.append(sim.iou(m, gt))
                if len(ious) >= sim.MAX_CLICKS or (ious[-1] >= 0.9 and len(ious) >= 5) or not (m ^ gt).any():
                    break
                xy, positive = sim.next_click(m, gt)
            ious += [ious[-1]] * (5 - len(ious))
            row[rule] = dict(iou=[round(v, 4) for v in ious], noc85=sim.noc(ious, 0.85))
        rows.append(row)
        print(f"rules {n}/{len(sets['A'])} {o['size']:6} " + "  ".join(f"{r} {row[r]['iou'][0]:.2f}" for r in FIRST_RULES),
              flush=True)
    (HERE / "results" / "rules.json").write_text(json.dumps(rows, indent=1), "utf-8")
    summarize()


def summary_rules(rows):
    out = []
    for g, rs in [("All", rows)] + [(s.capitalize(), [r for r in rows if r["size"] == s]) for s in ("small", "medium", "large")]:
        out.append([g, len(rs)] + [f"{st.mean(r[k]['iou'][0] for r in rs):.2f} / {st.mean(r[k]['iou'][4] for r in rs):.2f} / "
                                   f"{st.median(r[k]['noc85'] for r in rs):g}" for k in FIRST_RULES])
    return ("Each cell: IoU after 1 click / after 5 clicks / median clicks to 85%.\n\n"
            + table(["Objects", "n"] + list(FIRST_RULES), out))


# ---------- follow-up 2: the learning loop's cut-off ----------

def d2_folder():
    return next(p.parent for p in (OUT / "app_data" / "projects").glob("*/project.json")
                if json.loads(p.read_text("utf-8"))["name"].startswith("Test D2"))


def longer(_args):
    """D2's 32 images and split, the app's training code, 100 epochs instead of 30 (README, follow-up 3)."""
    sys.path.insert(0, str(ROOT / "app" / "backend"))
    import ai
    ai.LOOP_EPOCHS, out, t0 = 100, OUT / "longer100", time.time()
    best, map50 = ai.train_detector(d2_folder() / "loop" / "data" / "data.yaml", out,
                                    lambda e, n: e % 10 == 0 and print(f"epoch {e} of {n}, {(time.time() - t0) / 60:.1f} min", flush=True))
    print(f"trained in {(time.time() - t0) / 60:.1f} min, mAP50 on its held-out photos {map50}")
    loopconf(None, best, "longer100.md", f"100 epochs, trained in {(time.time() - t0) / 60:.1f} min on this laptop's CPU\n\n")


def fewest_points(polys, h, w, bar):
    """The fewest polygon points a perfect manual annotator needs for IoU >= bar with the true outline: the true
    outline simplified (Douglas-Peucker) as far as it allows, the best of 80 tolerances. A piece reduced below 3
    points is left out (it costs overlap instead). A lower bound for manual drawing: real hands place more."""
    gt = fill(polys, h, w)
    best = sum(len(p) for p in polys)
    for eps in np.geomspace(0.2, max(h, w) / 4, 80):
        simple = [s for p in polys if len(s := cv2.approxPolyDP(np.array(p, np.float32), eps, True)[:, 0]) >= 3]
        if simple and sim.iou(fill(simple, h, w), gt) >= bar:
            best = min(best, sum(len(s) for s in simple))
    return best


def counting(_args):
    """Effort without a stopwatch (README, follow-up 5): per set-A object, the fewest manual polygon points for 85% and
    90% overlap against the clicks the app needed (results/A.json; 20 when a bar was never reached)."""
    sets = json.loads((OUT / "sets.json").read_text("utf-8"))
    done = {r["file"]: r for r in json.loads((HERE / "results" / "A.json").read_text("utf-8"))}
    rows = []
    for e in sets["A"]:
        o, r = e["objects"][0], done[e["file"]]
        rows.append(dict(size=o["size"], v85=fewest_points(o["polys"], e["h"], e["w"], 0.85),
                         v90=fewest_points(o["polys"], e["h"], e["w"], 0.90), c85=r["noc85"], c90=r["noc90"],
                         reached85=max(r["iou"]) >= 0.85))
    (HERE / "results" / "counting.json").write_text(json.dumps(rows, indent=1), "utf-8")
    out = []
    for g, rs in [("All", rows)] + [(s.capitalize(), [r for r in rows if r["size"] == s]) for s in ("small", "medium", "large")]:
        mv, mc = st.mean(r["v85"] for r in rs), st.mean(r["c85"] for r in rs)
        reached = [r for r in rs if r["reached85"]]
        out.append([g, len(rs), f"{mv:.1f}", f"{st.median(r['v85'] for r in rs):g}", f"{mc:.1f}", f"{mv / mc:.1f}×",
                    f"{st.mean(r['v85'] for r in reached) / st.mean(r['c85'] for r in reached):.1f}× ({len(reached)})",
                    f"{st.mean(r['v90'] for r in rs):.1f} / {st.mean(r['c90'] for r in rs):.1f}"])
    text = table(["Objects", "n", "Manual points for 85%, mean", "median", "App clicks for 85%, mean (20 if never)",
                  "Fewer actions", "Fewer actions, objects the app got to 85% (n)", "For 90%: points / clicks"], out)
    (HERE / "results" / "counting.md").write_text(text + "\n", "utf-8")
    print(text)


def recipe_args(n_train, epochs=30, max_batch=4, min_updates=300, warmup_updates=100):
    """Small-data training settings (README, follow-up 4): an update after every batch (nbs = batch: Ultralytics
    otherwise adds up gradients to 64 images first), at least min_updates updates, AdamW at a fixed 5e-5 with a warm-up
    of about warmup_updates steps, the backbone frozen under 50 images."""
    batch = max(1, min(max_batch, n_train // 2))
    per_epoch = -(-n_train // batch)
    epochs = max(epochs, -(-min_updates // per_epoch))
    return dict(batch=batch, nbs=batch, epochs=epochs, optimizer="AdamW", lr0=5e-5, lrf=1.0, warmup_bias_lr=0.0,
                warmup_epochs=round(min(warmup_updates / per_epoch, epochs / 3), 2), freeze=10 if n_train < 50 else None,
                patience=epochs)


def recipe(_args):
    """D2's 32 images and split, the small-data settings instead of Ultralytics' automatic ones (README, follow-up 4)."""
    from ultralytics import YOLO
    sys.path.insert(0, str(ROOT / "app" / "backend"))
    import ai
    data = d2_folder() / "loop" / "data"
    n_train = len(list((data / "images" / "train").iterdir()))
    args, t0, out = recipe_args(n_train), time.time(), OUT / "recipe"
    print("settings:", args, flush=True)
    m = YOLO(str(ROOT / "weights" / ai.LOOP_MODEL))
    m.add_callback("on_fit_epoch_end", lambda tr: (tr.epoch + 1) % 5 == 0 and print(f"epoch {tr.epoch + 1} of {tr.epochs}, {(time.time() - t0) / 60:.1f} min", flush=True))
    m.train(data=str(data / "data.yaml"), imgsz=ai.LOOP_IMGSZ, workers=0, seed=0, device="cpu", project=str(out),
            name="run", exist_ok=True, plots=False, verbose=False, **args)
    minutes = (time.time() - t0) / 60
    loopconf(None, out / "run" / "weights" / "best.pt", "recipe.md",
             f"Small-data settings {args}, {n_train} training images, trained in {minutes:.1f} min on this laptop's CPU\n\n")


def loopconf(_args, weights=None, out="loopconf.md", head=""):
    """D2's 32-image model (or `weights`) on the 10 unseen photos with every confidence kept, scored at the app's
    cut-off and lower, with and without the label (README, follow-ups 2 and 3)."""
    from ultralytics import YOLO
    sets, d = json.loads((OUT / "sets.json").read_text("utf-8")), d2_folder()
    names = json.loads((d / "loop" / "meta.json").read_text("utf-8"))["names"]
    model = YOLO(str(weights or d / "loop" / "model.pt"))
    rename = {"cat": "feline", "dog": "canine"}
    found = []  # per photo: (label, mask, score) of every proposal, and the true objects
    for e in sets["D"]["test"]:
        r = model.predict(str(OUT / "photos" / e["file"]), conf=0.001, imgsz=640, verbose=False, device="cpu")[0]
        props = [] if r.masks is None else [(names[int(c)], fill([p], e["h"], e["w"]), float(s)) for c, p, s in
                                            zip(r.boxes.cls.tolist(), r.masks.xy, r.boxes.conf.tolist()) if len(p) >= 3]
        found.append((props, [(rename[o["label"]], fill(o["polys"], e["h"], e["w"])) for o in e["objects"]
                              if o["label"] in LOOP_LABELS]))
    rows = []
    for cut in (0.25, 0.1, 0.05, 0.01):
        n_prop = n_right = n_found = n_obj = n_any = 0
        for props, gts in found:
            kept = [p for p in props if p[2] >= cut]
            taken, right = match(kept, gts)
            anywhere, _ = match([("x", m, s) for _, m, s in kept], [("x", g) for _, g in gts])  # label ignored
            n_prop, n_right, n_found, n_obj = n_prop + len(kept), n_right + sum(right), n_found + len(taken), n_obj + len(gts)
            n_any += len(anywhere)
        rows.append([cut, pct(n_right, n_prop), pct(n_found, n_obj), pct(n_any, n_obj)])
    best = sorted((max((s for lab, m, s in props if lab == g and sim.iou(m, gm) >= 0.5), default=0) for props, gts in found
                   for g, gm in gts), reverse=True)
    text = (head + table(["Cut-off", "Proposals right", "Objects found", "Found, label ignored"], rows)
            + "\n\nHighest score of a correct proposal per true object: " + ", ".join(f"{s:.2f}" for s in best))
    (HERE / "results" / out).write_text(text + "\n", "utf-8")
    print(text)


# ---------- main ----------

RUNS = dict(A=(run_A, summary_A), BC=(run_BC, None), D=(run_D, summary_D),
            D2=(lambda api, sets: run_D(api, sets, "Test D2: learning loop, new label names",
                                        {"cat": "feline", "dog": "canine"}), summary_D),
            E=(run_E, summary_E), F=(run_F, summary_F), rules=(None, summary_rules))
TITLES = dict(A="A. Click and box", B="B. Find my labels", C="C. Label suggestion", D="D. Learning loop, end to end",
              D2="D2. Learning loop, labels COCO doesn't know (feline, canine)", E="E. Export round trip",
              F="F. Odd files", rules="Follow-up: which first-click mask for whole objects (set A, offline)")


def run(args):
    sets, api = json.loads((OUT / "sets.json").read_text("utf-8")), Api(args.url)
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    wanted = ["BC" if s in "BC" else s for s in args.sets]
    for key in dict.fromkeys(wanted):  # in order, once each
        t0 = time.time()
        out = RUNS[key][0](api, sets)
        (res / f"{key}.json").write_text(json.dumps(out, indent=1), "utf-8")
        print(f"{key} done in {(time.time() - t0) / 60:.1f} min")
    summarize()


def summarize():
    res, parts = HERE / "results", ["# App test bench: results\n", "What each set does and the predictions: README.md. "
                                    "Per object / photo / file: `results/*.json`.\n"]
    for key in RUNS:
        f = res / f"{key}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text("utf-8"))
        if key == "BC":
            parts += [f"## {TITLES['B']}\n", summary_B(r), "", f"## {TITLES['C']}\n", summary_C(r), ""]
        else:
            parts += [f"## {TITLES[key]}\n", RUNS[key][1](r), ""]
    (HERE / "results.md").write_text("\n".join(parts) + "\n", "utf-8")
    print("written:", HERE / "results.md")


def selftest():
    """The scoring, without the app: matching, box overlap, the mask round trip."""
    a = np.zeros((40, 40), bool)
    a[5:20, 5:20] = True
    b = np.zeros((40, 40), bool)
    b[22:35, 22:35] = True
    taken, right = match([("dog", a, 0.9), ("dog", a, 0.8), ("cat", b, 0.7)], [("dog", a), ("dog", b)])
    assert taken == {0} and right == [True, False, False], (taken, right)
    assert abs(box_overlap((0, 0, 10, 10), (5, 0, 10, 10)) - 1 / 3) < 1e-9
    sq = [[5, 5], [19, 5], [19, 19], [5, 19]]
    assert fill([sq], 40, 40).sum() == 225
    print("selftest ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("selftest")
    sub.add_parser("summarize")
    sub.add_parser("rules")
    sub.add_parser("loopconf")
    sub.add_parser("longer")
    sub.add_parser("recipe")
    sub.add_parser("counting")
    r = sub.add_parser("run")
    r.add_argument("sets", nargs="+", choices=list("ABCDEF") + ["D2"])
    r.add_argument("--url", default="http://127.0.0.1:8010")
    a = p.parse_args()
    {"build": build, "run": run, "rules": rules, "loopconf": loopconf, "longer": longer, "recipe": recipe, "counting": counting, "selftest": lambda _: selftest(),
     "summarize": lambda _: summarize()}[a.cmd](a)
