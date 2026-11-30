"""AI-assisted annotation platform: the API and the built React app in one process (docker compose up; README.md).

Any images, labels defined by the person per project. One project = one label set (layer 3's label averages are per
project; the optional inspection module, layer 2, keeps a memory of normal images per project). Everything is stored
as files under DATA_DIR/projects/<id>/: project.json (name, labels), images.json, annotations.json, images/, good/
(normal images for inspection), masks/ (one PNG per annotation), emb/ (layer 3 features per annotation), layer2.pt,
log.jsonl (every action, for the quality checks and the manual-vs-assisted comparison). Inside the code a label is
called a "type".
"""
import base64
import hashlib
import io
import json
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import zipfile
import zlib
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

import ai

DATA = Path(os.environ.get("DATA_DIR", ai.ROOT / "app_data")) / "projects"
DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MIN_GOOD, GLOW = 10, (255, 140, 0, 110)
FILES = threading.Lock()  # read-modify-write of the json files


@asynccontextmanager
async def lifespan(_app):
    print(f"AI runs on: {f'GPU ({ai.GPU_NAME})' if ai.GPU_NAME else 'CPU (no GPU visible to PyTorch: slower, same results)'}", flush=True)
    threading.Thread(target=lambda: [ai.model(n) for n in ("sam", "dino")], daemon=True).start()  # warm up
    for f in DATA.glob("*/annotations.json"):  # objects saved before numbers were permanent get theirs once, in list order
        anns = rjson(f, [])
        if any(not a.get("num") for a in anns):
            wjson(f, number(anns))
    yield


app = FastAPI(title="AI-assisted annotation", lifespan=lifespan)
current = {}  # the image being worked on: key, view (SAM's cached readings), outline, layer 3 features of its mask
last_poly = {}  # (project, image) -> (polygons as json, layer 3 features): a drawn polygon isn't embedded twice
pointers, status, glows = {}, {}, {}  # layer 2 per project, its build status, cached glows per (project, image)


# ---------- storage ----------

def pdir(pid):
    d = DATA / pid
    if not pid.isalnum() or not (d / "project.json").is_file():  # ids are hex: nothing like "../" reaches the disk
        raise HTTPException(404, "no such project")
    return d


def number(anns, held=()):
    """Give each saved object without one a number per image and label (car 1, car 2, ...): one more than the highest
    in use, counting held numbers (objects the last change's Undo could still bring back). A delete leaves a gap
    (nothing is renumbered); with every object of a label deleted, counting starts again at 1."""
    top = {}
    for img, t, n in [(a["image"], a["type"], a.get("num") or 0) for a in anns] + list(held):
        top[img, t] = max(top.get((img, t), 0), n)
    for a in anns:
        if not a.get("num"):
            top[a["image"], a["type"]] = a["num"] = top.get((a["image"], a["type"]), 0) + 1
    return anns


def held(pid):
    """(image, label, number) of the project's saved objects that Undo could still bring back: their numbers stay taken."""
    return [(a["image"], a["type"], a.get("num") or 0)
            for (p, _), changes in saved_undo.items() if p == pid for ch in changes for _, a, _, _ in ch]


def rjson(path, default):
    return json.loads(path.read_text("utf-8")) if path.exists() else default


def wjson(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj), "utf-8")
    tmp.replace(path)


def log(pid, **event):
    with FILES, open(DATA / pid / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(t=time.time(), **event)) + "\n")


def rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def store(filename, data, folder):
    """Save an uploaded image under a new id; returns (file name, width, height) or None if it isn't an image we can
    read (wrong type, or a damaged file: skipped instead of failing the whole upload). Photos with a rotation tag are
    turned upright first, so masks line up with what the person sees. TIFF (browsers can't show it) and 16-bit images
    are stored as 8-bit PNG, so the person and the AI see the same picture (app-testbench, odd files)."""
    ext = Path(filename or "").suffix.lower()
    if ext not in EXT:
        return None
    try:
        im, name = Image.open(io.BytesIO(data)), uuid.uuid4().hex[:10]
        im.load()  # decode now: a damaged file fails here, not later in the middle of annotating
    except Exception:  # PIL raises several kinds for bad files
        return None
    deep = im.mode in ("I", "F") or im.mode.startswith("I;16")
    if im.getexif().get(274, 1) == 1 and not deep and ext not in (".tif", ".tiff"):
        (folder / f"{name}{ext}").write_bytes(data)
        return f"{name}{ext}", *im.size
    im = ImageOps.exif_transpose(im)
    if deep:  # scaled to 8 bits the way browsers show it: PIL's own conversion turns everything above 255 white
        a = np.asarray(im, np.float64)
        im = Image.fromarray((a / 257 if a.max() > 255 else a).clip(0, 255).astype(np.uint8))
    im.convert("RGB").save(folder / f"{name}.png")
    return f"{name}.png", *im.size


def image(pid, iid):
    i = next((i for i in rjson(pdir(pid) / "images.json", []) if i["id"] == iid), None)
    if i is None:
        raise HTTPException(404, "no such image")
    return i, DATA / pid / "images" / i["file"]


def set_image(pid, iid, **fields):
    with FILES:
        imgs = rjson(DATA / pid / "images.json", [])
        for i in imgs:
            if i["id"] == iid:
                i.update(fields)
        wjson(DATA / pid / "images.json", imgs)


def queue(imgs):
    """Most suspicious photos first (layer 2's score), every 5th at random: ranking alone under-samples small, faint
    defects (option 5). Photos not scored yet keep their upload order, at the end."""
    pool = sorted((i for i in imgs if i.get("score") is not None), key=lambda i: -i["score"])
    rng, out = random.Random(0), []
    while pool:
        out.append(pool.pop(rng.randrange(len(pool)) if len(out) % 5 == 4 else 0))
    return out + [i for i in imgs if i.get("score") is None]


# ---------- projects and images ----------

class NewProject(BaseModel):
    name: str
    types: list[str] = []
    detail: str = "whole"  # what a first click outlines: "whole" objects or "small" details (ai.FIRST)


@app.get("/api/system")
def system():
    """Where the AI runs, for the page's top bar: an NVIDIA GPU when PyTorch sees one, otherwise the CPU."""
    return dict(device=ai.DEVICE, gpu=ai.GPU_NAME)


@app.get("/api/projects")
def projects():
    """The projects for the home page: counts for each card and the first 4 image ids for its cover."""
    DATA.mkdir(parents=True, exist_ok=True)
    out = []
    for d in sorted(DATA.iterdir()):
        if (d / "project.json").is_file():
            imgs = rjson(d / "images.json", [])
            out.append(dict(rjson(d / "project.json", {}), images=len(imgs), done=sum(bool(i.get("done")) for i in imgs),
                            annotations=len(rjson(d / "annotations.json", [])), thumbs=[i["id"] for i in imgs[:4]]))
    return out


@app.post("/api/projects")
def create(p: NewProject):
    pid = uuid.uuid4().hex[:8]
    for sub in ("images", "good", "masks", "emb"):
        (DATA / pid / sub).mkdir(parents=True)
    proj = dict(id=pid, name=p.name.strip() or "Untitled", types=list(dict.fromkeys(t.strip() for t in p.types if t.strip())),
                detail=p.detail if p.detail in ai.FIRST else "whole", created=time.time())
    wjson(DATA / pid / "project.json", proj)
    return proj


@app.post("/api/projects/{pid}/detail")
def set_detail(pid: str, body: dict):
    """Change what a first click outlines (whole objects / small details); applies to the next object outlined."""
    if body.get("detail") not in ai.FIRST:
        raise HTTPException(400, "detail must be 'whole' or 'small'")
    with FILES:
        proj = rjson(pdir(pid) / "project.json", {})
        proj["detail"] = body["detail"]
        wjson(DATA / pid / "project.json", proj)
    log(pid, event="detail", detail=body["detail"])
    return proj


@app.post("/api/projects/{pid}/instructions")
def set_instructions(pid: str, body: dict):
    """The project's labeling instructions (what counts as each label, unclear cases), shown while annotating."""
    with FILES:
        proj = rjson(pdir(pid) / "project.json", {})
        proj["instructions"] = str(body.get("text", ""))[:5000]
        wjson(DATA / pid / "project.json", proj)
    log(pid, event="instructions", chars=len(proj["instructions"]))
    return proj


SAMPLE = Path(__file__).resolve().parents[1] / "sample"  # app/sample: 5 street photos, CC BY 2.0 (CREDITS.md there)


@app.post("/api/projects/sample")
def sample_project():
    """A ready project to try the app on, like Figma's example files: 5 street photos from COCO, the labels car,
    bicycle, person and motorcycle, and short instructions."""
    proj = create(NewProject(name="Sample: street scenes", types=["car", "bicycle", "person", "motorcycle"], detail="whole"))
    set_instructions(proj["id"], dict(text="car: include the mirrors; skip cars less than half visible.\n"
                                           "person: the whole person, with what they hold.\n"
                                           "bicycle / motorcycle: the whole vehicle, wheels included, without the rider."))
    upload(proj["id"], [SimpleNamespace(filename=f.name, file=io.BytesIO(f.read_bytes())) for f in sorted(SAMPLE.glob("*.jpg"))])
    return project(proj["id"])


@app.post("/api/projects/{pid}/name")
def rename_project(pid: str, body: dict):
    name = str(body.get("name", "")).strip()
    if not name:
        raise HTTPException(400, "give the project a name")
    with FILES:
        proj = rjson(pdir(pid) / "project.json", {})
        proj["name"] = name[:200]
        wjson(DATA / pid / "project.json", proj)
    return proj


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    """Delete a project with everything in it (the page asks first, naming what goes). Refused while its detector
    trains or its inspection module builds: those hold its files. The folder is moved out first, so the project
    leaves the list at once even if a file below it can't be removed yet (leftovers stay in DATA_DIR/.deleted)."""
    d = pdir(pid)
    if str(loop_status.get(pid, "")).startswith(("training", "preparing")) or str(status.get(pid, "")).startswith("building"):
        raise HTTPException(409, "the project is training or building: delete it when that has finished")
    gone = DATA.parent / ".deleted" / f"{pid}-{uuid.uuid4().hex[:6]}"
    gone.parent.mkdir(parents=True, exist_ok=True)
    with VIEWS:
        if current.get("key", ("",))[0] == pid:
            current.clear()
    with FILES:
        try:
            d.replace(gone)
        except OSError:  # Windows: a file of it is open right now
            raise HTTPException(409, "a file of the project is in use: try again in a moment")
    shutil.rmtree(gone, ignore_errors=True)
    for m in (loops, loop_status, pointers, status):
        m.pop(pid, None)
    for m in (glows, saved_undo, last_poly):
        for k in [k for k in m if k[0] == pid]:
            m.pop(k)
    find_used.discard(pid)
    if (opened["last"] or ("",))[0] == pid:
        opened["last"] = None
    return dict(ok=True)


@app.get("/api/projects/{pid}")
def project(pid: str):
    d = pdir(pid)
    anns = rjson(d / "annotations.json", [])
    per = {}
    for a in anns:
        per[a["image"]] = per.get(a["image"], 0) + 1
    imgs = [dict(i, annotations=per.get(i["id"], 0)) for i in queue(rjson(d / "images.json", []))]
    l2 = status.get(pid) or ("ready" if (d / "layer2.pt").exists() else "off")
    counts = {}
    for a in anns:
        counts[a["type"]] = counts.get(a["type"], 0) + 1
    return dict(rjson(d / "project.json", {}), images=imgs, good=len(list((d / "good").iterdir())), layer2=l2,
                annotations=len(anns), label_counts=counts, test=test_of(pid))  # test: the latest timed test, if any


@app.post("/api/projects/{pid}/types")
def add_type(pid: str, body: dict):
    name = str(body.get("name", "")).strip()
    with FILES:
        proj = rjson(pdir(pid) / "project.json", {})
        if name and name not in proj["types"]:
            proj["types"].append(name)
            wjson(DATA / pid / "project.json", proj)
    return proj


@app.post("/api/projects/{pid}/types/rename")
def rename_type(pid: str, body: dict):
    """Rename a label everywhere (its annotations and layer 3's track record follow). Renaming to an existing label
    merges the two."""
    old, new = str(body.get("old", "")).strip(), str(body.get("new", "")).strip()
    d = pdir(pid)
    with FILES:
        proj = rjson(d / "project.json", {})
        if old not in proj["types"] or not new:
            raise HTTPException(400, "unknown label or empty new name")
        if new == old:  # nothing to do (a merge onto itself used to drop the label from the project)
            return proj
        merge = new in proj["types"]
        proj["types"] = [t for t in proj["types"] if t != old] if merge else [new if t == old else t for t in proj["types"]]
        anns = rjson(d / "annotations.json", [])
        for a in anns:
            if merge and a["type"] == old:
                a.pop("num", None)  # merged into another label: a free number of that label (car 1 can't be there twice)
            for k in ("type", "suggested", "preselected"):
                if a.get(k) == old:
                    a[k] = new
        wjson(d / "annotations.json", number(anns, held(pid)))
        wjson(d / "project.json", proj)
        meta = loop_meta(pid)
        if meta:  # the trained detector proposes the new name (accepting the old one would re-create it)
            meta["names"] = [new if t == old else t for t in meta["names"]]
            wjson(d / "loop" / "meta.json", meta)
    log(pid, event="rename_label", old=old, new=new)
    return proj


@app.delete("/api/projects/{pid}/types/{name:path}")  # a label may contain "/"
def delete_type(pid: str, name: str):
    """Delete a label nobody has used yet; a used label must be renamed or merged first, so no annotation is lost."""
    d = pdir(pid)
    with FILES:
        used = sum(a["type"] == name for a in rjson(d / "annotations.json", []))
        if used:
            raise HTTPException(400, f"{used} annotations use '{name}': rename it or merge it into another label")
        proj = rjson(d / "project.json", {})
        proj["types"] = [t for t in proj["types"] if t != name]
        wjson(d / "project.json", proj)
    log(pid, event="delete_label", name=name)
    return proj


@app.post("/api/projects/{pid}/images")
def upload(pid: str, files: list[UploadFile] = File(...)):
    """Images, picked one by one or as a folder (then each is named by its path inside the folder). An image already in
    the project (the same bytes under any name, also earlier in this upload) is left out and named, so uploading a
    folder again adds only what is new."""
    d = pdir(pid)
    with FILES:  # images from before hashes were kept get one from their stored file, once (converted ones, e.g.
        imgs = rjson(d / "images.json", [])  # rotated or TIFF, then won't match their original: a known gap)
        old = [i for i in imgs if "sha1" not in i and (d / "images" / i["file"]).exists()]
        for i in old:
            i["sha1"] = hashlib.sha1((d / "images" / i["file"]).read_bytes()).hexdigest()
        if old:
            wjson(d / "images.json", imgs)
    seen, stored, twice = {i.get("sha1") for i in imgs}, [], []
    for f in files:  # each file with its own result: names can't shift
        data = f.file.read()
        h = hashlib.sha1(data).hexdigest()
        if h in seen:
            twice.append(f.filename)
            continue
        s = store(f.filename, data, d / "images")
        seen.add(h)
        stored.append((f, s, h))
    new = [(f, s, h) for f, s, h in stored if s]
    with FILES:
        imgs = rjson(d / "images.json", [])
        imgs += [dict(id=Path(n).stem, file=n, name=f.filename, width=w, height=ht, done=False, score=None, sha1=h)
                 for f, (n, w, ht), h in new]
        wjson(d / "images.json", imgs)
    if pointer(pid):
        threading.Thread(target=score_all, args=(pid,), daemon=True).start()
    log(pid, event="upload", images=len(new), skipped=len(stored) - len(new), duplicates=len(twice))
    return dict(project(pid), skipped=[f.filename for f, s, _ in stored if not s], duplicates=twice)


@app.post("/api/projects/{pid}/images/delete")
def delete_images(pid: str, body: dict):
    """Delete images with their saved objects (asked 2026-11-30; the page asks first and names the counts, as Roboflow
    and CVAT do: neither brings the objects back). Refused while the project trains (training reads the images) and
    for images in a running timed test (its plan and report count on them). The log keeps their history."""
    d, ids = pdir(pid), set(body.get("ids") or [])
    if str(loop_status.get(pid, "")).startswith(("training", "preparing")):
        raise HTTPException(409, "the project is training: delete images when that has finished")
    t = test_of(pid)
    if t and t["status"] == "running" and ids & {x["id"] for x in t["images"]}:
        raise HTTPException(409, "part of the running timed test: stop the test first (Timed test tab)")
    with VIEWS:
        if current.get("key", ("", ""))[0] == pid and current["key"][1] in ids:
            current.clear()
    with FILES:
        imgs, anns = rjson(d / "images.json", []), rjson(d / "annotations.json", [])
        gone, dropped = [i for i in imgs if i["id"] in ids], [a for a in anns if a["image"] in ids]
        wjson(d / "images.json", [i for i in imgs if i["id"] not in ids])
        wjson(d / "annotations.json", [a for a in anns if a["image"] not in ids])
    for f in [d / "images" / i["file"] for i in gone] + [d / s / f"{a['id']}.{x}" for a in dropped for s, x in (("masks", "png"), ("emb", "npy"))]:
        with suppress(OSError):  # Windows: a file being served right now stays behind, unlisted
            f.unlink(missing_ok=True)
    for i in gone:
        saved_undo.pop((pid, i["id"]), None)
    log(pid, event="delete_images", images=[i["id"] for i in gone], objects=len(dropped))
    return dict(images=len(gone), objects=len(dropped))


@app.get("/api/projects/{pid}/images/{iid}/file")
def image_file(pid: str, iid: str):
    return FileResponse(image(pid, iid)[1])


@app.post("/api/projects/{pid}/images/{iid}/done")
def done(pid: str, iid: str, body: dict):
    """The person finished an image (with or without objects): time on it and the mode, for the comparison. With
    done: false it goes back to To do (Done pressed by mistake), and out of the learning loop's training set."""
    image(pid, iid)
    finished = bool(body.get("done", True))
    set_image(pid, iid, done=finished)
    log(pid, event="done" if finished else "todo", image=iid, seconds=body.get("seconds"), mode=body.get("mode"),
        clicks=body.get("clicks"), active=body.get("active"), wall=body.get("wall"), test=body.get("test"))
    if finished:
        end_test_if_complete(pid, iid)
    return dict(ok=True)


# ---------- layer 2: pointer ----------

def pointer(pid):
    if pid not in pointers and (DATA / pid / "layer2.pt").exists():
        pointers[pid] = ai.load_pointer(DATA / pid / "layer2.pt")
    return pointers.get(pid)


def build(pid):
    good = sorted((DATA / pid / "good").iterdir())
    if len(good) < MIN_GOOD:
        status[pid] = f"needs at least {MIN_GOOD} normal images ({len(good)} so far)"
        return
    status[pid] = f"building from {len(good)} normal images"
    try:
        det = ai.build_pointer(good)
        ai.save_pointer(det, DATA / pid / "layer2.pt")
        det.ext = ai.model("patchcore")
        pointers[pid] = det
        glows.update({k: None for k in glows if k[0] == pid})
        status[pid] = "ready"
        log(pid, event="layer2_built", good=len(good))
        score_all(pid, again=True)
    except Exception as e:  # shown in the app; the rest keeps working without layer 2
        status[pid] = f"failed: {e}"


def point(pid, iid):
    if not glows.get((pid, iid)):
        r = ai.point(pointer(pid), rgb(image(pid, iid)[1]))
        rgba = np.zeros(r["glow"].shape + (4,), np.uint8)
        rgba[r["glow"]] = GLOW
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, "PNG")
        glows[(pid, iid)] = dict(flagged=r["flagged"], score=r["score"], golden=r["golden"],
                                 glow=base64.b64encode(buf.getvalue()).decode())
        set_image(pid, iid, score=r["score"], flagged=r["flagged"])
    return glows[(pid, iid)]


def score_all(pid, again=False):
    for i in rjson(DATA / pid / "images.json", []):
        if again or i.get("score") is None:
            point(pid, i["id"])


@app.post("/api/projects/{pid}/good")
def upload_good(pid: str, files: list[UploadFile] = File(...)):
    d = pdir(pid)
    stored = [(f, store(f.filename, f.file.read(), d / "good")) for f in files]
    if not str(status.get(pid, "")).startswith("building"):
        threading.Thread(target=build, args=(pid,), daemon=True).start()
    log(pid, event="upload_good", images=sum(bool(s) for _, s in stored))
    return dict(project(pid), skipped=[f.filename for f, s in stored if not s])


@app.get("/api/projects/{pid}/good/{name}")
def good_file(pid: str, name: str):
    path = pdir(pid) / "good" / Path(name).name
    if not path.is_file():
        raise HTTPException(404, "no such image")
    return FileResponse(path)


@app.get("/api/projects/{pid}/images/{iid}/layer2")
def layer2(pid: str, iid: str):
    image(pid, iid)
    if not pointer(pid):
        return dict(ready=False, status=status.get(pid) or "off")
    return dict(ready=True, **point(pid, iid))


# ---------- layer 1: outline ----------

class Click(BaseModel):
    x: float
    y: float
    positive: bool = True
    add: bool = False  # Shift+click: always the object being outlined, even a separate piece of it


class Box(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float
    replace: bool = False  # a redrawn box over the same object: replaces its box (Undo brings the old one back)


VIEWS = threading.Lock()  # always taken before ai.LOCK (never inside it), so the two can't wait on each other


def view(pid, iid, only_if_last=False):
    """SAM's view of the image being worked on; one image at a time, because SAM holds one image's reading. Made once
    per image under a lock: the read-ahead on open and the first click used to both make it, and the later one wiped
    the outline the click had just started. only_if_last (the read-ahead): None if the person has paged on."""
    with VIEWS:
        if only_if_last and opened["last"] != (pid, iid):
            return None
        if current.get("key") != (pid, iid):
            current.clear()
            current.update(key=(pid, iid), view=ai.CachedView(ai.model("sam"), rgb(image(pid, iid)[1])), outline=None)
        return current["view"]


def outline(pid, iid, new=False):
    v = view(pid, iid)
    if new or current.get("outline") is None:
        current["outline"] = ai.Outline(v, rjson(DATA / pid / "project.json", {}).get("detail", "whole"))
    current.pop("emb", None)  # the mask is about to change
    return current["outline"]


def end_outline(pid, iid):
    """The object is saved or dropped; the image's cached readings stay for the next object."""
    if current.get("key") == (pid, iid):
        current["outline"] = None
        current.pop("emb", None)
        current.pop("parked", None)  # objects waiting for their label are saved or dropped with it


@app.post("/api/projects/{pid}/images/{iid}/open")
def open_image(pid: str, iid: str):
    """The person opened an image: read it whole in the background, so clicks don't wait for it later. Only the image
    opened last is read: paging quickly through images skips the ones left behind instead of queueing a SAM pass for
    each (measured: they piled up 0.5-1.7 s each and slowed every other request)."""
    opened["last"] = (pid, iid)

    def ahead():
        v = view(pid, iid, only_if_last=True)
        if v is None:
            return
        with ai.LOCK:  # one reading at a time; by the time this one's turn comes, the person may have moved on
            if opened["last"] != (pid, iid):
                return
            v.read_whole()
        # Find my labels runs ahead too, in projects where it was pressed: the press then shows ready results
        proj = rjson(DATA / pid / "project.json", {})
        if pid in find_used and proj.get("types") and opened["last"] == (pid, iid):
            ai.find(v, proj["types"], proj.get("detail", "whole") == "whole")

    threading.Thread(target=ahead, daemon=True).start()
    return dict(ok=True)


opened = {"last": None}  # the image opened most recently: the only one worth reading ahead
find_used = set()  # ponytail: projects where Find my labels was pressed since the server started; persist if it matters


def shown(o, t0):
    smaller, bigger = o.can()
    return dict(polygons=ai.polygons(o.final()) if o.mask is not None else [], clicks=len(o.pts), box=o.box,
                steps=len(o.history),  # undo steps: 1 = only the click that started it (the page's restore needs this)
                smaller=smaller, bigger=bigger, ms=int(1000 * (time.time() - t0)))


def separate(mask, before, xy):
    """Whether the outline's piece at the click stands apart from the object outlined before it (not touching it,
    3 px of slack): then the click was on another object, not on a missed part of this one."""
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if lab[xy[1], xy[0]] == 0:
        return False  # the click isn't inside the new outline: nothing to tell
    piece = (lab == lab[xy[1], xy[0]]).astype(np.uint8)
    return not (cv2.dilate(piece, np.ones((7, 7), np.uint8)).astype(bool) & before).any()


@app.post("/api/projects/{pid}/images/{iid}/outline/click")
def click(pid: str, iid: str, c: Click):
    """A click on the object being outlined (left: add, right: remove). A left click that lands on a separate object
    (its piece doesn't touch the current outline) starts a new object instead: the current one is parked and goes
    back to the page to wait for its label (like boxes: draw many, label once), and Undo right after brings it back.
    Shift+click (add) always keeps adding to the current object, e.g. the other half of a car behind a tree. Asked
    2026-11-29, after 8 clicks on 8 phones became one object of 8 pieces."""
    i, _ = image(pid, iid)
    if not (0 <= c.x < i["width"] and 0 <= c.y < i["height"]):
        raise HTTPException(400, "the click is outside the image")
    t0, o, xy = time.time(), outline(pid, iid), (int(c.x), int(c.y))
    before = o.final() if o.mask is not None else None
    try:
        o.click(xy, c.positive)
    except ValueError as e:
        raise HTTPException(400, str(e))
    queued = None
    if c.positive and not c.add and before is not None and not before[xy[1], xy[0]] and separate(o.final(), before, xy):
        o.undo()  # the first object exactly as it was
        o.parked_win = o.view.win  # its window: the next object may zoom elsewhere, and its readings belong to this one
        key = uuid.uuid4().hex[:8]
        current.setdefault("parked", {})[key] = o
        queued = dict(id=key, polygons=ai.polygons(o.final()))
        o = outline(pid, iid, new=True)
        o.click(xy, True)
    log(pid, event="click", image=iid, positive=c.positive, add=c.add, new_object=bool(queued))
    return dict(shown(o, t0), queued=queued)


@app.post("/api/projects/{pid}/images/{iid}/outline/box")
def box(pid: str, iid: str, b: Box):
    t0, o = time.time(), outline(pid, iid, new=not b.replace)
    o.drag_box([int(min(b.x0, b.x1)), int(min(b.y0, b.y1)), int(max(b.x0, b.x1)), int(max(b.y0, b.y1))])
    log(pid, event="box", image=iid)
    return shown(o, t0)


@app.post("/api/projects/{pid}/images/{iid}/outline/step")
def step(pid: str, iid: str, body: dict):
    """Right after the first click: the next bigger or smaller of SAM's candidate masks."""
    t0, o = time.time(), outline(pid, iid)
    o.step(bool(body.get("bigger", True)))
    log(pid, event="step", image=iid, bigger=bool(body.get("bigger", True)))
    return shown(o, t0)


@app.post("/api/projects/{pid}/images/{iid}/outline/undo")
def undo(pid: str, iid: str, body: dict | None = None):
    """Undo the last click, box or step. With restore (a parked object's id, right after a click started a new
    object): that object comes back as the one being outlined, clicks and all."""
    t0, key = time.time(), (body or {}).get("restore")
    if key and key in current.get("parked", {}):
        o = current["outline"] = current["parked"].pop(key)
        if o.parked_win is not None:
            with ai.LOCK:
                o.view.look(o.parked_win)  # back to its own window (cached reading: no model pass)
        current.pop("emb", None)
        log(pid, event="undo", image=iid, restored=True)
        return dict(shown(o, t0), restored=True, points=[[x, y, bool(p)] for (x, y), p in zip(o.pts, o.lbl)])
    o = outline(pid, iid)
    o.undo()
    log(pid, event="undo", image=iid)
    return shown(o, t0)


class Stroke(BaseModel):
    points: list[tuple[float, float]]
    radius: float


@app.post("/api/projects/{pid}/images/{iid}/outline/erase")
def erase(pid: str, iid: str, s: Stroke):
    """Eraser: paint out part of the outline in progress; the pixels stay out through later clicks, Undo restores."""
    t0, o = time.time(), outline(pid, iid)
    o.erase([(int(x), int(y)) for x, y in s.points], max(1, int(round(s.radius))))
    log(pid, event="erase", image=iid, points=len(s.points))
    return shown(o, t0)


@app.post("/api/projects/{pid}/images/{iid}/outline/reset")
def reset(pid: str, iid: str):
    end_outline(pid, iid)
    return dict(ok=True)


# ---------- layer 3: type, and saving ----------

def the_mask(pid, iid, polys):
    """The manual polygon if one is sent (AI off), otherwise the current outline's mask (erased parts and specks out)."""
    i, _ = image(pid, iid)
    if polys:
        return ai.fill(polys, i["height"], i["width"])
    if current.get("key") != (pid, iid) or current.get("outline") is None or current["outline"].mask is None:
        raise HTTPException(400, "nothing outlined on this image")
    return current["outline"].final()


def suggestions(pid, emb):
    d = DATA / pid
    anns = rjson(d / "annotations.json", [])
    saved = [(a["type"], np.load(d / "emb" / f"{a['id']}.npy")) for a in anns if (d / "emb" / f"{a['id']}.npy").exists()]
    return ai.suggest(emb, rjson(d / "project.json", {})["types"], saved,
                      [(a["suggested"], a["type"]) for a in anns if a.get("suggested")], ai.NEW_TYPE_SIM)


@app.post("/api/projects/{pid}/images/{iid}/suggest")
def suggest(pid: str, iid: str, body: dict | None = None):
    t0 = time.time()
    polys = (body or {}).get("polygons")
    emb = ai.embed(rgb(image(pid, iid)[1]), the_mask(pid, iid, polys))
    if polys:
        last_poly[(pid, iid)] = (json.dumps(polys), emb)
    else:
        current["emb"] = emb
    ranked, pre, record, new_type = suggestions(pid, emb)
    log(pid, event="suggest", image=iid, top=ranked[0]["type"] if ranked else None, preselect=pre, new_type=new_type)
    return dict(ranked=ranked, preselect=pre, record=record, new_type=new_type, ms=int(1000 * (time.time() - t0)))


SUGGESTED = ("proposal", "found", "everything")  # objects the AI proposed: learning loop, Find my labels, Find everything


class Save(BaseModel):
    type: str
    polygons: list | None = None  # manual drawing (AI off); otherwise the current outline is saved
    suggested: str | None = None  # layer 3's first suggestion when the person chose
    preselected: str | None = None  # the type that was pre-selected, if any
    mode: str = "ai"
    clicks: int = 0
    seconds: float = 0
    active: float | None = None  # active seconds on this object (idle pauses left out), for the timed test
    test: str | None = None  # the timed test it belongs to, if any


def shape_of(mask):
    """A saved object's outline fields, from its mask: polygons, box (x, y, width, height), pixel area."""
    ys, xs = np.nonzero(mask)
    return dict(polygons=ai.polygons(mask), bbox=[int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1],
                area=int(mask.sum()))


@app.post("/api/projects/{pid}/images/{iid}/annotations")
def save(pid: str, iid: str, s: Save):
    d, name = pdir(pid), s.type.strip()
    if not name:
        raise HTTPException(400, "choose a label")
    mask = the_mask(pid, iid, s.polygons)
    if not mask.any():
        raise HTTPException(400, "the outline is empty")
    if s.polygons:
        sent, emb = last_poly.pop((pid, iid), (None, None))
        emb = emb if sent == json.dumps(s.polygons) else None
    else:
        emb = current.get("emb") if current.get("key") == (pid, iid) else None
    # the same object again (same label, outlines overlapping by more than half, IoU > 0.5, the rule find uses): the
    # person's new outline replaces the saved one in place, keeping its id and number (the notice's Undo brings the old
    # one back); a proposal for an object already saved is refused, so an AI guess never overwrites a person's outline
    same = next((a for a in annotations(pid, iid) if a["type"] == name and (d / "masks" / f"{a['id']}.png").exists()
                 and ai.run.iou(mask, np.array(Image.open(d / "masks" / f"{a['id']}.png")) > 0) > 0.5), None)
    if same and s.mode in SUGGESTED:
        raise HTTPException(409, f"already saved as {name} {same.get('num', '')}".strip())
    emb = emb if emb is not None else ai.embed(rgb(image(pid, iid)[1]), mask)
    aid = same["id"] if same else uuid.uuid4().hex[:10]
    old = (np.array(Image.open(d / "masks" / f"{aid}.png")) > 0, np.load(d / "emb" / f"{aid}.npy")) if same else None
    Image.fromarray(mask.astype(np.uint8) * 255).save(d / "masks" / f"{aid}.png")
    np.save(d / "emb" / f"{aid}.npy", emb)
    ann = dict(id=aid, image=iid, type=name, **shape_of(mask), suggested=s.suggested, preselected=s.preselected,
               accepted_unchanged=s.preselected is not None and s.preselected == name,
               mode=s.mode, clicks=s.clicks, seconds=s.seconds, created=time.time())
    with FILES:
        anns = rjson(d / "annotations.json", [])
        if same:
            k = next(k for k, a in enumerate(anns) if a["id"] == aid)
            saved_undo[(pid, iid)] = [[(k, anns[k], *old)]]
            anns[k] = ann = {**ann, "num": anns[k].get("num"), "redrawn": True}
        else:  # a new object ends the Undo of the last delete or eraser stroke (the page shows "Saved" instead), so
            saved_undo.pop((pid, iid), None)  # its numbers are free again: counting goes on from the highest in use
            anns = number(anns + [ann], held(pid))  # ann gets its number
        wjson(d / "annotations.json", anns)
        proj = rjson(d / "project.json", {})
        if name not in proj["types"]:
            proj["types"].append(name)
            wjson(d / "project.json", proj)
    if s.mode not in SUGGESTED:  # accepting a proposal leaves an outline the person is drawing untouched
        end_outline(pid, iid)
    log(pid, event="save", image=iid, annotation=aid, type=name, suggested=s.suggested, preselected=s.preselected,
        mode=s.mode, clicks=s.clicks, seconds=s.seconds, redrawn=bool(same), active=s.active, test=s.test)
    return ann


@app.get("/api/projects/{pid}/images/{iid}/annotations")
def annotations(pid: str, iid: str):
    return [a for a in rjson(pdir(pid) / "annotations.json", []) if a["image"] == iid]


@app.delete("/api/projects/{pid}/annotations/{aid}")
def delete(pid: str, aid: str):
    """Delete a saved object at once; Undo brings it back (no "are you sure?": an undo keeps routine removals fast)."""
    d = pdir(pid)
    with FILES:
        anns = rjson(d / "annotations.json", [])
        k = next((k for k, a in enumerate(anns) if a["id"] == aid), None)
        mask, emb = d / "masks" / f"{aid}.png", d / "emb" / f"{aid}.npy"
        if k is not None and mask.exists() and emb.exists():
            saved_undo[(pid, anns[k]["image"])] = [[(k, anns[k], np.array(Image.open(mask)) > 0, np.load(emb))]]
        wjson(d / "annotations.json", [a for a in anns if a["id"] != aid])
    for f in (mask, emb):
        f.unlink(missing_ok=True)
    log(pid, event="delete", annotation=aid)
    return dict(ok=True)


class SavedStroke(BaseModel):
    points: list[tuple[float, float]]
    radius: float
    skip: list[str] = []  # hidden objects: left as they are


# (project, image) -> the latest change to saved objects (an eraser stroke, a delete, a redraw) as [(index, object,
# mask, features)] before it: only the latest, as the page offers Undo only while that change's notice shows
saved_undo = {}


@app.post("/api/projects/{pid}/images/{iid}/erase")
def erase_saved(pid: str, iid: str, s: SavedStroke):
    """Eraser on saved objects (when nothing is being outlined): exactly the painted pixels leave every saved object
    under the brush, hidden ones excepted; an object erased completely is removed. Undo restores the stroke. Layer 3's
    features of a changed object are recomputed from its new mask."""
    d, (i, path) = pdir(pid), image(pid, iid)
    cut = ai.stroke((i["height"], i["width"]), [(int(x), int(y)) for x, y in s.points], max(1, int(round(s.radius))))
    before, keep, pic, removed = [], [], None, 0
    with FILES:
        for k, a in enumerate(rjson(d / "annotations.json", [])):
            f = d / "masks" / f"{a['id']}.png"
            m = np.array(Image.open(f)) > 0 if a["image"] == iid and a["id"] not in s.skip and f.exists() else None
            if m is None or not (m & cut).any():
                keep.append(a)
                continue
            before.append((k, dict(a), m, np.load(d / "emb" / f"{a['id']}.npy")))
            m = m & ~cut  # a new array: the one kept for Undo must stay the original (in place, Undo restored the cut mask)
            if not m.any():
                removed += 1
                continue  # erased completely: removed (its files stay for Undo)
            pic = rgb(path) if pic is None else pic
            Image.fromarray(m.astype(np.uint8) * 255).save(f)
            np.save(d / "emb" / f"{a['id']}.npy", ai.embed(pic, m))
            keep.append({**a, **shape_of(m), "erased": True})
        if before:
            wjson(d / "annotations.json", keep)
            saved_undo[(pid, iid)] = [before]
    log(pid, event="erase_saved", image=iid, changed=len(before), removed=removed)
    return dict(changed=len(before), removed=removed)


@app.post("/api/projects/{pid}/images/{iid}/saved/undo")
def undo_saved(pid: str, iid: str):
    """Undo the last change to saved objects on this image (an eraser stroke or a delete): each comes back as it was,
    in its old place in the list. ponytail: kept in memory only, so a server restart ends Undo for them."""
    strokes = saved_undo.get((pid, iid))
    if not strokes:
        return dict(restored=0)
    d, olds = pdir(pid), strokes.pop()
    with FILES:
        ids = {a["id"] for _, a, _, _ in olds}
        anns = [a for a in rjson(d / "annotations.json", []) if a["id"] not in ids]
        for k, a, m, emb in olds:  # in list order, so each goes back to its old position
            Image.fromarray(m.astype(np.uint8) * 255).save(d / "masks" / f"{a['id']}.png")
            np.save(d / "emb" / f"{a['id']}.npy", emb)
            anns.insert(k, a)
        wjson(d / "annotations.json", anns)
    log(pid, event="undo_saved", image=iid, restored=len(olds))
    return dict(restored=len(olds))


# ---------- export ----------

# ---------- learning loop ----------

LOOP_MIN = 8  # images with saved objects before a detector can be trained (every 5th is held out to score it)
loops, loop_status = {}, {}  # trained detector per project; training status


def loop_meta(pid):
    return rjson(DATA / pid / "loop" / "meta.json", None)


def learned(pid):
    if pid not in loops and loop_meta(pid) and (DATA / pid / "loop" / "model.pt").exists():
        loops[pid] = ai.Learned(DATA / pid / "loop" / "model.pt")
    return loops.get(pid)


def labelled(pid):
    """Images that teach the detector: only those the person marked done, since every object on them is saved (an
    unsaved object on a half-finished image would be learned as background). Returns (images, annotations, done
    images with at least one object)."""
    anns = rjson(DATA / pid / "annotations.json", [])
    imgs = sorted((i for i in rjson(DATA / pid / "images.json", []) if i.get("done")), key=lambda i: i["id"])
    has = {a["image"] for a in anns} & {i["id"] for i in imgs}
    return imgs, anns, has


def train_loop(pid):
    """YOLO-seg dataset from the project (every 5th image held out to score the model), then training."""
    d = DATA / pid
    root, ds = d / "loop", d / "loop" / "data"
    try:
        use, anns, _ = labelled(pid)
        labels = yolo(pid, "yolo-seg", use)
        shutil.rmtree(ds, ignore_errors=True)
        for k, i in enumerate(use):
            split = "val" if k % 5 == 4 else "train"
            for sub in ("images", "labels"):
                (ds / sub / split).mkdir(parents=True, exist_ok=True)
            src, dst = d / "images" / i["file"], ds / "images" / split / i["file"]
            try:
                os.link(src, dst)  # no copy where the disk allows it
            except OSError:
                shutil.copy(src, dst)
            stem = Path(i["file"]).stem
            (ds / "labels" / split / f"{stem}.txt").write_text(labels[f"labels/{stem}.txt"], encoding="utf-8")
        names = rjson(d / "project.json", {})["types"]
        (ds / "data.yaml").write_text(f"path: {json.dumps(str(ds))}\ntrain: images/train\nval: images/val\nnames:\n"
                                      + "".join(f"  {k}: {json.dumps(t)}\n" for k, t in enumerate(names)),
                                      encoding="utf-8")
        t0 = time.time()
        best, map50 = train_apart(pid, ds / "data.yaml", root)
        shutil.copy(best, root / "model.pt")
        used = {i["id"] for i in use}
        meta = dict(names=names, images=len(use), held_out=sum(k % 5 == 4 for k in range(len(use))),
                    objects=sum(a["image"] in used for a in anns), map50=map50, seconds=round(time.time() - t0),
                    trained=time.time())
        wjson(root / "meta.json", meta)
        loops.pop(pid, None)
        loop_status.pop(pid, None)
        log(pid, event="loop_trained", **meta)
    except Exception as e:  # shown in the app; labelling keeps working
        loop_status[pid] = f"failed: {e}"


TRAIN_CHILD = """import json, sys
from pathlib import Path
import ai
data, out = Path(sys.argv[1]), Path(sys.argv[2])
ai.LOOP_EPOCHS, ai.LOOP_MIN_UPDATES, ai.LOOP_WARMUP_UPDATES = (int(a) for a in sys.argv[3:6])
best, map50 = ai.train_detector(data, out, lambda e, n: (out / "progress.txt").write_text(f"{e} {n}"))
(out / "result.json").write_text(json.dumps([str(best), map50]))
"""


def train_apart(pid, data_yaml, out):
    """The detector trains in a process of its own, so a crash inside the training libraries fails that training
    instead of closing the app (seen once in app-testbench: an access violation inside polars, which Ultralytics
    uses for its results.csv). Its output goes to loop/train.log; progress comes back through a small file."""
    for f in ("progress.txt", "result.json"):
        (out / f).unlink(missing_ok=True)
    with open(out / "train.log", "w", encoding="utf-8") as logf:
        p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-c", TRAIN_CHILD, str(data_yaml), str(out),
                              str(ai.LOOP_EPOCHS), str(ai.LOOP_MIN_UPDATES), str(ai.LOOP_WARMUP_UPDATES)], cwd=Path(__file__).parent, stdout=logf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(1)
            done_of = (out / "progress.txt").read_text().split() if (out / "progress.txt").exists() else []
            if len(done_of) == 2:  # empty while the child is writing it
                loop_status[pid] = f"training: epoch {done_of[0]} of {done_of[1]}"
    if p.returncode or not (out / "result.json").exists():
        raise RuntimeError(f"training stopped unexpectedly (exit code {p.returncode}); its log is loop/train.log")
    best, map50 = json.loads((out / "result.json").read_text())
    return Path(best), map50


@app.get("/api/projects/{pid}/loop")
def loop(pid: str):
    pdir(pid)
    meta = loop_meta(pid)
    return dict(status=loop_status.get(pid) or ("ready" if meta else "off"), meta=meta,
                ready_images=len(labelled(pid)[2]), min=LOOP_MIN)


@app.post("/api/projects/{pid}/loop/train")
def loop_train(pid: str):
    """Train (or retrain) the project's detector in the background."""
    pdir(pid)
    if str(loop_status.get(pid, "")).startswith(("training", "preparing")):
        return loop(pid)
    n = len(labelled(pid)[2])
    if n < LOOP_MIN:
        raise HTTPException(400, f"needs at least {LOOP_MIN} images marked done with objects saved ({n} so far)")
    loop_status[pid] = "preparing"
    threading.Thread(target=train_loop, args=(pid,), daemon=True).start()
    log(pid, event="loop_train", images=n)
    return loop(pid)


def saved_masks(pid, iid):
    d = DATA / pid
    return [np.array(Image.open(d / "masks" / f"{a['id']}.png")) > 0 for a in annotations(pid, iid)
            if (d / "masks" / f"{a['id']}.png").exists()]


@app.post("/api/projects/{pid}/images/{iid}/find")
def find(pid: str, iid: str):
    """On request: objects found from the project's label names (Grounding DINO + SAM), minus objects already saved;
    shown like the learning loop's proposals. Works on everyday objects, not on small defects (proposals-look)."""
    t0, proj = time.time(), rjson(pdir(pid) / "project.json", {})
    labels, tidy = proj["types"], proj.get("detail", "whole") == "whole"
    if not labels:
        raise HTTPException(400, "add labels first: the AI looks for their names")
    find_used.add(pid)
    v, saved = view(pid, iid), saved_masks(pid, iid)
    ready = (tuple(labels), tidy) in v.found  # found ahead when the image opened (or by an earlier press)
    out = [dict(label=t, polygons=ai.polygons(m), score=round(s, 3), mode="found") for t, m, s in ai.find(v, labels, tidy)
           if m.any() and not any(ai.run.iou(m, sm) > 0.5 for sm in saved)]
    log(pid, event="find", image=iid, shown=len(out), seconds=round(time.time() - t0, 1), ready=ready)
    return dict(proposals=out)


@app.post("/api/projects/{pid}/images/{iid}/find_everything")
def find_everything(pid: str, iid: str):
    """On request: objects of any kind the detector knows (YOLOE, about 1,000 object names), each outlined by SAM and
    named, minus objects already saved. A name that is a project label takes the label's spelling; any other is
    offered as a new label (accepting the object adds it). Asked 2026-11-29: "it should detect for however many
    classes it has and they should be on the labels right side"."""
    t0, proj = time.time(), rjson(pdir(pid) / "project.json", {})
    labels = {t.lower(): t for t in proj["types"]}
    v, saved = view(pid, iid), saved_masks(pid, iid)
    out = [dict(label=labels.get(n, n), new=n not in labels, polygons=ai.polygons(m), score=round(s, 3), mode="everything")
           for n, m, s in ai.find_everything(v, proj.get("detail", "whole") == "whole")
           if m.any() and not any(ai.run.iou(m, sm) > 0.5 for sm in saved)]
    log(pid, event="find_everything", image=iid, shown=len(out), new_labels=sorted({o["label"] for o in out if o["new"]}),
        seconds=round(time.time() - t0, 1))
    return dict(proposals=out)


@app.get("/api/projects/{pid}/images/{iid}/proposals")
def proposals(pid: str, iid: str):
    """The trained detector's outlines on this image, minus objects already saved (IoU > 0.5 with a saved mask)."""
    i, path = image(pid, iid)
    det = learned(pid)
    if det is None:
        return dict(ready=False, proposals=[])
    d, names = DATA / pid, loop_meta(pid)["names"]
    current_labels = set(rjson(d / "project.json", {})["types"])
    saved = saved_masks(pid, iid)
    out = []
    for c, poly, s in det(path):
        label = names[c] if c < len(names) else None
        if label not in current_labels:  # a label deleted since training: not proposed (accepting would re-create it)
            continue
        m = ai.fill([poly], i["height"], i["width"])
        if m.any() and not any(ai.run.iou(m, sm) > 0.5 for sm in saved):
            out.append(dict(label=label, polygons=[poly], score=round(s, 3)))
    log(pid, event="proposals", image=iid, shown=len(out))
    return dict(ready=True, proposals=out)


@app.post("/api/projects/{pid}/images/{iid}/proposals/reject")
def reject_proposal(pid: str, iid: str, body: dict):
    image(pid, iid)
    log(pid, event="reject_proposal", image=iid, label=body.get("label"), score=body.get("score"),
        mode=body.get("mode", "proposal"), test=body.get("test"))
    return dict(ok=True)


# ---------- timed test: manual vs AI-assisted ----------

TEST_BLOCK, TEST_IDLE_S = 5, 30


def test_of(pid):
    return rjson(DATA / pid / "test.json", None)


def abba(n, first, other):
    """Modes for n images in ABBA order (forward, then reversed: A B B A A B B A ...), with the largest block from 5
    down to 1 that gives both modes the same number of images (one apart when n is odd) and nearly the same average
    place, so steady practice and tiredness fall on both alike (reverse counterbalancing). 10 images: blocks of 1
    (a m m a a m m a a m), 20: blocks of 5. Plain alternation (A B A B) put AI's images 5 places later on average."""
    for b in range(TEST_BLOCK, 0, -1):
        modes = [first if (k // b) % 4 in (0, 3) else other for k in range(n)]
        at = [[k for k, m in enumerate(modes) if m == x] for x in (first, other)]
        if abs(len(at[0]) - len(at[1])) <= 1 and abs(np.mean(at[0]) - np.mean(at[1])) <= 1:
            return b, modes
    return 1, modes


@app.post("/api/projects/{pid}/test/start")
def test_start(pid: str, body: dict):
    """A timed test of manual vs AI-assisted work on the project's to-do images (decided 2026-11-30, after a look at
    how such tests are run): the images shuffled, the modes in ABBA order from `first` (see abba), the first image of
    each mode an untimed warm-up. The page switches AI off or on per image and times active work (a stretch of 30 s
    or more without input drops out whole, as does time with the tab hidden). It ends when the last test image is
    marked done, or with stop."""
    d = pdir(pid)
    running = test_of(pid)
    if running and running["status"] == "running":
        return running
    todo = [i["id"] for i in rjson(d / "images.json", []) if not i.get("done")]
    if len(todo) < 4:
        raise HTTPException(400, f"a timed test needs at least 4 images still to do: a warm-up and a timed image per mode ({len(todo)} now)")
    first = body.get("first") if body.get("first") in ("manual", "ai") else "manual"
    other, tid = ("ai" if first == "manual" else "manual"), uuid.uuid4().hex[:8]
    block, modes = abba(len(todo), first, other)
    random.Random(tid).shuffle(todo)
    imgs, seen = [], set()
    for k, (iid, mode) in enumerate(zip(todo, modes)):
        imgs.append(dict(id=iid, mode=mode, block=k // block, warmup=mode not in seen))
        seen.add(mode)
    t = dict(id=tid, status="running", started=time.time(), first=first, block=block, idle=TEST_IDLE_S, images=imgs)
    wjson(d / "test.json", t)
    log(pid, event="test_start", test=tid, images=len(imgs), first=first, block=block)
    return t


@app.post("/api/projects/{pid}/test/stop")
def test_stop(pid: str):
    """End the running test early: the report covers the images done so far."""
    d, t = pdir(pid), test_of(pid)
    if not t or t["status"] != "running":
        raise HTTPException(400, "no timed test is running")
    t.update(status="finished", finished=time.time(), stopped_early=True)
    wjson(d / "test.json", t)
    log(pid, event="test_end", test=t["id"], early=True)
    return t


def end_test_if_complete(pid, iid):
    """Called when an image is marked done: the test ends by itself once every test image is done."""
    t = test_of(pid)
    if not t or t["status"] != "running" or iid not in {i["id"] for i in t["images"]}:
        return
    done_ids = {i["id"] for i in rjson(DATA / pid / "images.json", []) if i.get("done")}
    if all(i["id"] in done_ids for i in t["images"]):
        t.update(status="finished", finished=time.time())
        wjson(DATA / pid / "test.json", t)
        log(pid, event="test_end", test=t["id"], early=False)


def ci(vals, stat=np.median, n=2000):
    """95% bootstrap interval of a statistic (resampling the values; a fixed seed so the report is reproducible)."""
    if len(vals) < 2:
        return None
    a, rng = np.asarray(vals, float), np.random.default_rng(0)
    s = [stat(rng.choice(a, len(a))) for _ in range(n)]
    return [round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)]


def ratio_ci(a, b, n=2000):
    """95% bootstrap interval of median(a) / median(b), each resampled on its own (two independent sets of objects)."""
    if len(a) < 2 or len(b) < 2:
        return None
    a, b, rng = np.asarray(a, float), np.asarray(b, float), np.random.default_rng(0)
    s = [np.median(rng.choice(a, len(a))) / max(np.median(rng.choice(b, len(b))), 1e-9) for _ in range(n)]
    return [round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)]


def test_tables(pid, t):
    """Per image and per object rows of a test, from the project's log (the page sends active seconds with each save
    and each done)."""
    lf = DATA / pid / "log.jsonl"
    events = [json.loads(x) for x in lf.open(encoding="utf-8")] if lf.exists() else []
    plan = {i["id"]: i for i in t["images"]}
    mine = [e for e in events if e.get("test") == t["id"] and e.get("image") in plan]
    images = {}
    for e in (e for e in mine if e["event"] == "done"):
        images[e["image"]] = e  # Done pressed twice: the last counts
    objects = [e for e in mine if e["event"] == "save"]
    rejected = [e for e in mine if e["event"] == "reject_proposal"]
    rows_i = [dict(image=iid, mode=plan[iid]["mode"], block=plan[iid]["block"], warmup=plan[iid]["warmup"],
                   active_s=round(e.get("active") or 0, 1), wall_s=round(e.get("wall") or 0, 1),
                   idle_s=round(max(0, (e.get("wall") or 0) - (e.get("active") or 0)), 1), clicks=e.get("clicks") or 0,
                   objects=sum(o["image"] == iid for o in objects), rejected=sum(r["image"] == iid for r in rejected))
              for iid, e in images.items()]
    rows_o = [dict(image=e["image"], mode=plan[e["image"]]["mode"], warmup=plan[e["image"]]["warmup"], label=e["type"],
                   source=e["mode"], active_s=round(e.get("active") or 0, 2), clicks=e.get("clicks") or 0)
              for e in objects if e["image"] in images]  # objects of images not finished don't count
    return rows_i, rows_o


def per_object(ims):
    """Seconds per object over a set of images: their active time ÷ the objects saved on them. Not a median of single
    objects: accepting several AI suggestions in a row gives each about 0 s (seen in the everyday test, 2026-11-30:
    the median fell to 1.0 s and the speed-up read 21x)."""
    n = sum(r["objects"] for r in ims)
    return sum(r["active_s"] for r in ims) / n if n else None


def per_object_ci(sets, f, n=2000):
    """95% bootstrap interval of f over per-mode sets of images, resampling whole images (seed 0)."""
    if any(len(s) < 2 for s in sets):
        return None
    rng, out = np.random.default_rng(0), []
    for _ in range(n):
        v = f(*[[s[i] for i in rng.integers(0, len(s), len(s))] for s in sets])
        if v is not None:
            out.append(v)
    return [round(float(np.percentile(out, 2.5)), 2), round(float(np.percentile(out, 97.5)), 2)] if out else None


def test_summary(t, rows_i, rows_o):
    out = {}
    timed = {m: [r for r in rows_i if r["mode"] == m and not r["warmup"]] for m in ("manual", "ai")}
    for mode in ("manual", "ai"):
        ims = timed[mode]
        obs = [r for r in rows_o if r["mode"] == mode and not r["warmup"]]
        per_img, po = [r["active_s"] for r in ims], per_object(ims)
        out[mode] = dict(images=len(ims), objects=len(obs),
                         s_per_object=round(po, 2) if po else None, s_per_object_ci=per_object_ci([ims], per_object),
                         s_per_image=round(float(np.median(per_img)), 1) if per_img else None, s_per_image_ci=ci(per_img),
                         total_s=round(sum(per_img), 1),  # the same number of timed images per mode (ABBA), so totals compare
                         clicks_per_object=round(sum(r["clicks"] for r in obs) / len(obs), 1) if obs else None,
                         from_ai=sum(r["source"] in SUGGESTED for r in obs),
                         rejected=sum(r["rejected"] for r in ims), idle_s=round(sum(r["idle_s"] for r in ims), 1),
                         warmup_images=sum(1 for r in rows_i if r["mode"] == mode and r["warmup"]))
    ratio = lambda a, b: per_object(a) / per_object(b) if per_object(a) and per_object(b) else None  # noqa: E731
    mi, ai_ = ([r["active_s"] for r in timed[k]] for k in ("manual", "ai"))
    speed = lambda x, y: round(float(np.median(x) / max(np.median(y), 1e-9)), 2) if x and y else None  # noqa: E731
    r = ratio(timed["manual"], timed["ai"])
    out["speedup_per_object"], out["speedup_per_object_ci"] = (round(r, 2) if r else None), per_object_ci([timed["manual"], timed["ai"]], ratio)
    out["speedup_per_image"], out["speedup_per_image_ci"] = speed(mi, ai_), ratio_ci(mi, ai_)
    return out


def test_markdown(proj, t, s, rows_i):
    def cell(v, c=None, unit=""):
        return "–" if v is None else f"{v}{unit}" + (f" [{c[0]}–{c[1]}]" if c else "")
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(t["started"]))
    lines = [f"# Timed test: {proj['name']}", "",
             f"Started {when}; {len(t['images'])} images, shuffled, in ABBA order (blocks of {t['block']}, forward then reversed, so practice and tiredness fall on both modes alike) starting with "
             f"{'Manual' if t['first'] == 'manual' else 'AI-assisted'}; the first image of each mode was an untimed warm-up. "
             f"Active time: any stretch of {t['idle']} s or more without mouse or keyboard input was left out whole, as was time with the tab hidden."
             + (" Stopped early: the report covers the images done by then." if t.get("stopped_early") else ""), "",
             "| | Manual | AI-assisted |", "|---|---|---|"]
    row = lambda name, f: lines.append(f"| {name} | {f(s['manual'])} | {f(s['ai'])} |")  # noqa: E731
    row("Timed images (warm-up left out)", lambda m: cell(m["images"]))
    row("Total active time, timed images", lambda m: f"{round(m['total_s']) // 60} min {round(m['total_s']) % 60} s")
    row("Objects saved", lambda m: cell(m["objects"]))
    row("Active seconds per object (total ÷ objects) [95% CI]", lambda m: cell(m["s_per_object"], m["s_per_object_ci"]))
    row("Active seconds per image, median [95% CI]", lambda m: cell(m["s_per_image"], m["s_per_image_ci"]))
    row("Clicks per object", lambda m: cell(m["clicks_per_object"]))
    row("Objects from accepted AI suggestions", lambda m: cell(m["from_ai"]))
    row("AI suggestions rejected", lambda m: cell(m["rejected"]))
    row("Idle seconds (not counted)", lambda m: cell(m["idle_s"]))
    lines += ["", f"**Speed-up, AI-assisted vs manual:** {cell(s['speedup_per_object'], s['speedup_per_object_ci'], '×')} per object, "
              f"{cell(s['speedup_per_image'], s['speedup_per_image_ci'], '×')} per image (per object: total time ÷ objects; per image: median ratio; 95% bootstrap intervals over images).", "",
              "Notes: one annotator, so this shows the size of the effect on these images, not a general result. Objects that came "
              "from accepted AI suggestions were checked by the person but drawn by the AI; scoring the AI against them would be "
              "circular. Time per object depends on how many objects each mode found: compare time per image too.", "",
              "Per image:", "", "| image | mode | warm-up | active s | idle s | objects | clicks |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['image']} | {r['mode']} | {'yes' if r['warmup'] else ''} | {r['active_s']} | {r['idle_s']} | {r['objects']} | {r['clicks']} |"
              for r in rows_i]
    return "\n".join(lines) + "\n"


@app.get("/api/projects/{pid}/test/report")
def test_report(pid: str, format: str = "json"):
    """The latest test's results: json (for the page), md (summary to download), images.csv / objects.csv (rows)."""
    d, t = pdir(pid), test_of(pid)
    if not t:
        raise HTTPException(404, "no timed test yet")
    proj = rjson(d / "project.json", {})
    rows_i, rows_o = test_tables(pid, t)
    s = test_summary(t, rows_i, rows_o)
    stamp = time.strftime("%Y-%m-%d", time.localtime(t["started"]))
    if format == "md":
        return Response(test_markdown(proj, t, s, rows_i), media_type="text/markdown; charset=utf-8",
                        headers=attachment(f"{proj['name']}_timed_test_{stamp}.md"))
    if format in ("images.csv", "objects.csv"):
        rows = rows_i if format == "images.csv" else rows_o
        buf = io.StringIO()
        if rows:
            import csv
            w = csv.DictWriter(buf, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers=attachment(f"{proj['name']}_timed_test_{stamp}_{format}"))
    if format != "json":
        raise HTTPException(400, "format must be json, md, images.csv or objects.csv")
    return dict(test=t, summary=s, images=rows_i, objects=rows_o)


FORMATS = ("coco", "yolo-seg", "yolo-det")


def exported(imgs, anns):
    """Images that go into an export: those annotated or marked done. An image nobody has looked at yet would read as
    'no objects here' to a training tool, so it stays out."""
    has = {a["image"] for a in anns}
    return [i for i in imgs if i.get("done") or i["id"] in has]


def yolo(pid, fmt, imgs):
    """YOLO labels for the given images: one text file per image (an empty one = no objects), one object per line,
    class = the label's position in the project, coordinates normalised to 0-1. yolo-seg: the outline's points (an
    object in several pieces is still one line, the pieces joined); yolo-det: the box (centre x, centre y, width, height)."""
    d = pdir(pid)
    proj, anns = rjson(d / "project.json", {}), rjson(d / "annotations.json", [])
    cls = {t: k for k, t in enumerate(proj["types"])}
    files = {}
    for i in imgs:
        W, H, lines = i["width"], i["height"], []
        for a in (a for a in anns if a["image"] == i["id"]):
            if fmt == "yolo-det":
                x, y, w, h = a["bbox"]
                lines.append(f"{cls[a['type']]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            else:  # one line per object: pieces (an occluded or erased-through object) joined like Ultralytics' own
                parts = a["polygons"]  # COCO converter does, so a training tool doesn't count each piece as an object
                if len(parts) > 1:
                    from ultralytics.data.converter import merge_multi_segment
                    parts = [np.concatenate(merge_multi_segment(parts), axis=0).tolist()]
                lines.append(f"{cls[a['type']]} " + " ".join(f"{px / W:.6f} {py / H:.6f}" for px, py in parts[0]))
        files[f"labels/{Path(i['file']).stem}.txt"] = "\n".join(lines) + ("\n" if lines else "")
    return files


SHARE = {"train": 7, "valid": 2, "test": 1}  # tenths: Roboflow's suggested 70/20/10 (whole numbers, so ties are exact)


def split(imgs):
    """train / valid / test, 70/20/10 by count. An image keeps the part it was first exported in (its "split",
    stored at export): images added later never move an earlier one, so nothing a model trained on can turn up in a
    later export's test part (Roboflow freezes the split in a version for this reason). New images, in the order of a
    checksum of their id (so the same images always give the same split), each go to the part furthest below its share."""
    part = {i["id"]: i["split"] for i in imgs if i.get("split") in SHARE}
    for i in sorted((i for i in imgs if i["id"] not in part), key=lambda i: zlib.crc32(i["id"].encode())):
        n = len(part) + 1
        part[i["id"]] = max(SHARE, key=lambda s: SHARE[s] * n - 10 * sum(v == s for v in part.values()))  # ties: train first
    return part


def attachment(name):
    """Content-Disposition for a download named after the project: an ASCII stand-in plus the real name in UTF-8
    (RFC 6266); a header may only hold Latin-1, so a name like 写真 used to fail the download."""
    plain = "".join(ch if ch.isascii() and ch.isprintable() and ch not in '"\\' else "_" for ch in name)
    return {"Content-Disposition": f"attachment; filename=\"{plain}\"; filename*=UTF-8''{urllib.parse.quote(name)}"}


@app.get("/api/projects/{pid}/export")
def export(pid: str, format: str = "coco"):
    """The images plus their annotations as one zip: COCO instance segmentation (polygons), or YOLO labels
    (segmentation outlines or boxes)."""
    if format not in FORMATS:
        raise HTTPException(400, f"format must be one of {', '.join(FORMATS)}")
    d = pdir(pid)
    proj, anns = rjson(d / "project.json", {}), rjson(d / "annotations.json", [])
    imgs = exported(rjson(d / "images.json", []), anns)
    cat = {t: k + 1 for k, t in enumerate(proj["types"])}
    num = {i["id"]: k + 1 for k, i in enumerate(imgs)}
    coco = dict(info=dict(description=f"{proj['name']}: annotated with the AI-assisted annotation app",
                          date_created=time.strftime("%Y-%m-%d")),
                images=[dict(id=num[i["id"]], file_name=i["file"], width=i["width"], height=i["height"],
                             original_name=i["name"]) for i in imgs],
                annotations=[dict(id=k + 1, image_id=num[a["image"]], category_id=cat[a["type"]],
                                  segmentation=[sum(p, []) for p in a["polygons"]], area=a["area"], bbox=a["bbox"],
                                  iscrowd=0) for k, a in enumerate(anns) if a["image"] in num],
                categories=[dict(id=k, name=t, supercategory="object") for t, k in cat.items()])
    what = {"coco": "COCO instance segmentation (annotations/instances_<part>.json, polygons)",
            "yolo-seg": "YOLO segmentation labels (labels/<part>/*.txt: class, then the outline's points, 0-1; data.yaml)",
            "yolo-det": "YOLO detection labels (labels/<part>/*.txt: class, box centre x y, width, height, 0-1; data.yaml)"}
    part = split(imgs)
    if any(i.get("split") != part[i["id"]] for i in imgs):  # newly placed images keep their part from now on
        with FILES:
            every = rjson(d / "images.json", [])
            for i in every:
                i["split"] = part.get(i["id"], i.get("split"))
            wjson(d / "images.json", every)
    count = {s: sum(v == s for v in part.values()) for s in ("train", "valid", "test")}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        if format == "coco":
            for s in count:
                ids = {num[i] for i, v in part.items() if v == s}
                if ids:
                    z.writestr(f"annotations/instances_{s}.json", json.dumps(
                        {**coco, "images": [m for m in coco["images"] if m["id"] in ids],
                         "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}))
        else:
            where = {Path(i["file"]).stem: part[i["id"]] for i in imgs}
            for name, text in yolo(pid, format, imgs).items():
                z.writestr(f"labels/{where[Path(name).stem]}/{Path(name).name}", text)
            names = "".join(f"  {k}: {json.dumps(t)}\n" for k, t in enumerate(proj["types"]))
            # no "path:": Ultralytics then reads the folders next to data.yaml; "path: ." meant the folder training
            # was started from (ultralytics/data/utils.py check_det_dataset; app-testbench, export round trip)
            z.writestr("data.yaml", "train: images/train\n"
                       f"val: images/{'valid' if count['valid'] else 'train'}\n"
                       + ("test: images/test\n" if count["test"] else "") + f"names:\n{names}")
        for i in imgs:
            z.write(d / "images" / i["file"], f"images/{part[i['id']]}/{i['file']}")
        z.writestr("README.txt", f"{what[format]}. Annotated with the AI-assisted annotation app.\n"
                   "Only images that were annotated or marked done are included; an image without objects means the "
                   "person checked it and found none.\n"
                   f"Split: {count['train']} train, {count['valid']} valid, {count['test']} test images (70/20/10 by "
                   "count; each image keeps its part from the first export it was in, so later exports never move "
                   "an image between train, valid and test).\n"
                   + (f"Labeling instructions:\n{proj['instructions']}\n" if proj.get("instructions") else "") +
                   "Outlines are outer outlines: holes inside an object are filled; COCO area is the object's own pixel "
                   "count.\nIf the images come from VisA (Zou et al., ECCV 2022), they are under CC BY 4.0: credit the "
                   "original authors; the annotations here were added or changed with this app.\n")
    log(pid, event="export", format=format, annotations=len(coco["annotations"]), split=count)
    return Response(buf.getvalue(), media_type="application/zip", headers=attachment(f"{proj['name']}_{format}.zip"))


# ---------- backup and restore ----------

BACKUP_FILES = ("project.json", "images.json", "annotations.json", "log.jsonl", "test.json")
BACKUP_DIRS = ("images", "masks", "emb", "good")


@app.get("/api/projects/{pid}/backup")
def backup(pid: str):
    """The whole project in one zip, to keep or to move to another computer (like CVAT's project backup): images,
    outlines (masks), labels, instructions, settings, the features label suggestions learn from, and the activity
    log. Left out, as they are rebuilt from the rest: the trained detector (Train again) and the inspection memory.
    ponytail: built in memory like the export; stream it from a temporary file if projects reach gigabytes."""
    d = pdir(pid)
    with FILES:  # the json files as one consistent state; images and masks are only ever added under new names
        parts = {f: (d / f).read_bytes() for f in BACKUP_FILES if (d / f).exists()}
    proj = json.loads(parts["project.json"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("backup.json", json.dumps(dict(app="ai-annotation", format=1, created=time.time(), name=proj["name"])))
        for f, data in parts.items():
            z.writestr(f, data)
        for sub in BACKUP_DIRS:
            for f in sorted((d / sub).iterdir()) if (d / sub).is_dir() else []:
                z.write(f, f"{sub}/{f.name}", zipfile.ZIP_STORED if sub in ("images", "good") else zipfile.ZIP_DEFLATED)
    log(pid, event="backup")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers=attachment(f"{proj['name']}_backup_{time.strftime('%Y-%m-%d')}.zip"))


def backup_member(name):
    """Whether a file in an uploaded backup may be written: our own files only, each landing inside the project's
    folder (a zip can name ../../somewhere, or C:something on Windows)."""
    if name in BACKUP_FILES:
        return True
    sub, _, rest = name.partition("/")
    return sub in BACKUP_DIRS and bool(re.fullmatch(r"[A-Za-z0-9_\-][A-Za-z0-9_.\-]*", rest))


@app.post("/api/projects/restore")
def restore(files: list[UploadFile] = File(...)):
    """A backup made by this app, back as a new project (its own id; " (restored)" added to the name when a project
    already has it). Refused unless it is one of our backups and every file in it is one of ours."""
    try:
        z = zipfile.ZipFile(io.BytesIO(files[0].file.read()))
        meta = json.loads(z.read("backup.json"))
        proj = json.loads(z.read("project.json"))
    except (zipfile.BadZipFile, KeyError, ValueError):
        raise HTTPException(400, "this isn't a backup made by this app")
    names = [n for n in z.namelist() if n != "backup.json" and not (n.endswith("/") and n[:-1] in BACKUP_DIRS)]
    if meta.get("app") != "ai-annotation" or not isinstance(proj, dict) or not isinstance(proj.get("types"), list):
        raise HTTPException(400, "this isn't a backup made by this app")
    if not all(backup_member(n) for n in names):
        raise HTTPException(400, "the backup holds files this app doesn't make; nothing was restored")
    taken = {p["name"] for p in projects()}
    pid, name = uuid.uuid4().hex[:8], str(proj.get("name") or "Restored project")
    d = DATA / pid
    for sub in ("images", "good", "masks", "emb"):
        (d / sub).mkdir(parents=True)
    for n in names:
        (d / n).write_bytes(z.read(n))
    wjson(d / "project.json", dict(proj, id=pid, name=f"{name} (restored)" if name in taken else name))
    log(pid, event="restore", backup_created=meta.get("created"), files=len(names))
    return rjson(d / "project.json", {})


if DIST.is_dir():
    # Python reads file types from the Windows registry, where .js can be text/plain; browsers then refuse to run the app
    mimetypes.add_type("text/javascript", ".js")
    app.mount("/", StaticFiles(directory=DIST, html=True), name="app")
