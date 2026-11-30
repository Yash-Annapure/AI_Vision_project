"""End-to-end check of the API on real VisA photos (needs data/VisA from experiments/layer1-head-to-head/run.py fetch):
create a project, upload, outline a defect with clicks and with a box, undo, get type suggestions, save, export,
and build layer 2 (from defect photos standing in for good ones: this checks the code path, not quality).
  python test_app.py
"""
import io
import json
import os
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

os.environ["DATA_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).parent))
from fastapi.testclient import TestClient  # noqa: E402

import ai  # noqa: E402
import main  # noqa: E402

run = ai.run
visa = run.DATA / "pcb4" / "Data/Images/Anomaly"
cases = [c for c in run.cases(run.DATA, {"skipped": 0}, products={"pcb4"}) if c[2]][:12]
with TestClient(main.app) as c:
    p = c.post("/api/projects", json=dict(name="pcb4 test", types=["Missing", "Dirt"], detail="small")).json()
    assert p["detail"] == "small"  # defects: the first click keeps SAM's smallest mask
    pid = p["id"]
    files = [("files", (path.name, path.read_bytes(), "image/jpeg")) for _, path, _ in cases[:3]]
    proj = c.post(f"/api/projects/{pid}/images", files=files).json()
    assert len(proj["images"]) == 3
    iid = proj["images"][0]["id"]
    assert c.post(f"/api/projects/{pid}/images/{iid}/open").json()["ok"]  # whole image read ahead in the background
    # the read-ahead and a first click ask for the image's view at the same moment: made once, never twice (the second
    # one used to wipe the outline the click had just started)
    for _ in range(5):
        main.current.clear()
        go, got = threading.Barrier(4), []
        ts = [threading.Thread(target=lambda: (go.wait(), got.append(main.view(pid, iid)))) for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert len({id(v) for v in got}) == 1
    # uploads: a damaged image and an unsupported format are skipped and named in the answer; the good file keeps its name
    u = c.post("/api/projects", json=dict(name="upload test", types=["a", "a", " b "])).json()
    assert u["types"] == ["a", "b"]  # duplicate labels dropped, names trimmed
    ok_png = io.BytesIO()
    main.Image.new("RGB", (40, 30), "white").save(ok_png, "PNG")
    up = c.post(f"/api/projects/{u['id']}/images", files=[("files", ("broken.jpg", b"not an image", "image/jpeg")),
                                                          ("files", ("pic.webp", b"RIFF", "image/webp")),
                                                          ("files", ("ok.png", ok_png.getvalue(), "image/png"))]).json()
    assert up["skipped"] == ["broken.jpg", "pic.webp"] and [i["name"] for i in up["images"]] == ["ok.png"]
    oid = up["images"][0]["id"]
    assert c.post(f"/api/projects/{u['id']}/images/{oid}/outline/click", json=dict(x=500, y=5, positive=True)).status_code == 400
    # 16-bit and TIFF: stored as 8-bit PNG, so the browser can show it and the AI gets the same grey, not white
    deep, tif = io.BytesIO(), io.BytesIO()
    main.Image.fromarray(main.np.full((30, 40), 128 * 257, main.np.uint16)).save(deep, "PNG")
    main.Image.new("RGB", (40, 30), (10, 200, 30)).save(tif, "TIFF")
    up = c.post(f"/api/projects/{u['id']}/images", files=[("files", ("deep.png", deep.getvalue(), "image/png")),
                                                          ("files", ("scan.tif", tif.getvalue(), "image/tiff"))]).json()
    for i, want in zip(up["images"][-2:], ([128, 128, 128], [10, 200, 30])):
        assert i["file"].endswith(".png"), i
        assert main.rgb(main.DATA / u["id"] / "images" / i["file"])[0, 0].tolist() == want, i
    # a folder: each image keeps its path inside the folder as its name; an image already in the project (same bytes,
    # under any name, also earlier in the same upload) is left out and named; the same name with other content uploads
    black = io.BytesIO()
    main.Image.new("RGB", (40, 30), "black").save(black, "PNG")
    up = c.post(f"/api/projects/{u['id']}/images", files=[("files", ("trip/day1/ok.png", ok_png.getvalue(), "image/png")),
                                                          ("files", ("trip/day2/ok.png", black.getvalue(), "image/png")),
                                                          ("files", ("trip/copy.png", black.getvalue(), "image/png"))]).json()
    assert up["duplicates"] == ["trip/day1/ok.png", "trip/copy.png"], up["duplicates"]
    assert [i["name"] for i in up["images"]][-1] == "trip/day2/ok.png" and len(up["images"]) == 4
    c.post(f"/api/projects/{u['id']}/types/rename", json=dict(old="a", new="a"))
    assert c.get(f"/api/projects/{u['id']}").json()["types"] == ["a", "b"]  # renaming onto itself keeps the label
    # a click on a separate object starts a new one (the first waits for its label, like boxes); Undo right after brings
    # the first back to refine; Shift+click (add) keeps a separate piece in the same object (a car behind a tree)
    from PIL import ImageDraw
    pic = main.Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(pic).rectangle([40, 100, 130, 190], fill="black")
    ImageDraw.Draw(pic).rectangle([260, 100, 350, 190], fill="black")
    two = io.BytesIO()
    pic.save(two, "PNG")
    t2 = c.post("/api/projects", json=dict(name="two objects", types=["square"])).json()["id"]
    i2 = c.post(f"/api/projects/{t2}/images", files=[("files", ("two.png", two.getvalue(), "image/png"))]).json()["images"][0]["id"]
    ol = f"/api/projects/{t2}/images/{i2}/outline"
    xs = lambda polys: [p[0] for poly in polys for p in poly]  # noqa: E731
    c.post(f"{ol}/click", json=dict(x=85, y=145))
    nxt = c.post(f"{ol}/click", json=dict(x=305, y=145)).json()
    assert nxt["queued"] and max(xs(nxt["queued"]["polygons"])) < 200 and min(xs(nxt["polygons"])) > 200, nxt
    assert nxt["steps"] == 1  # only the click that started it: the page's Undo restores the first object only then
    back = c.post(f"{ol}/undo", json=dict(restore=nxt["queued"]["id"])).json()
    assert back["restored"] and max(xs(back["polygons"])) < 200 and back["points"] == [[85, 145, True]], back
    same = c.post(f"{ol}/click", json=dict(x=305, y=145, add=True)).json()
    assert not same.get("queued") and min(xs(same["polygons"])) < 200 < max(xs(same["polygons"])), same
    c.delete(f"/api/projects/{t2}")
    main.current.clear()
    # Find everything: objects of any kind, named; a project label keeps its spelling, other names come as new labels;
    # never a non-object word ("remove", "sky": the detector's other names); the second press comes from the cache
    fe = c.post("/api/projects", json=dict(name="find everything", types=["Car"])).json()["id"]
    fi = c.post(f"/api/projects/{fe}/images", files=[("files", ("street_3.jpg", (main.SAMPLE / "street_3.jpg").read_bytes(), "image/jpeg"))]).json()["images"][0]["id"]
    t0 = time.time()
    got = c.post(f"/api/projects/{fe}/images/{fi}/find_everything").json()["proposals"]
    first_s, t0 = time.time() - t0, time.time()
    again = c.post(f"/api/projects/{fe}/images/{fi}/find_everything").json()["proposals"]
    print(f"find everything: {first_s:.1f} s (loads YOLOE), then {time.time() - t0:.2f} s; {[(p['label'], p['new']) for p in got]}")
    assert any(p["label"] == "Car" and not p["new"] for p in got) and any(p["new"] for p in got) and len(again) == len(got)
    real = ai.things()
    assert all(p["label"] == "Car" or p["label"] in real for p in got) and not {"remove", "sky", "magic"} & {p["label"] for p in got}
    c.delete(f"/api/projects/{fe}")
    main.current.clear()
    # timed test: the to-do images shuffled, the modes in ABBA order (6 images: blocks of 1, a m M A A M), the first image of
    # each mode a warm-up; active seconds sent with each save and done; it ends by itself after the last test image;
    # the report leaves the warm-ups out and gives medians, a speed-up, and md / csv downloads
    tt = c.post("/api/projects", json=dict(name="timed test", types=["dot"])).json()["id"]
    pics = []
    for k in range(6):
        b = io.BytesIO()
        main.Image.new("RGB", (60, 40), (40 * k, 200 - 30 * k, 90)).save(b, "PNG")
        pics.append(("files", (f"p{k}.png", b.getvalue(), "image/png")))
    c.post(f"/api/projects/{tt}/images", files=pics)
    assert c.post(f"/api/projects/{tt}/test/stop").status_code == 400  # nothing running
    plan = c.post(f"/api/projects/{tt}/test/start", json=dict(first="ai")).json()
    modes = [i["mode"] for i in plan["images"]]
    assert plan["block"] == 1 and modes == ["ai", "manual", "manual", "ai", "ai", "manual"] and [i["warmup"] for i in plan["images"]] == [True, True, False, False, False, False]
    assert [main.abba(10, "ai", "manual")[0], main.abba(20, "manual", "ai")[0], main.abba(7, "ai", "manual")[0]] == [1, 5, 1]
    assert c.get(f"/api/projects/{tt}").json()["test"]["status"] == "running"
    square = [[[5, 5], [30, 5], [30, 30], [5, 30]]]
    for k, i in enumerate(plan["images"]):
        per_obj = 4.0 if i["mode"] == "ai" else 10.0
        c.post(f"/api/projects/{tt}/images/{i['id']}/annotations", json=dict(type="dot", polygons=square, mode="manual",
               clicks=2, active=per_obj, test=plan["id"]))
        c.post(f"/api/projects/{tt}/images/{i['id']}/done", json=dict(active=per_obj + 1, wall=per_obj + 6, mode=i["mode"], test=plan["id"]))
        assert c.get(f"/api/projects/{tt}").json()["test"]["status"] == ("finished" if k == 5 else "running")
    rep = c.get(f"/api/projects/{tt}/test/report").json()["summary"]
    assert rep["ai"]["images"] == 2 and rep["manual"]["images"] == 2 and rep["ai"]["warmup_images"] == 1
    assert rep["ai"]["s_per_object"] == 5.0 and rep["manual"]["s_per_object"] == 11.0 and rep["speedup_per_object"] == 2.2  # image time ÷ objects (5 and 11 s, one object each)
    assert rep["manual"]["idle_s"] == 10.0  # 2 timed images x (16 wall - 11 active)
    assert rep["ai"]["total_s"] == 10.0 and rep["manual"]["total_s"] == 22.0  # 2 timed images x 5 and x 11 active seconds
    md = c.get(f"/api/projects/{tt}/test/report?format=md")
    assert md.status_code == 200 and "Speed-up" in md.text and "warm-up" in md.text
    assert c.get(f"/api/projects/{tt}/test/report?format=objects.csv").text.startswith("image,mode,warmup")
    assert c.post(f"/api/projects/{tt}/test/start", json={}).status_code == 400  # every image done: nothing left to test
    c.delete(f"/api/projects/{tt}")
    # delete images: each with its saved objects, their outline and feature files; refused for an image in a running
    # timed test until it's stopped
    dp = c.post("/api/projects", json=dict(name="delete images", types=["dot"])).json()["id"]
    ids = [i["id"] for i in c.post(f"/api/projects/{dp}/images", files=pics).json()["images"]]
    aid = c.post(f"/api/projects/{dp}/images/{ids[0]}/annotations", json=dict(type="dot", polygons=square, mode="manual")).json()["id"]
    trial = c.post(f"/api/projects/{dp}/test/start", json=dict(first="manual")).json()
    assert c.post(f"/api/projects/{dp}/images/delete", json=dict(ids=ids[:2])).status_code == 409
    c.post(f"/api/projects/{dp}/test/stop")
    files = [main.DATA / dp / "images" / i["file"] for i in c.get(f"/api/projects/{dp}").json()["images"] if i["id"] in ids[:2]]
    assert len(files) == 2 and all(f.exists() for f in files) and trial["id"]
    assert c.post(f"/api/projects/{dp}/images/delete", json=dict(ids=ids[:2])).json() == dict(images=2, objects=1)
    left = c.get(f"/api/projects/{dp}").json()
    assert {i["id"] for i in left["images"]} == set(ids[2:]) and left["annotations"] == 0
    assert not any(f.exists() for f in files) and not (main.DATA / dp / "masks" / f"{aid}.png").exists() and not (main.DATA / dp / "emb" / f"{aid}.npy").exists()
    c.delete(f"/api/projects/{dp}")
    # the sample project: 5 street photos with labels and instructions, ready to try
    s = c.post("/api/projects/sample").json()
    assert s["name"] == "Sample: street scenes" and len(s["images"]) == 5 and "car" in s["types"] and s["instructions"]
    assert all((main.DATA / s["id"] / "images" / i["file"]).exists() for i in s["images"])
    c.delete(f"/api/projects/{s['id']}")
    # rename a project (trimmed; an empty name refused), then delete it: gone from the list, the disk and the server's
    # memory; refused while its learning loop trains (the training process holds its files)
    assert c.post(f"/api/projects/{u['id']}/name", json=dict(name="  renamed ")).json()["name"] == "renamed"
    assert c.post(f"/api/projects/{u['id']}/name", json=dict(name=" ")).status_code == 400
    assert c.get(f"/api/projects/{u['id']}").json()["name"] == "renamed"
    c.post(f"/api/projects/{u['id']}/images/{oid}/open")
    time.sleep(1)
    main.loop_status[u["id"]] = "training: epoch 1 of 30"
    assert c.delete(f"/api/projects/{u['id']}").status_code == 409
    main.loop_status.pop(u["id"])
    main.saved_undo[(u["id"], oid)] = [[]]
    assert c.delete(f"/api/projects/{u['id']}").json()["ok"]
    assert u["id"] not in [x["id"] for x in c.get("/api/projects").json()] and not (main.DATA / u["id"]).exists()
    assert c.get(f"/api/projects/{u['id']}").status_code == 404 and c.delete(f"/api/projects/{u['id']}").status_code == 404
    assert (u["id"], oid) not in main.saved_undo and main.current.get("key", ("",))[0] != u["id"]
    main.current.clear()  # back to the first project's image for the checks below
    name, gt = cases[0][2][0]
    xy, _ = run.deepest(gt)
    t0 = time.time()
    r = c.post(f"/api/projects/{pid}/images/{iid}/outline/click", json=dict(x=xy[0], y=xy[1], positive=True)).json()
    print(f"first click {time.time() - t0:.1f} s (includes model loading), {len(r['polygons'])} outline part(s)")
    mask = ai.fill(r["polygons"], *gt.shape)
    print("IoU with VisA's outline after 1 click:", round(run.iou(mask, gt), 3), "| type:", name)
    assert r["polygons"] and run.iou(mask, gt) > 0.2
    nx, pos = run.next_click(mask, gt)
    r2 = c.post(f"/api/projects/{pid}/images/{iid}/outline/click", json=dict(x=nx[0], y=nx[1], positive=bool(pos))).json()
    print(f"second click {r2['ms']} ms, IoU {run.iou(ai.fill(r2['polygons'], *gt.shape), gt):.3f}")
    r3 = c.post(f"/api/projects/{pid}/images/{iid}/outline/undo").json()
    assert r3["polygons"] == r["polygons"] and r3["clicks"] == 1  # undo restores the first-click mask
    assert r3["bigger"] and not r3["smaller"]  # right after the first click: the smallest candidate, bigger ones next
    area = lambda polys: ai.fill(polys, *gt.shape).sum()
    rb = c.post(f"/api/projects/{pid}/images/{iid}/outline/step", json=dict(bigger=True)).json()
    print(f"bigger candidate: {rb['ms']} ms, area {area(r3['polygons'])} -> {area(rb['polygons'])} px")
    assert area(rb["polygons"]) > area(r3["polygons"]) and rb["smaller"]
    rs = c.post(f"/api/projects/{pid}/images/{iid}/outline/step", json=dict(bigger=False)).json()
    assert area(rs["polygons"]) < area(rb["polygons"])
    c.post(f"/api/projects/{pid}/images/{iid}/outline/undo")
    assert c.post(f"/api/projects/{pid}/images/{iid}/outline/undo").json()["polygons"] == r["polygons"]
    assert c.post(f"/api/projects/{pid}/images/{iid}/outline/click", json=dict(x=5, y=5, positive=False)).status_code == 200
    c.post(f"/api/projects/{pid}/images/{iid}/outline/undo")
    s = c.post(f"/api/projects/{pid}/images/{iid}/suggest", json={}).json()
    assert s["preselect"] is None and len(s["ranked"]) == 2  # nothing saved yet: no pre-selection
    a = c.post(f"/api/projects/{pid}/images/{iid}/annotations",
               json=dict(type=name, suggested=s["ranked"][0]["type"], mode="ai", clicks=1, seconds=3.2)).json()
    assert a["type"] == name and a["area"] > 0 and not a["accepted_unchanged"]
    assert name in c.get(f"/api/projects/{pid}").json()["types"]  # a new type is added to the project
    # box tool on the second photo, then a manual polygon on the third
    iid2, (_, gt2) = proj["images"][1]["id"], cases[1][2][0]
    ys, xs = gt2.nonzero()
    rb = c.post(f"/api/projects/{pid}/images/{iid2}/outline/box",
                json=dict(x0=int(xs.min()) - 3, y0=int(ys.min()) - 3, x1=int(xs.max()) + 3, y1=int(ys.max()) + 3)).json()
    print(f"box: {rb['ms']} ms, IoU {run.iou(ai.fill(rb['polygons'], *gt2.shape), gt2):.3f}")
    assert rb["box"] is not None and rb["polygons"]
    iid3 = proj["images"][2]["id"]
    poly = [[100, 100], [140, 100], [140, 130], [100, 130]]
    s3 = c.post(f"/api/projects/{pid}/images/{iid3}/suggest", json=dict(polygons=[poly])).json()
    assert s3["ranked"][0]["type"] == name  # the only type with a saved example comes first
    a3 = c.post(f"/api/projects/{pid}/images/{iid3}/annotations",
                json=dict(type="Dirt", polygons=[poly], mode="manual", clicks=4, seconds=9)).json()
    assert a3["area"] >= 1200 and a3["mode"] == "manual"
    assert c.post(f"/api/projects/{pid}/images/{iid3}/done", json=dict(seconds=12, mode="manual")).json()["ok"]
    # labels: a used label can't be deleted; rename follows into the annotations; renaming onto another label merges
    assert c.delete(f"/api/projects/{pid}/types/Dirt").status_code == 400
    c.post(f"/api/projects/{pid}/types", json=dict(name="Unused"))
    assert "Unused" not in c.delete(f"/api/projects/{pid}/types/Unused").json()["types"]
    c.post(f"/api/projects/{pid}/types/rename", json=dict(old="Dirt", new="Dust"))
    assert c.get(f"/api/projects/{pid}/images/{iid3}/annotations").json()[0]["type"] == "Dust"
    c.post(f"/api/projects/{pid}/types/rename", json=dict(old="Dust", new=name))  # merge into the first label
    pj = c.get(f"/api/projects/{pid}").json()
    assert "Dust" not in pj["types"] and pj["label_counts"] == {name: 2}
    # export
    z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{pid}/export").content))
    coco = json.loads(z.read("annotations/instances_train.json"))  # 2 images: both train (70/20/10 rounds to 2/0/0)
    # image 2 was only outlined, never saved or marked done: it stays out of the export
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 2 and len(z.namelist()) == 4
    assert all(n.startswith("images/train/") for n in z.namelist() if n.startswith("images/"))
    fake = [dict(id=k) for k in "abcdefghij"]  # split: 70/20/10 by count, the same whatever the order
    parts = main.split(fake)
    assert sorted(parts.values()) == ["test"] + ["train"] * 7 + ["valid"] * 2 and main.split(fake[::-1]) == parts
    # each image keeps its part once exported: images added later never move an earlier one (no train/test leakage
    # between exports, Roboflow's "move as few as possible"); the new ones fill whatever is short of 70/20/10
    many = [dict(id=f"img{k}") for k in range(50)]
    first = main.split(many)
    second = main.split([dict(i, split=first[i["id"]]) for i in many] + [dict(id=f"new{k}") for k in range(10)])
    assert all(second[i] == first[i] for i in first)
    assert sorted(second.values()).count("train") == 42 and list(second.values()).count("test") == 6
    assert all(i.get("split") for i in c.get(f"/api/projects/{pid}").json()["images"] if i["done"])  # kept on export
    assert {k["name"] for k in coco["categories"]} >= {name, "Missing"} and "Dirt" not in {k["name"] for k in coco["categories"]}
    for fmt in ("yolo-seg", "yolo-det"):  # one label file per image, values 0-1, classes from data.yaml
        z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{pid}/export?format={fmt}").content))
        labels = [n for n in z.namelist() if n.startswith("labels/")]
        rows = [r.split() for n in labels for r in z.read(n).decode().splitlines()]
        assert len(labels) == 2 and len(rows) >= 2 and all(n.startswith("labels/train/") for n in labels)
        assert "val: images/train" in z.read("data.yaml").decode()  # no valid images yet: validate on train
        assert all(0 <= float(v) <= 1 for r in rows for v in r[1:]) and all(r[0].isdigit() for r in rows)
        assert fmt == "yolo-seg" or all(len(r) == 5 for r in rows)
    assert c.get(f"/api/projects/{pid}/export?format=xml").status_code == 400
    # backup and restore (like CVAT's Backup / Create from backup): one zip with everything, back as a new project
    # with the same images, objects, outlines and labels, and the same export
    bz = c.get(f"/api/projects/{pid}/backup")
    assert bz.status_code == 200 and "backup" in bz.headers["content-disposition"]
    back = c.post("/api/projects/restore", files=[("files", ("b.zip", bz.content, "application/zip"))]).json()
    src, got = c.get(f"/api/projects/{pid}").json(), c.get(f"/api/projects/{back['id']}").json()
    assert back["id"] != pid and back["name"] == src["name"] + " (restored)" and got["types"] == src["types"]
    assert sorted(i["id"] for i in got["images"]) == sorted(i["id"] for i in src["images"]) and got["annotations"] == src["annotations"]
    for a in c.get(f"/api/projects/{pid}/images/{iid}/annotations").json():
        assert (main.DATA / back["id"] / "masks" / f"{a['id']}.png").read_bytes() == (main.DATA / pid / "masks" / f"{a['id']}.png").read_bytes()
    exp = lambda p: json.loads(zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{p}/export").content)).read("annotations/instances_train.json"))["annotations"]  # noqa: E731
    assert exp(back["id"]) == exp(pid)
    # refused: not a zip, not one of our backups, or a file that would land outside the project's folder
    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("backup.json", json.dumps(dict(app="ai-annotation", format=1)))
        zf.writestr("project.json", json.dumps(dict(name="x", types=[])))
        zf.writestr("images/../../evil.txt", "x")
    other = io.BytesIO()
    with zipfile.ZipFile(other, "w") as zf:
        zf.writestr("backup.json", json.dumps(dict(app="someone-else")))
        zf.writestr("project.json", json.dumps(dict(name="x", types=[])))
    for bad in (b"not a zip", evil.getvalue(), other.getvalue()):
        assert c.post("/api/projects/restore", files=[("files", ("x.zip", bad, "application/zip"))]).status_code == 400
    assert not list(Path(main.DATA).parent.rglob("evil.txt"))
    # downloads named after a project with any characters (the header used to accept only Latin-1)
    c.post(f"/api/projects/{back['id']}/name", json=dict(name='Straße "写真"'))
    assert c.get(f"/api/projects/{back['id']}/export").status_code == 200 and c.get(f"/api/projects/{back['id']}/backup").status_code == 200
    c.delete(f"/api/projects/{back['id']}")
    # layer 2: build from 10 photos standing in for good ones, then point on a photo
    good = [("files", (path.name, path.read_bytes(), "image/jpeg")) for _, path, _ in cases[2:12]]
    c.post(f"/api/projects/{pid}/good", files=good)
    t0 = time.time()
    while not c.get(f"/api/projects/{pid}").json()["layer2"].startswith(("ready", "failed")):
        time.sleep(2)
    print(f"layer 2 built in {time.time() - t0:.0f} s:", c.get(f"/api/projects/{pid}").json()["layer2"])
    l2 = c.get(f"/api/projects/{pid}/images/{iid}/layer2").json()
    assert l2["ready"] and "glow" in l2 and l2["golden"]
    assert c.get(f"/api/projects/{pid}/good/{l2['golden']}").status_code == 200
    log = [json.loads(x)["event"] for x in (Path(os.environ["DATA_DIR"]) / "projects" / pid / "log.jsonl").open()]
    assert {"click", "box", "undo", "step", "suggest", "save", "done", "export", "rename_label"} <= set(log)
    # learning loop: 10 photos labelled with VisA's outlines, a short training run (2 epochs), proposals
    ai.LOOP_EPOCHS, ai.LOOP_MIN_UPDATES, ai.LOOP_WARMUP_UPDATES = 2, 0, 0  # a short run: 2 epochs
    q = c.post("/api/projects", json=dict(name="loop test")).json()["id"]
    up = c.post(f"/api/projects/{q}/images", files=[("files", (p.name, p.read_bytes(), "image/jpeg"))
                                                     for _, p, _ in cases[:10]]).json()["images"]
    ids = {i["name"]: i["id"] for i in up}
    assert c.post(f"/api/projects/{q}/loop/train").status_code == 400  # nothing labelled yet
    for _, p, regs in cases[:10]:
        for n, g in regs:
            c.post(f"/api/projects/{q}/images/{ids[p.name]}/annotations",
                   json=dict(type=n, polygons=ai.polygons(g), mode="manual"))
    assert c.get(f"/api/projects/{q}/loop").json()["ready_images"] == 0  # not marked done: may be half-finished
    for _, p, _ in cases[:10]:
        c.post(f"/api/projects/{q}/images/{ids[p.name]}/done", json=dict(seconds=1, mode="manual"))
    assert c.get(f"/api/projects/{q}/loop").json()["ready_images"] == 10
    # back to "to do" (Done pressed by mistake): out of the training set until it's marked done again
    first_id = up[0]["id"]
    c.post(f"/api/projects/{q}/images/{first_id}/done", json=dict(done=False))
    assert not next(i for i in c.get(f"/api/projects/{q}").json()["images"] if i["id"] == first_id)["done"]
    assert c.get(f"/api/projects/{q}/loop").json()["ready_images"] == 9
    c.post(f"/api/projects/{q}/images/{first_id}/done", json=dict(seconds=1, mode="manual"))
    assert c.get(f"/api/projects/{q}/loop").json()["ready_images"] == 10
    # a training that crashes (seen once: an access violation inside polars, which Ultralytics uses) fails that
    # training only: the app keeps answering, and training again works
    child, main.TRAIN_CHILD = main.TRAIN_CHILD, "import os; os._exit(5)"
    c.post(f"/api/projects/{q}/loop/train")
    while c.get(f"/api/projects/{q}/loop").json()["status"].startswith(("preparing", "training")):
        time.sleep(1)
    assert c.get(f"/api/projects/{q}/loop").json()["status"].startswith("failed: training stopped unexpectedly")
    main.TRAIN_CHILD = child
    t0 = time.time()
    c.post(f"/api/projects/{q}/loop/train")
    while c.get(f"/api/projects/{q}/loop").json()["status"].startswith(("preparing", "training")):
        time.sleep(3)
    st = c.get(f"/api/projects/{q}/loop").json()
    print(f"learning loop trained in {time.time() - t0:.0f} s (2 epochs): {st['status']}, {st['meta']}")
    assert st["status"] == "ready" and st["meta"]["images"] == 10 and st["meta"]["held_out"] == 2
    pr = c.get(f"/api/projects/{q}/images/{up[0]['id']}/proposals").json()
    assert pr["ready"] and isinstance(pr["proposals"], list)
    print(f"proposals on a labelled photo after 2 epochs: {len(pr['proposals'])} (already-saved objects left out)")
    assert c.post(f"/api/projects/{q}/images/{up[0]['id']}/proposals/reject", json=dict(label="x", score=0.3)).json()["ok"]
    first = st["meta"]["names"][0]  # renaming after training: the detector proposes the new name
    c.post(f"/api/projects/{q}/types/rename", json=dict(old=first, new=first + " (renamed)"))
    assert c.get(f"/api/projects/{q}/loop").json()["meta"]["names"][0] == first + " (renamed)"
    # found from label names: the label "candle" on a candle photo (whole objects; defects aren't found by name)
    assert c.post(f"/api/projects/{c.post('/api/projects', json=dict(name='none')).json()['id']}/images/x/find").status_code == 400
    f = c.post("/api/projects", json=dict(name="find test", types=["candle"])).json()["id"]
    cp = next(k for k in run.cases(run.DATA, {"skipped": 0}, products={"candle"}) if k[2])[1]
    fi = c.post(f"/api/projects/{f}/images", files=[("files", (cp.name, cp.read_bytes(), "image/jpeg"))]).json()["images"][0]["id"]
    c.post(f"/api/projects/{f}/images/{fi}/open")
    c.post(f"/api/projects/{f}/images/{fi}/outline/click", json=dict(x=200, y=200, positive=True))  # an outline in progress
    win = main.current["view"].win
    t0 = time.time()
    found = c.post(f"/api/projects/{f}/images/{fi}/find").json()["proposals"]
    print(f"find (includes loading Grounding DINO): {time.time() - t0:.1f} s, {len(found)} found:",
          [(p["label"], p["score"]) for p in found])
    assert found and all(p["label"] == "candle" and p["polygons"] and p["mode"] == "found" for p in found)
    assert main.current["view"].win == win  # the outline in progress keeps its window
    c.post(f"/api/projects/{f}/images/{fi}/annotations", json=dict(type="candle", polygons=found[0]["polygons"], mode="found"))
    assert main.current["outline"] is not None  # accepting a found object leaves the outline in progress alone
    t0 = time.time()
    again = c.post(f"/api/projects/{f}/images/{fi}/find").json()["proposals"]
    print(f"find again: {time.time() - t0:.1f} s, {len(again)} found")
    assert len(again) == len(found) - 1  # the saved one isn't proposed again
    # Find runs ahead when an image opens (in projects where it was pressed), so the next press shows ready results
    main.current.clear()  # as if the image were opened fresh
    c.post(f"/api/projects/{f}/images/{fi}/open")
    for _ in range(240):
        if main.current.get("view") is not None and main.current["view"].found:
            break
        time.sleep(0.5)
    t0 = time.time()
    ahead = c.post(f"/api/projects/{f}/images/{fi}/find").json()["proposals"]
    dt = time.time() - t0
    print(f"find after the run ahead on open: {dt:.2f} s, {len(ahead)} found")
    assert len(ahead) == len(again) and dt < 1
    tiny = io.BytesIO()  # a thumbnail-sized photo: Find must not crash (the detector needs a minimum input size)
    main.Image.new("RGB", (90, 60), "gray").save(tiny, "PNG")
    ti = c.post(f"/api/projects/{f}/images", files=[("files", ("tiny.png", tiny.getvalue(), "image/png"))]).json()["images"][-1]["id"]
    assert c.post(f"/api/projects/{f}/images/{ti}/find").status_code == 200
    # first-click setting: the same click on a candle, whole objects (default) vs small details
    ys, xs = ai.fill(again[0]["polygons"], 2000, 2000).nonzero()  # 2000 px canvas: larger than a VisA photo
    at, areas = dict(x=int(xs.mean() - (xs.max() - xs.min()) / 4), y=int(ys.mean()), positive=True), {}  # the body, not the wick
    for detail in ("whole", "small"):
        c.post(f"/api/projects/{f}/detail", json=dict(detail=detail))
        c.post(f"/api/projects/{f}/images/{fi}/outline/reset")
        areas[detail] = int(ai.fill(c.post(f"/api/projects/{f}/images/{fi}/outline/click", json=at).json()["polygons"], 2000, 2000).sum())
    print("first click on a candle, outline area in px:", areas)
    assert areas["whole"] >= 0.99 * areas["small"] > 0  # whole objects also drop specks, a few px
    assert c.post(f"/api/projects/{f}/detail", json=dict(detail="big")).status_code == 400
    # eraser: a stroke across the bottom of the candle cuts off a strip, which stays (like paint: only painted pixels
    # go); Undo restores. Auto-clean drops SAM's own specks for whole objects only (on defects it removed real pieces)
    px, pieces = lambda r: int(ai.fill(r["polygons"], 2000, 2000).sum()), {}
    for detail in ("small", "whole"):
        c.post(f"/api/projects/{f}/detail", json=dict(detail=detail))
        c.post(f"/api/projects/{f}/images/{fi}/outline/reset")
        start = c.post(f"/api/projects/{f}/images/{fi}/outline/click", json=at).json()
        sy, sx = ai.fill(start["polygons"], 2000, 2000).nonzero()
        stroke = [[int(sx.min()) - 5, int(sy.max()) - 10], [int(sx.max()) + 5, int(sy.max()) - 10]]
        cut = c.post(f"/api/projects/{f}/images/{fi}/outline/erase", json=dict(points=stroke, radius=3)).json()
        back = c.post(f"/api/projects/{f}/images/{fi}/outline/undo").json()
        print(f"eraser ({detail}): outline area in px {px(start)} -> {px(cut)}, pieces {len(start['polygons'])} -> {len(cut['polygons'])}")
        pieces[detail] = len(start["polygons"])
        assert 0 < px(cut) < px(start) == px(back) and len(cut["polygons"]) == len(start["polygons"]) + 1
    assert pieces["whole"] < pieces["small"]  # SAM's speck on this candle: dropped for whole objects, kept for small details
    # a redrawn box over the same object replaces its box on the same outline, so Undo brings the first box back
    c.post(f"/api/projects/{f}/images/{fi}/outline/reset")
    box1 = dict(x0=int(sx.min()) + 20, y0=int(sy.min()) + 40, x1=int(sx.max()) - 20, y1=int(sy.max()))
    first = c.post(f"/api/projects/{f}/images/{fi}/outline/box", json=box1).json()
    redrawn = c.post(f"/api/projects/{f}/images/{fi}/outline/box", json={**box1, "y0": int(sy.min()) - 5, "replace": True}).json()
    back = c.post(f"/api/projects/{f}/images/{fi}/outline/undo").json()
    assert redrawn["box"] != first["box"] and back["box"] == first["box"] and back["polygons"] == first["polygons"]
    # eraser on saved objects (nothing being outlined): exactly the painted pixels go, hidden objects are left alone,
    # an object erased completely is removed; Undo brings each back as it was
    c.post(f"/api/projects/{f}/images/{fi}/outline/reset")
    saved_url, erase_url = f"/api/projects/{f}/images/{fi}/annotations", f"/api/projects/{f}/images/{fi}/erase"
    a0 = c.get(saved_url).json()[0]
    x0, y0, w0, h0 = a0["bbox"]
    across = dict(points=[[x0 - 5, y0 + h0 // 2], [x0 + w0 + 5, y0 + h0 // 2]], radius=3)
    assert c.post(erase_url, json={**across, "skip": [a0["id"]]}).json()["changed"] == 0  # hidden: untouched
    assert c.post(erase_url, json=across).json() == dict(changed=1, removed=0)
    a1 = c.get(saved_url).json()[0]
    assert a1["erased"] and a1["area"] < a0["area"] and len(a1["polygons"]) == len(a0["polygons"]) + 1  # split, both halves kept
    undo_url = f"/api/projects/{f}/images/{fi}/saved/undo"
    mask_px = lambda: int((main.np.array(main.Image.open(main.DATA / f / "masks" / f"{a0['id']}.png")) > 0).sum())  # the file, not just the list
    c.post(undo_url)
    assert c.get(saved_url).json()[0] == a0 and mask_px() == a0["area"]
    assert c.post(erase_url, json=dict(points=[[x0 + w0 // 2, y0 + h0 // 2]], radius=5000)).json()["removed"] == 1
    assert not c.get(saved_url).json() and c.post(undo_url).json()["restored"] == 1
    assert c.get(saved_url).json() == [a0] and mask_px() == a0["area"] and c.post(undo_url).json()["restored"] == 0
    c.delete(f"/api/projects/{f}/annotations/{a0['id']}")  # delete at once, Undo brings it back with its files
    assert not c.get(saved_url).json() and c.post(undo_url).json()["restored"] == 1
    assert c.get(saved_url).json() == [a0] and (main.DATA / f / "masks" / f"{a0['id']}.png").exists()
    # numbers per image and label: a delete leaves a gap (nothing is renumbered) and Undo right after brings the object
    # back with its number; once something else is saved that Undo is over (the page no longer offers it), so numbers
    # count on from the highest still in use, and with every one deleted they start again at 1
    nums = lambda: [(a["type"], a["num"]) for a in c.get(saved_url).json()]
    ids = lambda: [a["id"] for a in c.get(saved_url).json()]  # noqa: E731
    for p in again[:2]:
        c.post(saved_url, json=dict(type="candle", polygons=p["polygons"], mode="found"))
    assert nums() == [("candle", 1), ("candle", 2), ("candle", 3)]
    c.delete(f"/api/projects/{f}/annotations/{ids()[1]}")
    c.post(undo_url)
    assert nums() == [("candle", 1), ("candle", 2), ("candle", 3)]  # Undo right away
    c.delete(f"/api/projects/{f}/annotations/{ids()[1]}")
    c.post(saved_url, json=dict(type="candle", polygons=again[2]["polygons"], mode="found"))
    assert nums() == [("candle", 1), ("candle", 3), ("candle", 4)]  # the gap stays
    assert c.post(undo_url).json()["restored"] == 0  # that delete's Undo ended with the save
    for aid in ids():
        c.delete(f"/api/projects/{f}/annotations/{aid}")
    c.post(saved_url, json=dict(type="candle", polygons=again[0]["polygons"], mode="found"))
    assert nums() == [("candle", 1)]  # all deleted: counting starts again
    c.post(saved_url, json=dict(type="wick", polygons=again[1]["polygons"], mode="found"))
    assert nums()[-1] == ("wick", 1)  # each label counts on its own
    c.post(f"/api/projects/{f}/types/rename", json=dict(old="wick", new="candle"))
    assert nums() == [("candle", 1), ("candle", 2)]  # a merged label's objects get free numbers
    # the same object saved again (same label, overlap > 50%): a proposal is refused; the person's own outline replaces
    # the saved one in place (same id and number), and Undo brings the old one back
    before = c.get(saved_url).json()
    target = before[0]
    assert c.post(saved_url, json=dict(type="candle", polygons=target["polygons"], mode="found")).status_code == 409
    r = c.post(saved_url, json=dict(type="candle", polygons=target["polygons"], mode="manual")).json()
    assert r["id"] == target["id"] and r["num"] == target["num"] and r["redrawn"] and len(c.get(saved_url).json()) == len(before)
    c.post(undo_url)
    assert c.get(saved_url).json() == before
    main.wjson(main.DATA / f / "annotations.json", [{k: v for k, v in a.items() if k != "num"} for a in main.rjson(main.DATA / f / "annotations.json", [])])
    with TestClient(main.app):  # startup gives objects saved before numbers existed theirs, in list order
        assert nums() == [("candle", k) for k in range(1, len(before) + 1)]
    # YOLO outlines: an object in two pieces is one line (one object), the pieces joined like Ultralytics' converter does
    two = c.post(saved_url, json=dict(type="candle", mode="manual", polygons=[[[5, 5], [40, 5], [40, 40], [5, 40]], [[60, 5], [95, 5], [95, 40], [60, 40]]])).json()
    assert len(two["polygons"]) == 2
    z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{f}/export?format=yolo-seg").content))
    rows = [r for n in z.namelist() if n.startswith("labels/") for r in z.read(n).decode().splitlines()]
    assert len(rows) == len(c.get(saved_url).json())  # one row per saved object, not per piece
    # instructions: saved with the project, capped at 5000 characters
    c.post(f"/api/projects/{f}/instructions", json=dict(text="candle: include the wick" + "x" * 6000))
    ins = c.get(f"/api/projects/{f}").json()["instructions"]
    assert ins.startswith("candle: include the wick") and len(ins) == 5000
    readme = zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{f}/export").content)).read("README.txt").decode()
    assert "Labeling instructions:\ncandle: include the wick" in readme  # the rules travel with the dataset
print("app test ok")
