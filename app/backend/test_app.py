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
    p = c.post("/api/projects", json=dict(name="pcb4 test", types=["Missing", "Dirt"])).json()
    pid = p["id"]
    files = [("files", (path.name, path.read_bytes(), "image/jpeg")) for _, path, _ in cases[:3]]
    proj = c.post(f"/api/projects/{pid}/images", files=files).json()
    assert len(proj["images"]) == 3
    iid = proj["images"][0]["id"]
    assert c.post(f"/api/projects/{pid}/images/{iid}/open").json()["ok"]  # whole image read ahead in the background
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
    coco = json.loads(z.read("annotations/instances.json"))
    assert len(coco["images"]) == 3 and len(coco["annotations"]) == 2 and len(z.namelist()) == 5
    assert {k["name"] for k in coco["categories"]} >= {name, "Missing"} and "Dirt" not in {k["name"] for k in coco["categories"]}
    for fmt in ("yolo-seg", "yolo-det"):  # one label file per image, values 0-1, classes from data.yaml
        z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{pid}/export?format={fmt}").content))
        labels = [n for n in z.namelist() if n.startswith("labels/")]
        rows = [r.split() for n in labels for r in z.read(n).decode().splitlines()]
        assert len(labels) == 3 and len(rows) >= 2 and "data.yaml" in z.namelist()
        assert all(0 <= float(v) <= 1 for r in rows for v in r[1:]) and all(r[0].isdigit() for r in rows)
        assert fmt == "yolo-seg" or all(len(r) == 5 for r in rows)
    assert c.get(f"/api/projects/{pid}/export?format=xml").status_code == 400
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
print("app test ok")
