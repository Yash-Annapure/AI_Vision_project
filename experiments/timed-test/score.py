"""How accurate the timed test's outlines are, per mode: the person's saved outlines against the ground truth (COCO
val2017 outlines, or VisA's defect masks as regions like layer1-head-to-head). Each saved outline is paired with at
most one ground-truth object, best IoU first; an object counts as found at IoU >= 0.5. Only objects the rule asks for
count (COCO: 32 x 32 px or more; VisA: every defect region); saved outlines with no partner are counted as extra
(COCO doesn't outline trees, signs' poles, small objects...). Warm-up images are left out, as in the app's report.
Without a test (test.json), all images form one group (used to check this script on the test bench's projects).

Run: python experiments/timed-test/score.py <project id> coco|visa [app_data folder]   (repo root, the app's .venv)
Writes results/<project id>_accuracy.md and .csv here.
"""
import collections
import csv
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

repo = Path(__file__).resolve().parents[2]
pid, source = sys.argv[1], sys.argv[2]
d = Path(sys.argv[3] if len(sys.argv) > 3 else repo / "app_data") / "projects" / pid
BIG, HIT = 32 * 32, 0.5


def rjson(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def coco_truth():
    coco = json.loads(zipfile.ZipFile(repo / "data" / "coco" / "annotations_trainval2017.zip").read("annotations/instances_val2017.json"))
    by_name, cats = {i["file_name"]: i for i in coco["images"]}, {c["id"]: c["name"] for c in coco["categories"]}
    objs = collections.defaultdict(list)
    for a in coco["annotations"]:
        objs[a["image_id"]].append(a)

    def truth(name, w, h):
        out = []
        for a in objs[by_name[name]["id"]]:
            assert not a["iscrowd"], f"crowd region in {name}: the photos were picked without them"
            m = Image.new("L", (w, h))
            for poly in a["segmentation"]:
                ImageDraw.Draw(m).polygon(poly, fill=1)
            out.append((str(a["id"]), cats[a["category_id"]], np.array(m, bool), a["area"] >= BIG))
        return out
    return truth


def visa_truth():
    spec = importlib.util.spec_from_file_location("h2h", repo / "experiments" / "layer1-head-to-head" / "run.py")
    h2h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h2h)
    h2h.HELD_OUT = set()  # the held-out products are scored too (the timed test's defect set)

    def truth(name, w, h):
        product, stem = name.rsplit("_", 1)
        ((_, _, regions),) = list(h2h.cases(repo / "data" / "VisA", collections.Counter(), only={Path(stem).stem}, products={product}))
        return [(f"{product}/{Path(stem).stem}/{k}", t, m, True) for k, (t, m) in enumerate(regions)]
    return truth


truth = dict(coco=coco_truth, visa=visa_truth)[source]()
proj, images, anns, test = (rjson(d / f, None) for f in ("project.json", "images.json", "annotations.json", "test.json"))
plan = {x["id"]: x for x in test["images"]} if test else {i["id"]: dict(mode="all", warmup=False) for i in images}
rows = []
for img in images:
    if img["id"] not in plan:
        continue
    mode, warm = plan[img["id"]]["mode"], plan[img["id"]]["warmup"]
    gt = truth(img["name"], img["width"], img["height"])
    saved = [(a, np.array(Image.open(d / "masks" / f"{a['id']}.png")) > 0) for a in anns if a["image"] == img["id"]]
    assert all(m.shape == (img["height"], img["width"]) for _, _, m, _ in gt), img["name"]
    iou = np.zeros((len(gt), len(saved)))
    for gi, (_, _, g, _) in enumerate(gt):
        for si, (_, s) in enumerate(saved):
            iou[gi, si] = (g & s).sum() / max((g | s).sum(), 1)
    partner = {}
    for gi, si in sorted(np.ndindex(iou.shape), key=lambda ix: -iou[ix]):
        if iou[gi, si] >= HIT and gi not in partner and si not in partner.values():
            partner[gi] = si
    base = dict(image=img["name"], mode=mode, warmup=warm)
    for gi, (gid, label, g, in_rule) in enumerate(gt):
        si = partner.get(gi)
        rows.append(dict(base, kind="truth", key=gid, label=label, px=int(g.sum()), in_rule=in_rule, iou=round(float(iou[gi].max(initial=0)), 3),
                         found=si is not None, by=saved[si][0]["mode"] if si is not None else ""))
    for si, (a, s) in enumerate(saved):
        if si not in partner.values():
            rows.append(dict(base, kind="extra", key=a["id"], label=a["type"], px=int(s.sum()), in_rule="", iou=round(float(iou[:, si].max(initial=0)), 3),
                             found="", by=a["mode"]))
keys = [(r["image"], r["kind"], r["key"]) for r in rows]
assert len(keys) == len(set(keys)), "duplicate keys"

lines = [f"# Accuracy: {proj['name']}", "", f"Saved outlines against the {'COCO val2017' if source == 'coco' else 'VisA'} ground truth; found = IoU >= {HIT}; "
         f"objects the rule asks for: {'32 x 32 px or more' if source == 'coco' else 'every defect region'}; warm-up images left out.", "",
         "| | " + " | ".join(m for m in ("manual", "ai", "all") if any(r["mode"] == m for r in rows)) + " |", "|---|" + "---|" * len({r["mode"] for r in rows})]
modes = [m for m in ("manual", "ai", "all") if any(r["mode"] == m for r in rows)]
stats = {}
for m in modes:
    t = [r for r in rows if r["mode"] == m and not r["warmup"] and r["kind"] == "truth" and r["in_rule"]]
    f = [r["iou"] for r in t if r["found"]]
    small = [r for r in rows if r["mode"] == m and not r["warmup"] and r["kind"] == "truth" and not r["in_rule"] and r["found"]]
    extra = [r for r in rows if r["mode"] == m and not r["warmup"] and r["kind"] == "extra"]
    stats[m] = {"Objects the rule asks for": len(t), "Found (IoU >= 0.5)": f"{len(f)} ({100 * len(f) / max(len(t), 1):.0f}%)",
                "IoU of found objects, median": f"{np.median(f):.2f}" if f else "–", "IoU of found objects, mean": f"{np.mean(f):.2f}" if f else "–",
                "Found ones from AI suggestions": sum(r["by"] in ("proposal", "found", "everything") for r in t if r["found"]),
                "Smaller objects outlined too": len(small), "Extra outlines (no ground-truth partner)": len(extra)}
for name in stats[modes[0]]:
    lines.append(f"| {name} | " + " | ".join(str(stats[m][name]) for m in modes) + " |")
out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)
(out / f"{pid}_accuracy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
with open(out / f"{pid}_accuracy.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("\n".join(lines))
