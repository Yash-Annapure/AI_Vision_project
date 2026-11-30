"""Pick 30 varied photos for the timed test from the 60 everyday photos (COCO val2017) in data/timed_test/everyday_60.

Left out first (they would decide the test's time on their own): COCO crowd photos, photos with more than 12 objects,
and photos with no object of at least 32 x 32 px (nothing worth outlining). Then, one at a time, the photo that adds
the most COCO categories not yet in the set; ties go to the photo least like any picked one by look (DINOv2 features of
the whole photo, the app's own layer 3 model). Compared: picking by look alone (farthest-point, --look) and 2,000
random sets of 30 from the same photos, on categories covered, look-alike pairs and objects.
Writes photos.json here and copies the photos to data/timed_test/everyday_30.

Run: python experiments/timed-test/pick.py   (from the repo root, with the app's .venv)
"""
import collections
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "app" / "backend"))
import ai  # noqa: E402

N, MAX_OBJECTS, BIG, TWIN = 30, 12, 32 * 32, 0.8  # TWIN: cosine similarity above which two photos look alike
src, out = repo / "data" / "timed_test" / "everyday_60", repo / "data" / "timed_test" / "everyday_30"
coco = json.loads(zipfile.ZipFile(repo / "data" / "coco" / "annotations_trainval2017.zip").read("annotations/instances_val2017.json"))
cats = {c["id"]: c["name"] for c in coco["categories"]}
imgs = {i["file_name"]: i for i in coco["images"]}
anns = collections.defaultdict(list)
for a in coco["annotations"]:
    anns[a["image_id"]].append(a)

info = {}
for p in sorted(src.glob("*.jpg")):
    a = anns[imgs[p.name]["id"]]
    objs = [x for x in a if not x["iscrowd"]]
    info[p.name] = dict(crowd=any(x["iscrowd"] for x in a), objects=len(objs), big=sum(x["area"] >= BIG for x in objs),
                        cats=sorted({cats[x["category_id"]] for x in objs}))
out_why = {n: ("crowd" if i["crowd"] else f"{i['objects']} objects" if i["objects"] > MAX_OBJECTS else "nothing 32 px or bigger" if not i["big"] else None)
           for n, i in info.items()}
names = [n for n, why in out_why.items() if why is None]
print(f"{len(info)} photos; left out {len(info) - len(names)}:", {n[6:12]: w for n, w in out_why.items() if w})

feats = []
for n in names:
    rgb = np.array(Image.open(src / n).convert("RGB"))
    feats.append(ai.embed(rgb, np.ones(rgb.shape[:2], bool)))
F = np.stack(feats)
F /= np.linalg.norm(F, axis=1, keepdims=True)
sim = F @ F.T

def by_look():  # farthest-point: each next photo the least like any picked one
    chosen = [int(np.argmax(sim.mean(1)))]  # the most typical photo first
    while len(chosen) < N:
        chosen.append(int(np.argmin(sim[:, chosen].max(1) + np.isin(np.arange(len(names)), chosen) * 9)))
    return chosen


def by_content():  # most categories not yet in the set; ties go to the photo least like any picked one
    chosen, seen = [], set()
    while len(chosen) < N:
        rest = [k for k in range(len(names)) if k not in chosen]
        near = {k: sim[k, chosen].max() if chosen else 0 for k in rest}
        k = max(rest, key=lambda k: (len(set(info[names[k]]["cats"]) - seen), -near[k]))
        chosen.append(k)
        seen |= set(info[names[k]]["cats"])
    return chosen


def score(idx):
    return (len({c for k in idx for c in info[names[k]]["cats"]}), sum(sim[a, b] > TWIN for a in idx for b in idx if a < b),
            sum(sim[a, b] > 0.7 for a in idx for b in idx if a < b), sum(info[names[k]]["objects"] for k in idx))


rng = np.random.default_rng(0)
rand = np.array([score(rng.choice(len(names), N, replace=False)) for _ in range(2000)])
spread = lambda j: f"{np.median(rand[:, j]):.0f} ({np.percentile(rand[:, j], 5):.0f}-{np.percentile(rand[:, j], 95):.0f})"
print(f"categories in all {len(names)}: {len({c for n in names for c in info[n]['cats']})}; columns: categories, pairs > {TWIN}, pairs > 0.7, objects")
print("random 30 (median, 5-95%):", ", ".join(spread(j) for j in range(4)))
for way in (by_look, by_content):
    print(f"{way.__name__}:", score(way()))
chosen = (by_content if "--look" not in sys.argv else by_look)()
pairs = sorted(((sim[a, b], names[a][6:12], names[b][6:12]) for a in range(len(names)) for b in range(a + 1, len(names))), reverse=True)[:6]
print("most alike pairs among all:", [(f"{s:.2f}", a, b, "both picked" if {a, b} <= {names[k][6:12] for k in chosen} else "") for s, a, b in pairs])

picked = sorted(names[k] for k in chosen)
print(f"objects in the 30: {sum(info[n]['objects'] for n in picked)} ({sum(info[n]['big'] for n in picked)} of 32 px or bigger)")
json.dump(dict(rule=__doc__.split("\n\n")[1], photos=[dict(file=n, **info[n]) for n in picked],
               left_out={n: w for n, w in out_why.items() if w}), open(Path(__file__).parent / "photos.json", "w"), indent=1)
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
for n in picked:
    shutil.copy2(src / n, out / n)
print("copied to", out)

# cut to 20 (asked 2026-11-30: the manual half of 30 would take too long): from the 30, the most new categories per
# object to outline (32 px or more), ties to fewer objects; compared: most new categories (44, 67 objects), fewest
# objects (33 categories, 52 objects); this keeps 44 categories with 65 objects
photos, chosen, seen = [dict(file=n, **info[n]) for n in picked], [], set()
while len(chosen) < 20:
    p = max((p for p in photos if p not in chosen), key=lambda p: (len(set(p["cats"]) - seen) / p["big"], -p["big"]))
    chosen.append(p)
    seen |= set(p["cats"])
print(f"the 20: {len(seen)} categories, {sum(p['objects'] for p in chosen)} objects ({sum(p['big'] for p in chosen)} of 32 px or more)")
json.dump(dict(rule="the 30 cut to 20: most new categories per object of 32 px or more, ties to fewer objects", photos=sorted(chosen, key=lambda p: p["file"])),
          open(Path(__file__).parent / "photos_20.json", "w"), indent=1)
out20 = out.parent / "everyday_20"
shutil.rmtree(out20, ignore_errors=True)
out20.mkdir()
for p in chosen:
    shutil.copy2(src / p["file"], out20 / p["file"])
print("copied to", out20)
