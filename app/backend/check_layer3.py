"""Layer 3 inside the app: one product's defects replayed through the app's own API, as a person would work: photos in
a random order, each defect outlined (VisA's own outline, as a drawn polygon), layer 3 suggests, then the true type
is saved. Checks that the app reproduces the experiment (experiments/layer3-choice: the queue, 50 orders) and shows
the per-type pre-selection at work (a type is pre-selected only while its own suggestions are right >= 70%).
Needs data/VisA (experiments/layer1-head-to-head/run.py fetch).
  python check_layer3.py [product]      # default pcb4, the experiment's weakest product
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["DATA_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).parent))
from fastapi.testclient import TestClient  # noqa: E402

import ai  # noqa: E402
import main  # noqa: E402

run = ai.run
product = sys.argv[1] if len(sys.argv) > 1 else "pcb4"
cases = [c for c in run.cases(run.DATA, {"skipped": 0}, products={product}) if c[2]]
rng = np.random.default_rng(0)
rows = []
with TestClient(main.app) as c:
    pid = c.post("/api/projects", json=dict(name=product)).json()["id"]  # no types: they arrive with the labels
    files = [("files", (path.name, path.read_bytes(), "image/jpeg")) for _, path, _ in cases]
    ids = {i["name"]: i["id"] for i in c.post(f"/api/projects/{pid}/images", files=files).json()["images"]}
    for pos, k in enumerate(rng.permutation(len(cases))):
        _, path, regs = cases[k]
        base = f"/api/projects/{pid}/images/{ids[path.name]}"
        for r in rng.permutation(len(regs)):
            name, gt = regs[r]
            polys = ai.polygons(gt)
            s = c.post(f"{base}/suggest", json=dict(polygons=polys)).json()
            top = s["ranked"][0]["type"] if s["ranked"] and s["ranked"][0]["score"] is not None else None
            c.post(f"{base}/annotations", json=dict(type=name, polygons=polys, suggested=top, preselected=s["preselect"],
                                                    mode="replay"))
            rows.append(dict(photo=path.stem, region=int(r), pos=pos, defect=name, top=top, pre=s["preselect"],
                             ms=s["ms"], first=not any(x["defect"] == name for x in rows), flag=s.get("new_type", False)))
R = pd.DataFrame(rows)
assert not R.duplicated(["photo", "region"]).any()
new = R[R["first"] & R.top.notna()]  # first of its type: the app still suggests (always wrong); the experiment skipped these
print(f"first of their type: {int(R['first'].sum())} defects; got a (wrong) suggestion: {len(new)}, "
      f"of which pre-selected: {int(new.pre.notna().sum())}, flagged 'maybe a new type?': {int(new.flag.sum())}")
print(f"  saved types flagged 'maybe a new type?' (false): {R[~R['first'] & R.top.notna()].flag.mean():.1%}")
R = R[~R["first"]]  # like-for-like with the experiment from here on
shown = R[R.top.notna()]
right = shown.top == shown.defect
per_type = right.groupby(shown.defect).mean()
pre = R[R.pre.notna()]
exp = pd.read_csv(run.ROOT / "experiments/layer3-choice/queue_scores.csv")
e = exp[(exp.scope == product) & (exp.outline == "visa") & (exp.measure == "shown")].iloc[0]
print(f"{product}: {len(R)} defects, {R.defect.nunique()} types, one random photo order, median suggestion {R.ms.median():.0f} ms")
print(f"  no suggestion possible (first of its type): {R.top.isna().mean():.1%}")
print(f"  shown suggestions right: {right.mean():.1%} (experiment, 50 orders: {e.dino_acc:.1%})")
print(f"  per type (balanced): {per_type.mean():.1%} (experiment: {e.dino_bal:.1%})")
print(f"  pre-selected: {len(pre)} of {len(shown)} shown suggestions ({len(pre) / len(shown):.0%}); "
      f"right {np.mean(pre.pre == pre.defect):.1%}  (all shown suggestions: {right.mean():.1%})")
print(pd.DataFrame({"defects": R.defect.value_counts(), "suggestion right": per_type.round(2),
                    "times pre-selected": pre.pre.value_counts(),  # by the type pre-selected
                    "pre-selected right": (pre.pre == pre.defect).groupby(pre.pre).mean().round(2)})
      .fillna(0).astype({"defects": int, "times pre-selected": int}).to_string())
