"""Pick the defect images for the small-details timed test: one per VisA product on disk (10), the one with 1-3 defect
regions whose total defect area is closest to the product's median among such images (a typical defect: neither
near-invisible nor huge). Regions as in layer1-head-to-head (connected parts per defect type, at least 16 px).
Writes visa.json here and copies the images to data/timed_test/visa_10 as <product>_<name>.JPG (names repeat across
products). Run: python experiments/timed-test/pick_visa.py (repo root, the app's .venv)
"""
import collections
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

repo = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("h2h", repo / "experiments" / "layer1-head-to-head" / "run.py")
h2h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h2h)
# rank 2 (asked 2026-11-30): the next most typical image per product, for a second run after the first ran without the test
# "heldout" (decided 2026-11-30): fryum and pipe_fryum, held out from every decision (the zoom and first-click settings
# were tuned on the other ten), 5 typical images each (the 5 closest to the median area)
HELD = sys.argv[1:] == ["heldout"]
RANK = 1 if HELD else int(sys.argv[1]) if len(sys.argv) > 1 else 1
suffix = "_heldout" if HELD else "" if RANK == 1 else f"_r{RANK}"
if HELD:
    h2h.HELD_OUT = set()
visa, out = repo / "data" / "VisA", repo / "data" / "timed_test" / f"visa_10{suffix}"

by_product = collections.defaultdict(list)
for product, path, regions in h2h.cases(visa, collections.Counter(), products={"fryum", "pipe_fryum"} if HELD else None):
    if 1 <= len(regions) <= 3:
        by_product[product].append(dict(product=product, image=path.name, file=f"{product}_{path.name}",
                                        regions=[dict(type=t, px=int(m.sum())) for t, m in regions]))
picked = []
for product, rows in sorted(by_product.items()):
    area = np.array([sum(r["px"] for r in x["regions"]) for x in rows])
    order = np.argsort(np.abs(area - np.median(area)), kind="stable")
    for k in (order[:5] if HELD else order[RANK - 1:RANK]):
      picked.append(rows[k])
      print(f"{product:11s} {rows[k]['image']}  {len(rows):3d} candidates, median area {np.median(area):7.0f} px, picked "
            f"{area[k]:6d} px: {[(r['type'], r['px']) for r in rows[k]['regions']]}")
assert len({p["file"] for p in picked}) == len(picked)
json.dump(dict(rule=__doc__.split("\n")[0:3], images=picked), open(Path(__file__).parent / f"visa{suffix}.json", "w"), indent=1)
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
for p in picked:
    shutil.copy2(visa / p["product"] / "Data" / "Images" / "Anomaly" / p["image"], out / p["file"])
print(len(picked), "images copied to", out)
