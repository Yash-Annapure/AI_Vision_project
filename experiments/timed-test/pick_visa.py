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
from pathlib import Path

import numpy as np

repo = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("h2h", repo / "experiments" / "layer1-head-to-head" / "run.py")
h2h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h2h)
visa, out = repo / "data" / "VisA", repo / "data" / "timed_test" / "visa_10"

by_product = collections.defaultdict(list)
for product, path, regions in h2h.cases(visa, collections.Counter()):
    if 1 <= len(regions) <= 3:
        by_product[product].append(dict(product=product, image=path.name, file=f"{product}_{path.name}",
                                        regions=[dict(type=t, px=int(m.sum())) for t, m in regions]))
picked = []
for product, rows in sorted(by_product.items()):
    area = np.array([sum(r["px"] for r in x["regions"]) for x in rows])
    k = int(np.argmin(np.abs(area - np.median(area))))
    picked.append(rows[k])
    print(f"{product:11s} {rows[k]['image']}  {len(rows):3d} candidates, median area {np.median(area):7.0f} px, picked "
          f"{area[k]:6d} px: {[(r['type'], r['px']) for r in rows[k]['regions']]}")
assert len({p["file"] for p in picked}) == len(picked)
json.dump(dict(rule=__doc__.split("\n")[0:3], images=picked), open(Path(__file__).parent / "visa.json", "w"), indent=1)
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
for p in picked:
    shutil.copy2(visa / p["product"] / "Data" / "Images" / "Anomaly" / p["image"], out / p["file"])
print(len(picked), "images copied to", out)
