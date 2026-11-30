"""Create the two timed-test projects in the running app (http://127.0.0.1:8000), each with its rule written into the
project instructions (one rule per dataset, the same with AI on or off; decided 2026-11-30):
everyday photos: COCO-style, Whole objects; VisA defects: MVTec/VisA-style, Small details.
Run: python experiments/timed-test/make_projects.py [everyday_20 | visa_10 | visa_10_r2 | visa_10_heldout] (repo root, app running; names pick which)
"""
import sys
from pathlib import Path

import requests

base = "http://127.0.0.1:8000/api"
data = Path(__file__).resolve().parents[2] / "data" / "timed_test"
PROJECTS = [
    ("Timed test: everyday photos", "everyday_20", [], "whole",
     "Rule for this test (COCO-style; the same on every image, AI on or off):\n"
     "- Outline every object you can name that is at least about 32 px across (a thumbnail at 100% zoom). Skip smaller ones.\n"
     "- Things, not surfaces: skip sky, road, grass, wall, water, floor.\n"
     "- Each object on its own: two people are two objects. More than 10 alike in a group: outline 10, skip the rest.\n"
     "- Partly hidden: outline the visible part if you can still tell what it is.\n"
     "- Labels: a plain name (person, car, chair); reuse a label that fits.\n"
     "- Follow the edge closely, but don't chase single pixels.\n"
     "- When every object is saved: Done (N)."),
    ("Timed test: VisA defects (small details)", "visa_10", ["defect"], "small",
     "Rule for this test (MVTec AD / VisA style; the same on every image, AI on or off):\n"
     "- Find and outline every defect, however small: scratches, cracks, chips, spots, bubbles, melted or bent parts, missing pieces. Zoom in.\n"
     "- Pixel-exact: follow the defect's own edge; leave out the good surface around it.\n"
     "- Separate defects are separate objects, all labelled defect.\n"
     "- With AI on: the Find buttons don't find defects (tested, experiments/proposals-look): use Click or Box.\n"
     "- When every defect is saved: Done (N)."),
    ("Timed test: VisA defects (small details)", "visa_10_r2", ["defect"], "small",
     "Rule for this test (MVTec AD / VisA style; the same on every image, AI on or off):\n"
     "- Find and outline every defect, however small: scratches, cracks, chips, spots, bubbles, melted or bent parts, missing pieces. Zoom in.\n"
     "- Pixel-exact: follow the defect's own edge; leave out the good surface around it.\n"
     "- Separate defects are separate objects, all labelled defect.\n"
     "- With AI on: the Find buttons don't find defects (tested, experiments/proposals-look): use Click or Box.\n"
     "- When every defect is saved: Done (N)."),
    ("Timed test: VisA defects (small details)", "visa_10_heldout", ["defect"], "small",
     "Rule for this test (MVTec AD / VisA style; the same on every image, AI on or off):\n"
     "- Find and outline every defect, however small: scratches, cracks, chips, spots, bubbles, melted or bent parts, missing pieces. Zoom in.\n"
     "- Pixel-exact: follow the defect's own edge; leave out the good surface around it.\n"
     "- Separate defects are separate objects, all labelled defect.\n"
     "- With AI on: the Find buttons don't find defects (tested, experiments/proposals-look): use Click or Box.\n"
     "- When every defect is saved: Done (N)."),
]
for name, folder, labels, detail, rule in [p for p in PROJECTS if p[1] in sys.argv[1:] or len(sys.argv) == 1]:
    pid = requests.post(f"{base}/projects", json=dict(name=name, types=labels, detail=detail)).json()["id"]
    requests.post(f"{base}/projects/{pid}/instructions", json=dict(text=rule)).raise_for_status()
    files = sorted((data / folder).glob("*.*"))
    for f in files:  # one request per image: the app checks each for duplicates and converts odd formats
        requests.post(f"{base}/projects/{pid}/images", files={"files": (f.name, f.read_bytes(), "image/jpeg")}).raise_for_status()
    p = requests.get(f"{base}/projects/{pid}").json()
    print(f"{name}: id {pid}, {len(p['images'])} of {len(files)} images, detail {p['detail']}, labels {p['types']}")
