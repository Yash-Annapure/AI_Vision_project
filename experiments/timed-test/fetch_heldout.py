"""Fetch the two VisA products held out from every decision (fryum, pipe_fryum): stream the VisA tar and keep only
their defect images and masks in data/VisA (as layer1-head-to-head's fetch does for the other ten; no 1.9 GB file on
disk). For the timed test's defect set (decided 2026-11-30: the first sets came from the products our zoom and
first-click settings were tuned on). Run: python experiments/timed-test/fetch_heldout.py (repo root)"""
import re
import tarfile
import time
import urllib.request
from pathlib import Path

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
out = Path(__file__).resolve().parents[2] / "data" / "VisA"
want = re.compile(r"(?:^|/)(fryum|pipe_fryum)/Data/(Images|Masks)/Anomaly/(\d+)\.(JPG|png)$")
safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
kept, t0 = 0, time.time()
with urllib.request.urlopen(URL) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
    for m in tar:
        hit = want.search(m.name)
        if not hit or not m.isfile():
            continue
        m.name = f"{hit[1]}/Data/{hit[2]}/Anomaly/{hit[3]}.{hit[4]}"
        tar.extract(m, out, **safe)
        kept += 1
        if kept % 50 == 0:
            print(f"{kept} files, {time.time() - t0:.0f} s", flush=True)
print(f"kept {kept} files in {out} ({time.time() - t0:.0f} s)", flush=True)
