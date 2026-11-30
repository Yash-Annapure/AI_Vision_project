"""Save each finished timed test's report from the running app (results/<name>_report.md, _images.csv, _objects.csv,
_summary.json) and draw the figure for the report: every timed object's active seconds per mode, with the median,
one panel per test. Run after the tests: python experiments/timed-test/results.py (repo root, app running)."""
import csv
import io
import json
from pathlib import Path

import matplotlib
import requests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

base = "http://127.0.0.1:8000/api"
here, repo = Path(__file__).parent, Path(__file__).resolve().parents[2]
TESTS = [("visa", "Timed test: VisA defects (small details)", "VisA defects (small details)"),
         ("everyday", "Timed test: everyday photos", "Everyday photos (whole objects)")]
MODES = [("manual", "Manual (AI off)", "#d98a1a"), ("ai", "AI assisted", "#1f7fbf")]  # the app's chip colours, darkened
out = here / "results"
out.mkdir(exist_ok=True)
projects = {p["name"]: p["id"] for p in requests.get(f"{base}/projects").json()}
done = []
for key, name, title in TESTS:
    pid = projects.get(name)
    rep = requests.get(f"{base}/projects/{pid}/test/report").json() if pid else {}
    if not pid or rep.get("test", {}).get("status") != "finished":
        print(f"{name}: no finished test yet")
        continue
    for fmt, ext in (("md", "report.md"), ("images.csv", "images.csv"), ("objects.csv", "objects.csv")):
        (out / f"{key}_{ext}").write_text(requests.get(f"{base}/projects/{pid}/test/report", params=dict(format=fmt)).text, encoding="utf-8")
    json.dump(dict(project=pid, test=rep["test"]["id"], summary=rep["summary"]), open(out / f"{key}_summary.json", "w"), indent=1)
    rows = list(csv.DictReader(io.StringIO((out / f"{key}_objects.csv").read_text(encoding="utf-8"))))
    s = rep["summary"]
    print(f"{name} ({pid}): " + "; ".join(f"{m} {s[m]['images']} images, {s[m]['objects']} objects, total {s[m]['total_s']} s, "
                                          f"{s[m]['s_per_object']} s/object" for m, _, _ in MODES)
          + f"; speed-up per object {s['speedup_per_object']} {s['speedup_per_object_ci']}, per image {s['speedup_per_image']} {s['speedup_per_image_ci']}")
    done.append((title, rows, s))

if done:
    fig, axes = plt.subplots(1, len(done), figsize=(5.2 * len(done), 4.2), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (title, rows, s) in zip(axes[0], done):
        for x, (m, label, colour) in enumerate(MODES):
            v = np.array([float(r["active_s"]) for r in rows if r["mode"] == m and r["warmup"] == "False"])
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=colour, alpha=0.75, edgecolor="white", linewidth=0.5,
                       label=f"{label}: {len(v)} objects")
            if len(v):
                ax.plot([x - 0.25, x + 0.25], [np.median(v)] * 2, color="#222", linewidth=2)
                ax.annotate(f"median {np.median(v):.1f} s", (x + 0.28, np.median(v)), va="center", fontsize=9, color="#222")
        ax.set_xticks([0, 1], [m[1] for m in MODES])
        ax.set_xlim(-0.6, 1.9)
        ax.set_ylabel("active seconds per object")
        sp, ci = s["speedup_per_object"], s["speedup_per_object_ci"]
        ax.set_title(f"{title}\nspeed-up per object {sp}×" + (f" ({ci[0]}–{ci[1]})" if ci else ""), fontsize=10)
        ax.grid(axis="y", color="#ddd", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Timed test: each dot is one timed object (warm-ups left out)", fontsize=11)
    fig.tight_layout()
    fig.savefig(repo / "docs" / "figures" / "timed_test.png", dpi=160)
    print("figure: docs/figures/timed_test.png")
