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

# per object = total active time / objects over the timed images, with ranges from resampling images (accepting several
# AI suggestions in a row gives each about 0 s, so the app's median per object misleads; time per image is unaffected)
def per_obj(xs):
    return sum(a for a, _ in xs) / max(sum(o for _, o in xs), 1)


rng, lines = np.random.default_rng(0), ["# Timed tests: summary", "", "Per object = total active time ÷ objects over the timed images (warm-ups left out); [ ] = 95% range from resampling images (2,000 draws, seed 0).", ""]
fig, axes = plt.subplots(1, max(len(done), 1), figsize=(5.2 * max(len(done), 1), 4.2), squeeze=False)
for ax, (title, rows, s) in zip(axes[0], done):
    key = next(k for k, _, t2 in TESTS if t2 == title)
    imgs = [r for r in csv.DictReader(open(out / f"{key}_images.csv", encoding="utf-8")) if r["warmup"] == "False"]
    by = {m: [(float(r["active_s"]), int(r["objects"])) for r in imgs if r["mode"] == m] for m, _, _ in MODES}
    boot = lambda f: np.percentile([f({m: [v[i] for i in rng.integers(0, len(v), len(v))] for m, v in by.items()}) for _ in range(2000)], [2.5, 97.5]).round(1)
    # the app's own numbers (total time ÷ objects, ranges over images since 2026-11-30), so every file agrees
    po = {m: (round(s[m]["s_per_object"], 1), [round(x, 1) for x in s[m]["s_per_object_ci"]]) for m in by}
    sp, sp_ci = s["speedup_per_object"], [round(x, 1) for x in s["speedup_per_object_ci"]]
    lines += [f"## {title}", "", "| | Manual (AI off) | AI assisted |", "|---|---|---|",
              f"| Timed images | {len(by['manual'])} | {len(by['ai'])} |",
              f"| Total active time | {s['manual']['total_s']:.0f} s | {s['ai']['total_s']:.0f} s |",
              f"| Objects outlined (per image) | {sum(o for _, o in by['manual'])} ({np.mean([o for _, o in by['manual']]):.1f}) | {sum(o for _, o in by['ai'])} ({np.mean([o for _, o in by['ai']]):.1f}) |",
              f"| Seconds per object (total ÷ objects) | {po['manual'][0]} [{po['manual'][1][0]}, {po['manual'][1][1]}] | {po['ai'][0]} [{po['ai'][1][0]}, {po['ai'][1][1]}] |",
              f"| Seconds per image, median [range] | {s['manual']['s_per_image']} {s['manual']['s_per_image_ci']} | {s['ai']['s_per_image']} {s['ai']['s_per_image_ci']} |",
              f"| Clicks per object | {s['manual']['clicks_per_object']} | {s['ai']['clicks_per_object']} |",
              f"| Objects from accepted AI suggestions / rejected | {s['manual']['from_ai']} / {s['manual']['rejected']} | {s['ai']['from_ai']} / {s['ai']['rejected']} |", "",
              f"Speed-up with AI: **{sp}× per object** [{sp_ci[0]}, {sp_ci[1]}]; {s['speedup_per_image']}× per image {s['speedup_per_image_ci']} (per image: median ratio).", ""]
    for x, (m, label, colour) in enumerate(MODES):
        v = np.array([a for a, _ in by[m]])
        ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=30, color=colour, alpha=0.8, edgecolor="white", linewidth=0.5,
                   label=f"{label}: {po[m][0]} s per object")
        if len(v):
            ax.plot([x - 0.25, x + 0.25], [np.median(v)] * 2, color="#222", linewidth=2)
            ax.annotate(f"median {np.median(v):.0f} s", (x + 0.28, np.median(v)), va="center", fontsize=9, color="#222")
    ax.set_xticks([0, 1], [m[1] for m in MODES])
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(0, 1.3 * max(a for xs in by.values() for a, _ in xs))  # room above the dots for the legend
    ax.set_ylabel("active seconds per image")
    ax.set_title(f"{title}\n{sp}× faster per object ({sp_ci[0]}–{sp_ci[1]}), {s['speedup_per_image']}× per image", fontsize=10)
    ax.grid(axis="y", color="#ddd", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
if done:
    fig.suptitle("Timed test: each dot is one timed image (warm-ups left out)", fontsize=11)
    fig.tight_layout()
    fig.savefig(repo / "docs" / "figures" / "timed_test.png", dpi=160)
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("figure: docs/figures/timed_test.png")
