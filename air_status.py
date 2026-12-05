"""Freestyle training progress, from logs/air/worker_*.json (totals since the workers last started).

    .venv\Scripts\python.exe air_status.py
"""
import glob
import json
import os

files = glob.glob(os.path.join("logs", "air", "worker_*.json"))
if not files:
    raise SystemExit("no freestyle logs yet")
agg = {}
for f in files:
    try:
        data = json.load(open(f))
    except (OSError, ValueError):
        continue
    for name, d in data.items():
        a = agg.setdefault(name, {"level": []})
        a["level"].append(d.pop("level"))
        for k, v in d.items():
            a[k] = a.get(k, 0) + v
print("%d workers" % len(files))
print("%-18s %6s %9s %7s %14s %16s %9s %18s %16s" % ("stage", "level", "attempts", "goals", "resets/attempt",
                                                     "resets per goal", "3 resets", "setups from ground", "all 3 touches"))
for name, a in agg.items():
    n, g = max(1, a["episodes"]), a["goals"]
    setups = "%.1f%%" % (100 * a["setups"] / a["ground"]) if a.get("ground") else "-"
    touched = "%.1f%%" % (100 * a["touch_done"] / a["touch_wanted"]) if a.get("touch_wanted") else "-"
    print("%-18s %6.2f %9d %6.1f%% %14.2f %16s %8.2f%% %18s %16s" % (name, sum(a["level"]) / len(a["level"]), a["episodes"],
          100 * g / n, a["resets"] / n, "%.2f" % (a["resets_in_goals"] / g) if g else "-", 100 * a["chains3"] / n, setups,
          touched))
