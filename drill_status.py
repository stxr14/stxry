"""Summarise drill progress across all training workers (reads logs/drills/worker_*.json).

    .venv\\Scripts\\python.exe drill_status.py
"""
import glob
import json
import os

import numpy as np

files = glob.glob(os.path.join("logs", "drills", "worker_*.json"))
if not files:
    raise SystemExit("no drill logs yet (they appear after ~20 drill episodes per worker)")
agg = {}
for f in files:
    try:
        data = json.load(open(f))
    except (OSError, ValueError):
        continue
    for name, d in data.items():
        a = agg.setdefault(name, {"levels": [], "succ": [], "eps": 0})
        a["levels"].append(d["level"])
        if d["recent_success"] is not None:
            a["succ"].append(d["recent_success"])
        a["eps"] += d["episodes"]
print(f"{len(files)} workers reporting")
print(f"{'drill':22s} {'avg level':>9s} {'recent success':>15s} {'episodes':>9s}")
for name, a in sorted(agg.items()):
    succ = f"{np.mean(a['succ']):.2f}" if a["succ"] else "n/a"
    print(f"{name:22s} {np.mean(a['levels']):9.2f} {succ:>15s} {a['eps']:9d}")
