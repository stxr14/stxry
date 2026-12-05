"""Evaluate a checkpoint in the simulator: per-drill success, mechanic-specific stats, and recorded rollouts.

    .venv\\Scripts\\python.exe eval_policy.py [checkpoint_dir] [--episodes 30] [--record 2]

Writes eval_out/summary.json and eval_out/rollouts_<drill>.json (positions per step, for rendering).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from freestyle.env import build_env
from freestyle.drills import ALL_DRILLS
from rlgym_ppo.ppo.discrete_policy import DiscreteFF

p = argparse.ArgumentParser()
p.add_argument("checkpoint", nargs="?", default=None)
p.add_argument("--episodes", type=int, default=30)
p.add_argument("--record", type=int, default=2)
p.add_argument("--levels", default="0.0,0.5")
p.add_argument("--only", default=None)
a = p.parse_args()

torch.set_num_threads(2)
ckpt = a.checkpoint
if ckpt is None:
    dirs = [d for d in glob.glob(os.path.join("checkpoints", "mixed", "*")) if os.path.isdir(d)]
    ckpt = max(dirs, key=lambda d: int(os.path.basename(d)))
print("checkpoint:", ckpt)

env0 = build_env("mixed")
obs_dim = len(env0.reset()[0])
policy = DiscreteFF(obs_dim, 90, (1024, 1024, 512, 512), "cpu")
policy.load_state_dict(torch.load(os.path.join(ckpt, "PPO_POLICY.pt"), map_location="cpu"))
policy.eval()

os.makedirs("eval_out", exist_ok=True)
names = [d.name for d in (c() for c in ALL_DRILLS)] + ["play"]
if a.only:
    names = a.only.split(",")
levels = [float(x) for x in a.levels.split(",")]
summary = {}


def run(name, level):
    holder = []
    env = build_env("mixed", manager_out=holder)
    mgr = holder[0]
    if name == "play":
        mgr.p_play = 1.0
    else:
        mgr.force(name, level=level)
    res = {"episodes": 0, "success": 0, "ret_blue": [], "steps": [], "extra": {}}
    rollouts = []
    for ep in range(a.episodes):
        obs = env.reset()
        done, ret, t = False, 0.0, 0
        rec = []
        while not done:
            acts = []
            with torch.no_grad():
                for o in obs:
                    act, _ = policy.get_action(np.asarray(o, dtype=np.float32))
                    acts.append(int(np.asarray(act).reshape(-1)[0]))
            obs, r, done, info = env.step(acts)
            ret += float(r[0]) if isinstance(r, (list, tuple, np.ndarray)) else float(r)
            t += 1
            if ep < a.record:
                st = info["state"]
                rec.append({"ball": [round(float(x)) for x in st.ball.position],
                            "cars": [[round(float(x)) for x in pl.car_data.position] +
                                     [round(float(x), 2) for x in pl.car_data.up()] for pl in st.players],
                            "boost": [round(float(pl.boost_amount), 2) for pl in st.players]})
        res["episodes"] += 1
        hist = mgr.hist.get(name)
        if name != "play" and hist:
            res["success"] = sum(hist)
        res["ret_blue"].append(ret)
        res["steps"].append(t)
        for k, v in mgr.ctx.items():
            if k in ("blue0", "orange0") or isinstance(k, tuple):
                continue
            if isinstance(v, (int, float, bool)):
                res["extra"].setdefault(k, []).append(float(v))
        if rec:
            rollouts.append(rec)
    out = {"success_rate": (res["success"] / max(1, len(mgr.hist.get(name, [])))) if name != "play" else None,
           "avg_return": float(np.mean(res["ret_blue"])), "avg_steps": float(np.mean(res["steps"])),
           "extra_mean_over_episodes": {k: round(float(np.sum(v)) / res["episodes"], 3) for k, v in res["extra"].items()}}
    return out, rollouts


for name in names:
    for level in (levels if name != "play" else [0.0]):
        out, rolls = run(name, level)
        key = f"{name}@{level}"
        summary[key] = out
        print(f"{key:28s} success={out['success_rate']} ret={out['avg_return']:.1f} steps={out['avg_steps']:.0f} extra={out['extra_mean_over_episodes']}")
        if rolls:
            with open(os.path.join("eval_out", f"rollouts_{name}_{level}.json"), "w") as f:
                json.dump(rolls, f)
with open(os.path.join("eval_out", "summary.json"), "w") as f:
    json.dump({"checkpoint": ckpt, "results": summary}, f, indent=1)
