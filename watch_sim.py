"""Watch the latest checkpoint play full 1v1s in the simulator (self-play, both cars use the policy) and print what it does wrong.

    .venv\\Scripts\\python.exe watch_sim.py [checkpoint_dir] [--episodes 10] [--argmax]

Per car: boost level, time spent slow / stationary, jumps and flips, touches, hit power, distance to ball, goals.
"""
import argparse
import glob
import os

import numpy as np
import torch

from freestyle.env import build_env
from freestyle.actions import make_lookup_table
from rlgym_ppo.ppo.discrete_policy import DiscreteFF

p = argparse.ArgumentParser()
p.add_argument("checkpoint", nargs="?", default=None)
p.add_argument("--episodes", type=int, default=10)
p.add_argument("--argmax", action="store_true")
a = p.parse_args()
torch.set_num_threads(1)

ckpt = a.checkpoint
if ckpt is None:
    dirs = [d for d in glob.glob(os.path.join("checkpoints", "mixed", "*")) if os.path.isdir(d)]
    ckpt = max(dirs, key=lambda d: int(os.path.basename(d)))
print("checkpoint:", ckpt)
TABLE = make_lookup_table()

holder = []
env = build_env("mixed", manager_out=holder)
mgr = holder[0]
mgr.p_play = 1.0
obs = env.reset()
policy = DiscreteFF(len(obs[0]), 90, (1024, 1024, 512, 512), "cpu")
policy.load_state_dict(torch.load(os.path.join(ckpt, "PPO_POLICY.pt"), map_location="cpu"))
policy.eval()

tot = {}


def cp_z(pl):
    return float(pl.car_data.position[2])


def add(k, v):
    tot.setdefault(k, []).append(v)


for ep in range(a.episodes):
    obs = env.reset()
    mgr.p_play = 1.0
    done, t = False, 0
    S = [dict(boost=[], slow=0, still=0, air=0, jumps=0, flips=0, touches=0, hit=[], dist=[], speed=[], boostact=0, wall=0, hb=0,
              first_touch=None, sup=0, thr_back=0, prev_jump=0, pick=0, bigpick=0, gained=0.0, prev_b=None, wasted=0, airjump=0, groundjump=0, spent=0.0, rjump=0, rflip=0, airtouch=0, pop=0, was_g=True) for _ in range(2)]
    prev_ball_v = None
    score = None
    while not done:
        acts = []
        with torch.no_grad():
            for o in obs:
                x = torch.as_tensor(np.asarray(o, dtype=np.float32))
                if a.argmax:
                    acts.append(int(policy.get_output(x.unsqueeze(0)).argmax(-1)))
                else:
                    act, _ = policy.get_action(np.asarray(o, dtype=np.float32))
                    acts.append(int(np.asarray(act).reshape(-1)[0]))
        obs, r, done, info = env.step(acts)
        st = info["state"]
        t += 1
        bv = np.array(st.ball.linear_velocity, dtype=float)
        for i, pl in enumerate(st.players[:2]):
            s = S[i]
            row = TABLE[acts[i]]
            cp = np.array(pl.car_data.position, dtype=float)
            cv = np.array(pl.car_data.linear_velocity, dtype=float)
            sp = np.linalg.norm(cv)
            s["boost"].append(float(pl.boost_amount))
            if s["was_g"] and row[5] > 0.5 and s["prev_jump"] == 0:
                s["rjump"] += 1
            s["was_g"] = bool(pl.on_ground)
            if mgr.events.get(pl.car_id, {}).get("dodged"):
                s["rflip"] += 1
            if pl.ball_touched:
                if not pl.on_ground and cp_z(pl) > 280:
                    s["airtouch"] += 1
                elif float(st.ball.linear_velocity[2]) > 500:
                    s["pop"] += 1
            bnow = float(pl.boost_amount)
            if s["prev_b"] is not None:
                d = bnow - s["prev_b"]
                if d > 0.05:
                    s["pick"] += 1
                    s["gained"] += d
                    if d > 0.4:
                        s["bigpick"] += 1
                elif d < 0:
                    s["spent"] -= d
            if row[6] > 0.5 and bnow < 0.01:
                s["wasted"] += 1
            s["prev_b"] = bnow
            s["speed"].append(sp)
            s["dist"].append(float(np.linalg.norm(cp - np.array(st.ball.position))))
            if pl.on_ground:
                if sp < 150:
                    s["still"] += 1
                if sp < 600:
                    s["slow"] += 1
                if row[7] > 0.5:
                    s["hb"] += 1
            else:
                s["air"] += 1
            if cp[2] > 300 or (abs(cp[0]) > 3800 and cp[2] > 60) or abs(cp[1]) > 4900:
                pass
            if row[6] > 0.5:
                s["boostact"] += 1
            if row[5] > 0.5 and s["prev_jump"] == 0:
                s["jumps"] += 1
                if pl.on_ground:
                    s["groundjump"] += 1
                else:
                    s["airjump"] += 1
            s["prev_jump"] = int(row[5] > 0.5)
            if sp > 2200:
                s["sup"] += 1
            if pl.ball_touched:
                s["touches"] += 1
                if s["first_touch"] is None:
                    s["first_touch"] = t
                if prev_ball_v is not None:
                    s["hit"].append(float(np.linalg.norm(bv - prev_ball_v)))
        prev_ball_v = bv
        score = (st.blue_score, st.orange_score)
    add("steps", t)
    add("goals", sum(score) if score else 0)
    for i, s in enumerate(S):
        b = np.array(s["boost"])
        add("boost_mean", b.mean())
        add("boost_low", float((b < 0.1).mean()))
        add("slow_frac", s["slow"] / t)
        add("still_frac", s["still"] / t)
        add("air_frac", s["air"] / t)
        add("jumps_per_min", s["jumps"] / (t / 15 / 60))
        add("touches_per_min", s["touches"] / (t / 15 / 60))
        add("hit_power", float(np.mean(s["hit"])) if s["hit"] else 0.0)
        add("dist_mean", float(np.mean(s["dist"])))
        add("speed_mean", float(np.mean(s["speed"])))
        add("boost_action_frac", s["boostact"] / t)
        add("handbrake_frac", s["hb"] / t)
        add("supersonic_frac", s["sup"] / t)
        m = t / 15 / 60
        add("pickups_per_min", s["pick"] / m)
        add("bigpads_per_min", s["bigpick"] / m)
        add("boost_gained_per_min", s["gained"] / m)
        add("boost_spent_per_min", s["spent"] / m)
        add("boost_pressed_when_empty", s["wasted"] / t)
        add("ground_jumps_per_min", s["groundjump"] / m)
        add("air_jumps_per_min", s["airjump"] / m)
        add("real_jumps_per_min", s["rjump"] / m)
        add("real_flips_per_min", s["rflip"] / m)
        add("air_touches_per_min", s["airtouch"] / m)
        add("pop_ups_per_min", s["pop"] / m)
        add("first_touch", s["first_touch"] if s["first_touch"] is not None else -1)
    print("ep %2d  steps %4d  score %s  touches %d/%d  jumps %d/%d  avg boost %.2f/%.2f  slow %.0f%%/%.0f%%" % (
        ep, t, score, S[0]["touches"], S[1]["touches"], S[0]["jumps"], S[1]["jumps"],
        np.mean(S[0]["boost"]), np.mean(S[1]["boost"]), 100 * S[0]["slow"] / t, 100 * S[1]["slow"] / t), flush=True)

print("\n=== averages over %d episodes (both cars) ===" % a.episodes)
for k, v in tot.items():
    print("%-20s %.3f" % (k, np.mean(v)))
ft = np.array(tot["first_touch"])
print("kickoff first touch step (15/s): median %.0f, never %d of %d" % (np.median(ft[ft >= 0]) if (ft >= 0).any() else -1, int((ft < 0).sum()), len(ft)))
os._exit(0)
