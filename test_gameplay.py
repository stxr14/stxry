"""Scripted gameplay (bot/scripts.py Gameplay) vs the learned policy, in the simulator.

    .venv\\Scripts\\python.exe test_gameplay.py [episodes] [script|policy|both-policy]

'script'  : team A = Gameplay (kickoff + boost + defense + shots; learned policy only when airborne) vs learned policy
'policy'  : team A = learned policy vs learned policy (baseline: should be ~even)
Prints goals, touches, boost, time spent in each scripted mode. Team A plays blue in even episodes, orange in odd ones.
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

os.environ["FREESTYLE_P_PLAY"] = "1.0"
from freestyle.env import build_env
from rlgym_ppo.ppo.discrete_policy import DiscreteFF
from bot.scripts import Gameplay, Snap
from tune_kickoff import to_index

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODE = sys.argv[2] if len(sys.argv) > 2 else "script"
ck = max(glob.glob("checkpoints/mixed/*"), key=lambda d: int(os.path.basename(d)))
pol = DiscreteFF(143, 90, (1024, 1024, 512, 512), "cpu")
pol.load_state_dict(torch.load(os.path.join(ck, "PPO_POLICY.pt"), map_location="cpu"))
pol.eval()
SIM_PADS = np.array(json.load(open("bot/sim_pads.json")))
torch.set_num_threads(2)


def policy_action(o):
    with torch.no_grad():
        return int(torch.argmax(pol.get_output(np.asarray(o, dtype=np.float32))))


def snap(state, i):
    p = state.players[i]
    c = p.inverted_car_data if p.team_num == 1 else p.car_data
    return Snap(c.position, c.linear_velocity, c.forward(), c.right(), c.up(), float(p.boost_amount), bool(p.on_ground), bool(p.has_flip))


def ball_snap(state, orange):
    b = state.inverted_ball if orange else state.ball
    return Snap(b.position, b.linear_velocity, [1, 0, 0], [0, 1, 0], [0, 0, 1])


def pads_for(state, orange):
    act = state.inverted_boost_pads if orange else state.boost_pads
    return [(SIM_PADS[j], bool(act[j] > 0.5), SIM_PADS[j][2] > 72) for j in range(len(SIM_PADS))]


holder = []
env = build_env("mixed", manager_out=holder)
mgr = holder[0]
mgr.p_play = 1.0
mgr.kickoff_frac = 1.0

tot = Counter()
modes = Counter()
for ep in range(N):
    a_idx = ep % 2                       # which player index is "team A"
    obs = env.reset()
    st = env._prev_state
    gp = Gameplay()
    done = False
    steps = 0
    touches = [0, 0]
    boost_sum = [0.0, 0.0]
    while not done:
        acts = [0, 0]
        for i in range(2):
            orange = i == 1
            use_script = MODE == "script" and i == a_idx
            row = None
            if use_script:
                b = ball_snap(st, orange)
                kick = float(np.linalg.norm(b.vel)) < 5 and float(np.linalg.norm(b.pos[:2])) < 5
                row = gp.act(snap(st, i), snap(st, 1 - i), b, pads_for(st, orange), kickoff=kick)
                modes[gp.last] += 1
            acts[i] = to_index(row) if row is not None else policy_action(obs[i])
        obs, r, done, info = env.step(acts)
        st = info["state"]
        steps += 1
        for i in range(2):
            touches[i] += int(st.players[i].ball_touched)
            boost_sum[i] += st.players[i].boost_amount
    # scores: blue_score / orange_score at the end of the episode
    blue, orange = st.blue_score, st.orange_score
    a_goals, b_goals = (blue, orange) if a_idx == 0 else (orange, blue)
    tot["A_goals"] += a_goals
    tot["B_goals"] += b_goals
    tot["A_touch"] += touches[a_idx]
    tot["B_touch"] += touches[1 - a_idx]
    tot["A_boost"] += boost_sum[a_idx] / steps
    tot["B_boost"] += boost_sum[1 - a_idx] / steps
    tot["steps"] += steps
    print("ep %2d A=%s steps %4d goals A %d B %d  touches A %3d B %3d  avg boost A %.2f B %.2f" % (
        ep, "blue" if a_idx == 0 else "orange", steps, a_goals, b_goals, touches[a_idx], touches[1 - a_idx],
        boost_sum[a_idx] / steps, boost_sum[1 - a_idx] / steps), flush=True)
print("TOTAL over %d episodes (checkpoint %s): goals A %d - B %d | touches A %d B %d | avg boost A %.2f B %.2f | avg steps %.0f" % (
    N, os.path.basename(ck), tot["A_goals"], tot["B_goals"], tot["A_touch"], tot["B_touch"], tot["A_boost"] / N, tot["B_boost"] / N, tot["steps"] / N))
if modes:
    n = sum(modes.values())
    print("script modes:", {k: "%.0f%%" % (100 * v / n) for k, v in modes.most_common()})
