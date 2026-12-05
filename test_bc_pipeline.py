"""Checks the recorded-session -> observation path: fabricate a 'recording' from simulator states, rebuild the observations
with bc_lib, and compare them with what the simulator gave the policy. Also exercises the action snapping.
    .venv\Scripts\python.exe test_bc_pipeline.py
"""
import os
import numpy as np
os.environ["FREESTYLE_P_PLAY"] = "1.0"
from freestyle.env import build_env
import bc_lib
from bot import core

env = build_env("mixed", manager_out=(h := [])); h[0].p_play = 1.0
rng = np.random.default_rng(3)
T = bc_lib.TABLE
obs0 = env.reset(); st = env._prev_state
rec = {k: [] for k in ("frame", "phase", "ball", "phys", "state", "inp", "pads", "score")}
sim_obs, acts_hist = [], []
for t in range(160):
    a = [int(rng.integers(0, 90)), int(rng.integers(0, 90))]
    obs, r, done, info = env.step(a); st = info["state"]
    players = []
    for p in st.players:
        c = p.car_data; R = c.rotation_mtx()
        euler = [np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0]), np.arctan2(-R[2, 1], R[2, 2])]
        players.append((list(c.position) + list(c.linear_velocity) + list(c.angular_velocity) + euler,
                        [p.boost_amount * 100, 0 if p.on_ground else 5, float(not p.on_ground), float(not p.has_flip), 0.0,
                         1.0 if p.has_flip else -1.0, 1.0 if p.is_demoed else -1.0, float(p.team_num), float(p.car_id != st.players[0].car_id)]))
    pads_rl = np.zeros(34); pads_rl[bc_lib.RL_OF_SIM] = st.boost_pads
    rec["frame"].append(8 * (t + 1)); rec["phase"].append(3)
    rec["ball"].append(list(st.ball.position) + list(st.ball.linear_velocity) + list(st.ball.angular_velocity))
    rec["phys"].append([pl[0] for pl in players]); rec["state"].append([pl[1] for pl in players])
    rec["inp"].append([T[a[0]], T[a[1]]]); rec["pads"].append(pads_rl); rec["score"].append([0, 0])
    sim_obs.append(np.asarray(obs[0], dtype=np.float32)); acts_hist.append(a[0])
    if done: break
os.makedirs("data/_test", exist_ok=True)
np.savez("data/_test/session_fake.npz", **{k: np.array(v) for k, v in rec.items()}, marks=np.zeros((0, 2), dtype=np.int64))
d = bc_lib.load_session("data/_test/session_fake.npz")
n = len(d["obs"])
mine = np.array(d["obs"]); ref = np.array(sim_obs[:n])
keep = np.r_[0:9, 17:ref.shape[1]]; print("max diff excluding the 8 prev-action dims (air reverse-throttle rows snap differently by design):", float(np.abs(mine[:, keep] - ref[:, keep]).max()))
print("samples", n, "max |obs diff| vs simulator:", float(np.abs(mine - ref).max()), "at dim", int(np.abs(mine - ref).max(0).argmax()))
lab = np.array(d["act"]); want = np.array(acts_hist[1:n + 1])
# snapping may pick an equivalent duplicate row, so compare the table rows
same_row = np.mean([np.allclose(T[x], T[y]) for x, y in zip(lab, want)])
print("action labels equal to the real next action (as table rows): %.3f" % same_row)
import shutil; shutil.rmtree("data/_test")
