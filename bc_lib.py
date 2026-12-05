"""Behaviour cloning data: recorded human sessions (record_gameplay.py) -> (observation, action, weight) arrays.

Observation = exactly the training observation (bot/core.build_obs, 143 dims) so the cloned network can be used by the same bot.
Action     = the controller input the human held during the NEXT 8 frames, snapped to the nearest of the bot's 90 actions.
"""
import glob
import json
import os

import numpy as np

from bot import core

TABLE = core.make_lookup_table()
SIM_PADS = np.array(json.load(open(os.path.join(os.path.dirname(__file__), "bot", "sim_pads.json"))))
# RLBot orders the 34 pads by (y, x); training used RocketSim's order. rl_of_sim[j] = RLBot index of RocketSim pad j.
_rl_order = sorted(range(len(SIM_PADS)), key=lambda j: (float(SIM_PADS[j][1]), float(SIM_PADS[j][0])))
RL_OF_SIM = np.empty(len(SIM_PADS), dtype=np.int64)
for rl_i, sim_j in enumerate(_rl_order):
    RL_OF_SIM[sim_j] = rl_i

W = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0])   # how much each control matters when snapping to the 90-action table
FRAMES_PER_SEC = 120
LABEL_WEIGHT = {1: 5.0, 2: 5.0, 3: 5.0, 4: 4.0}            # marked mechanics are worth more
KICKOFF_WEIGHT = 3.0


def snap_actions(inp, on_ground):
    """inp: (N, 8) mean controller values [throttle, steer, pitch, yaw, roll, jump, boost, handbrake] -> table indices (N,)."""
    x = np.array(inp, dtype=np.float64)
    # rows hold throttle in column 0 on the ground and 'boost' in the air (same layout as the lookup table)
    x[:, 0] = np.where(on_ground, x[:, 0], np.maximum(x[:, 6], 0.0))
    x[:, 3] = np.where(on_ground, x[:, 1], x[:, 3])         # ground rows use yaw == steer
    x[:, 1] = np.where(on_ground, x[:, 1], x[:, 3])
    d = ((x[:, None, :] - TABLE[None, :, :]) ** 2 * W[None, None, :]).sum(-1)
    return d.argmin(1)


def _car(phys, st):
    pos, vel, ang = phys[0:3], phys[3:6], phys[6:9]
    pitch, yaw, roll = phys[9], phys[10], phys[11]
    fwd, up = core.euler_to_fwd_up(pitch, yaw, roll)
    boost, air, jumped, dj, dodged, dtimeout, demo = st[0] / 100.0, int(st[1]), st[2], st[3], st[4], st[5], st[6]
    on_ground = air == 0
    has_flip = True if on_ground else ((not dj) and (not dodged) and (dtimeout > 0 or not jumped))
    return core.CarInfo(core.Body(pos, vel, ang, fwd, up), boost, on_ground, has_flip, demo > 0)


def load_session(path, include_bots=False):
    z = np.load(path)
    frame, phase = z["frame"], z["phase"]
    N = len(frame)
    out = {"obs": [], "act": [], "w": [], "frame": []}
    if N < 3:
        return out
    is_bot = z["state"][:, :, 8]
    players = [0, 1]
    # RLBot reports Psyonix bots as is_bot = False too, and their recorded inputs are incomplete (no pitch/yaw/roll/jump), so the
    # human is the player on the blue team (record_play.ps1 always puts you on blue). Rex's inputs are not used.
    blue = [i for i in players if (z["state"][:, i, 7] == 0).all()]
    humans = blue if len(blue) == 1 else [i for i in players if (is_bot[:, i] == 0).all()]
    marks = z["marks"] if "marks" in z.files else np.zeros((0, 2), dtype=np.int64)
    # per-sample weights from marks (applies to the frames BEFORE the key press)
    wt = np.ones(N)
    wt[phase == 2] = KICKOFF_WEIGHT
    for f, lab in marks:
        if lab == 9:
            wt[(frame > f - 6 * FRAMES_PER_SEC) & (frame <= f)] = 0.0
        else:
            sel = (frame > f - 4 * FRAMES_PER_SEC) & (frame <= f)
            wt[sel] = np.maximum(wt[sel], LABEL_WEIGHT[int(lab)])
    for pi in humans:
        team = int(z["state"][0, pi, 7])
        orange = team == 1
        on_ground = z["state"][:, pi, 1] == 0
        acts = snap_actions(z["inp"][:, pi, :], on_ground)
        for t in range(N - 1):
            if frame[t + 1] - frame[t] > 12 or wt[t] <= 0:      # gap (goal / replay) or ignored segment
                continue
            me = _car(z["phys"][t, pi], z["state"][t, pi])
            en = _car(z["phys"][t, 1 - pi], z["state"][t, 1 - pi])
            b = z["ball"][t]
            ball = core.Body(b[0:3], b[3:6], b[6:9])
            pads_rl = z["pads"][t].astype(np.float64)
            pads_sim = pads_rl[RL_OF_SIM]                      # reorder to the simulator's pad order used in training
            prev = TABLE[acts[t]] if (t == 0 or frame[t] - frame[t - 1] <= 12) else np.zeros(8, dtype=np.float32)  # input held in the window that just ended
            obs = core.build_obs(me, en, ball, pads_sim, prev, orange)
            out["obs"].append(obs)
            out["act"].append(int(acts[t + 1]))
            out["w"].append(float(wt[t]))
            out["frame"].append(int(frame[t]))
    return out


def load_all(pattern="data/human/session_*.npz", include_bots=False):
    obs, act, w, sess = [], [], [], []
    for k, path in enumerate(sorted(glob.glob(pattern))):
        d = load_session(path, include_bots)
        if d["obs"]:
            obs.append(np.array(d["obs"], dtype=np.float32))
            act.append(np.array(d["act"], dtype=np.int64))
            w.append(np.array(d["w"], dtype=np.float32))
            sess.append(np.full(len(d["act"]), k))
    if not obs:
        raise SystemExit("no recorded samples found in " + pattern)
    return np.concatenate(obs), np.concatenate(act), np.concatenate(w), np.concatenate(sess)
