"""Record a human playing a 1v1 in a running RLBot match (e.g. you vs Rex) so the bot can learn from it (behaviour cloning).

    .venv-bot\\Scripts\\python.exe -u record_gameplay.py            # record until Ctrl+C / the match ends
Saves data\\human\\session_<timestamp>.npz (rewritten every 10 s, so nothing is lost if the game closes).
One sample every 8 physics frames (the bot's decision rate, 15 / s) while the phase is Kickoff or Active. Per sample:
ball, both cars (physics, boost, jump/dodge state), boost pads, and each car's controller input averaged over the 8 frames.
"""
import os
import sys
import time
from pathlib import Path

import ctypes

import numpy as np

from rlbot import flat
from rlbot.managers import MatchManager

OUT = Path(__file__).parent / "data" / "human"
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / time.strftime("session_%Y%m%d_%H%M%S.npz")

mm = MatchManager()
mm.connect_and_run(wants_match_communications=False, wants_ball_predictions=False, close_between_matches=False, background_thread=True)
mm.rlbot_interface.send_msg(flat.InitComplete())
print("connected; waiting for packets... saving to", path, flush=True)

TICK = 8
# Mark what you just did by tapping a numpad key right AFTER doing it (applies to the previous 4 seconds):
#   NUM1 speedflip   NUM2 wall dash   NUM3 flick   NUM4 other mechanic you like   NUM0 = I messed up, ignore the last 6 seconds
KEYS = {0x61: "speedflip", 0x62: "walldash", 0x63: "flick", 0x64: "mechanic", 0x60: "discard"}
LABEL_ID = {"speedflip": 1, "walldash": 2, "flick": 3, "mechanic": 4, "discard": 9}
_down = {k: False for k in KEYS}
marks = []          # (frame, label_id)


def poll_keys(frame):
    for k, name in KEYS.items():
        pressed = bool(ctypes.windll.user32.GetAsyncKeyState(k) & 0x8000)
        if pressed and not _down[k]:
            marks.append((frame, LABEL_ID[name]))
            print("MARK %-9s at frame %d (%d samples so far)" % (name, frame, len(rows)), flush=True)
        _down[k] = pressed
rows = []           # list of dicts
acc = {}            # per player index: list of input vectors since the last sample
last_sample = -10_000
last_save = time.time()
last_frame_seen = -1
names = None


def vec(v):
    return [v.x, v.y, v.z]


def pl(p):
    ph = p.physics
    inp = p.last_input
    return dict(
        phys=vec(ph.location) + vec(ph.velocity) + vec(ph.angular_velocity) + [ph.rotation.pitch, ph.rotation.yaw, ph.rotation.roll],
        state=[p.boost, int(p.air_state), float(p.has_jumped), float(p.has_double_jumped), float(p.has_dodged), p.dodge_timeout,
               p.demolished_timeout, float(p.team), float(p.is_bot)],
        inp=[inp.throttle, inp.steer, inp.pitch, inp.yaw, inp.roll, float(inp.jump), float(inp.boost), float(inp.handbrake)])


def save():
    if not rows:
        return
    n = len(rows)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez_compressed(
        tmp,
        frame=np.array([r["frame"] for r in rows], dtype=np.int64),
        phase=np.array([r["phase"] for r in rows], dtype=np.int8),
        ball=np.array([r["ball"] for r in rows], dtype=np.float32),
        phys=np.array([[p["phys"] for p in r["players"]] for r in rows], dtype=np.float32),      # (N, P, 12)
        state=np.array([[p["state"] for p in r["players"]] for r in rows], dtype=np.float32),    # (N, P, 9)
        inp=np.array([[p["inp"] for p in r["players"]] for r in rows], dtype=np.float32),        # (N, P, 8) mean over window
        pads=np.array([r["pads"] for r in rows], dtype=np.int8),                                 # RLBot pad order, 1 = active
        score=np.array([r["score"] for r in rows], dtype=np.int16),
        marks=np.array(marks, dtype=np.int64).reshape(-1, 2),                                    # (frame, label id)
    )
    os.replace(tmp, path)  # atomic: a trainer reading while we save never sees a half-written file


try:
    while True:
        pk = mm.packet
        if pk is None or not pk.players or not pk.balls:
            time.sleep(0.005)
            continue
        fr = pk.match_info.frame_num
        if fr == last_frame_seen:
            time.sleep(0.002)
            continue
        last_frame_seen = fr
        if fr % 4 == 0:
            poll_keys(fr)
        phase = int(pk.match_info.match_phase)
        P = len(pk.players)
        for i, p in enumerate(pk.players):
            inp = p.last_input
            acc.setdefault(i, []).append([inp.throttle, inp.steer, inp.pitch, inp.yaw, inp.roll, float(inp.jump), float(inp.boost), float(inp.handbrake)])
        if phase in (2, 3) and fr - last_sample >= TICK and P == 2:
            last_sample = fr
            players = [pl(p) for p in pk.players]
            for i in range(P):
                if acc.get(i):
                    players[i]["inp"] = list(np.mean(acc[i], axis=0))
            acc = {}
            b = pk.balls[0].physics
            rows.append(dict(frame=fr, phase=phase, ball=vec(b.location) + vec(b.velocity) + vec(b.angular_velocity), players=players,
                             pads=[int(x.is_active) for x in pk.boost_pads], score=[pk.teams[0].score, pk.teams[1].score]))
            if len(rows) == 1:
                print("first sample. players:", [(p.name, "bot" if p.is_bot else "HUMAN", "team %d" % p.team) for p in pk.players], flush=True)
        elif phase not in (2, 3):
            acc = {}
        if time.time() - last_save > 10:
            save()
            last_save = time.time()
            print("saved %d samples (%.1f min of play) -> %s" % (len(rows), len(rows) / 15 / 60, path.name), flush=True)
        time.sleep(0.001)
except KeyboardInterrupt:
    pass
finally:
    save()
    print("final save: %d samples" % len(rows), flush=True)
    os._exit(0)
