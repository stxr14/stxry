"""Scripted flick feasibility test: can ANY jump+dodge timing give the drill's success (ball speed > 1800 after an air touch)?
    .venv\\Scripts\\python.exe flick_script.py
"""
import itertools
import numpy as np
from freestyle.env import build_env
from freestyle.actions import make_lookup_table

T = make_lookup_table()


def idx(throttle=None, steer=0, pitch=0, roll=0, jump=0, boost=0, ground=None):
    for i, a in enumerate(T):
        # a = [throttle/boost, steer/yaw, pitch, yaw, roll, jump, boost, handbrake]
        if a[2] == pitch and a[4] == roll and a[5] == jump and a[6] == boost and a[1] == steer:
            if ground is True and a[0] != 1:
                continue
            return i
    raise ValueError((throttle, steer, pitch, roll, jump, boost))


DRIVE = idx(steer=0, pitch=0, jump=0, boost=1, ground=True)
NOOP = int(np.where((T == np.array([0, 0, 0, 0, 0, 0, 0, 0])).all(1))[0][0])
JUMP = idx(jump=1)
TILT_BACK = idx(pitch=1)
DODGE_FWD = idx(pitch=-1, jump=1)
DODGE_FWD_R = idx(pitch=-1, roll=1, jump=1)
print("idx", DRIVE, NOOP, JUMP, TILT_BACK, DODGE_FWD)

holder = []
env = build_env("mixed", manager_out=holder)
mgr = holder[0]
best = []
for jump_step, tilt_len, delay in itertools.product([3, 6, 10], [0, 3, 6], [3, 5, 8, 12]):
    res = []
    for ep in range(6):
        mgr.force("flick", level=0.0)
        env.reset()
        maxv, flicked_v = 0.0, 0.0
        for t in range(40):
            if t < jump_step:
                a = DRIVE
            elif t == jump_step:
                a = JUMP
            elif t < jump_step + tilt_len:
                a = TILT_BACK
            elif t == jump_step + tilt_len + delay:
                a = DODGE_FWD
            else:
                a = NOOP
            obs, r, done, info = env.step([a, NOOP])
            st = info["state"]
            p = st.players[0]
            if p.ball_touched and not p.on_ground:
                flicked_v = max(flicked_v, float(np.linalg.norm(st.ball.linear_velocity)))
            if done:
                break
        res.append(flicked_v)
    best.append((np.mean(res), np.max(res), jump_step, tilt_len, delay))
best.sort(reverse=True)
for b in best[:12]:
    print("mean %.0f max %.0f  jump@%d tilt%d delay%d" % b)
