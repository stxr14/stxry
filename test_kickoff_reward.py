import os, numpy as np
os.environ["FREESTYLE_P_PLAY"] = "1.0"
from freestyle.env import build_env
from freestyle.actions import make_lookup_table
T = make_lookup_table()
def idx(pitch=0, roll=0, jump=0, boost=0, ground=False):
    for i, a in enumerate(T):
        if a[2] == pitch and a[4] == roll and a[5] == jump and a[6] == boost and a[1] == 0 and (not ground or a[0] == 1):
            return i
    raise ValueError
DRIVE = idx(boost=1, ground=True); JUMP = idx(jump=1, boost=1); NOOP = int(np.where((T == 0).all(1))[0][0])
DIAG = idx(pitch=-1, roll=1, jump=1, boost=1); SIDE = idx(roll=1, jump=1, boost=1); CANCEL = idx(pitch=1, boost=1); AIRB = idx(boost=1, pitch=0) if False else None
holder = []; env = build_env("mixed", manager_out=holder); mgr = holder[0]; mgr.p_play = 1.0; mgr.kickoff_frac = 1.0
def run(name, plan):
    tot = []; spd = []; touch = []
    for ep in range(10):
        mgr.rng = np.random.default_rng(ep)           # same spawns for each plan
        env.reset(); R = 0; sp = 0; ft = None
        for t in range(75):
            a = plan(t)
            obs, r, done, info = env.step([a, NOOP])
            R += float(r[0]); st = info["state"]
            if t == 45: sp = float(np.linalg.norm(st.players[0].car_data.linear_velocity))
            if ft is None and st.players[0].ball_touched: ft = t
            if done: break
        tot.append(R); spd.append(sp); touch.append(ft if ft is not None else 99)
    print("%-22s reward %6.2f  speed@3s %5.0f  first touch step %5.1f (99=none)" % (name, np.mean(tot), np.mean(spd), np.mean(touch)))
run("just drive+boost", lambda t: DRIVE)
best = []
import itertools
for j0, gap, cl in itertools.product([4, 6, 9], [1, 2], [1, 3, 5]):
    def plan(t, j0=j0, gap=gap, cl=cl):
        if t < j0: return DRIVE
        if t == j0: return JUMP
        if t < j0 + gap: return DRIVE            # release jump, keep boosting
        if t == j0 + gap: return DIAG
        if t < j0 + gap + 1 + cl: return CANCEL
        return DRIVE
    tot=[]; sp=[]; ft=[]
    for ep in range(10):
        mgr.rng = np.random.default_rng(ep); env.reset(); R = 0; f = None; s45 = 0
        for t in range(75):
            obs, r, done, info = env.step([plan(t), NOOP]); R += float(r[0]); st = info["state"]
            if t == 45: s45 = float(np.linalg.norm(st.players[0].car_data.linear_velocity))
            if f is None and st.players[0].ball_touched: f = t
            if done: break
        tot.append(R); sp.append(s45); ft.append(f if f is not None else 99)
    best.append((np.mean(ft), np.mean(sp), np.mean(tot), j0, gap, cl))
best.sort()
for b in best[:6]: print("first touch %.1f  speed@3s %.0f  reward %.2f   jump@%d gap%d cancel%d" % b)
