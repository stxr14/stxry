"""Smoke-test every drill: forces each one, runs random-action episodes, prints stats.
Also checks the initial set-up geometry (e.g. glue reward at t=0, car orientation on walls / ceiling)."""
import sys
import numpy as np
from freestyle.env import build_env
from freestyle.drills import ALL_DRILLS

names = sys.argv[1:] or [d.name for d in (c() for c in ALL_DRILLS)]
level = 0.5
for name in names:
    holder = []
    env = build_env("mixed", manager_out=holder)
    mgr = holder[0]
    mgr.force(name, level=level)
    tot, steps, eps, succ = 0.0, 0, 0, 0
    init_r = []
    ups = []
    for ep in range(12):
        env.reset()
        gs = env._prev_state
        p0 = gs.players[0]
        ups.append((np.round(p0.car_data.up(), 1), round(float(p0.car_data.position[2]))))
        done = False
        first = True
        while not done:
            acts = [env.action_space.sample() for _ in range(2)]
            obs, r, done, info = env.step(acts)
            r0 = r[0] if isinstance(r, (list, tuple, np.ndarray)) else r
            if first:
                init_r.append(round(float(r0), 2)); first = False
            tot += float(r0); steps += 1
        eps += 1
        hist = mgr.hist[name]
        succ = sum(hist)
    print(f"{name:20s} eps={eps} avg_steps={steps/eps:5.0f} avg_r={tot/steps:6.3f} init_r={init_r[:5]} succ={succ:.0f}/{len(mgr.hist[name])}")
    print("   up/z at start:", ups[:3])
