"""Parity test: bot/core.py observation vs the training observation, using simulator states converted into fake RLBot packets.
    .venv\\Scripts\\python.exe test_bot_obs.py
"""
from types import SimpleNamespace as NS

import numpy as np

from bot.core import build_obs, car_from_packet, ball_from_packet, make_lookup_table
from freestyle.actions import make_lookup_table as train_table
from freestyle.env import build_env

assert np.array_equal(make_lookup_table(), train_table()), "action tables differ"


def vec(a):
    return NS(x=float(a[0]), y=float(a[1]), z=float(a[2]))


def fake_player(p):
    c = p.car_data
    R = c.rotation_mtx()
    e = (np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0]), np.arctan2(-R[2, 1], R[2, 2]))  # RLBot convention
    return NS(physics=NS(location=vec(c.position), velocity=vec(c.linear_velocity), angular_velocity=vec(c.angular_velocity),
                         rotation=NS(pitch=e[0], yaw=e[1], roll=e[2])),
              boost=p.boost_amount * 100.0, air_state=0 if p.on_ground else 5,
              has_jumped=not p.on_ground, has_double_jumped=not p.has_flip, has_dodged=False,
              dodge_timeout=1.0 if p.has_flip else -1.0, demolished_timeout=1.0 if p.is_demoed else -1.0)


env = build_env("mixed")
mgr = None
rng = np.random.default_rng(0)
tab = train_table()
worst = 0.0
worst_part = None
env.reset()
prev = [np.zeros(8), np.zeros(8)]
for step in range(120):
    acts = [int(rng.integers(0, 90)), int(rng.integers(0, 90))]
    obs, r, done, info = env.step(acts)
    st = info["state"]
    prev = [tab[a] for a in acts]  # obs after this step used the previous action = this action
    me_p = fake_player(st.players[0])
    en_p = fake_player(st.players[1])
    ball = ball_from_packet(NS(physics=NS(location=vec(st.ball.position), velocity=vec(st.ball.linear_velocity),
                                          angular_velocity=vec(st.ball.angular_velocity))))
    for i, orange in ((0, False), (1, True)):
        a, b = (me_p, en_p) if i == 0 else (en_p, me_p)
        mine = build_obs(car_from_packet(a), car_from_packet(b), ball, st.boost_pads, prev[i], orange)
        d = np.abs(mine - np.asarray(obs[i], dtype=np.float32))
        m = float(d.max())
        if m > worst:
            worst, worst_part = m, (step, i, int(d.argmax()))
    if done:
        env.reset()
print("max abs diff:", worst, "at (step, player, index):", worst_part)
