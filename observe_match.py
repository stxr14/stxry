"""Watch a running RLBot match and summarise what the bot (index 0) does.
    .venv-bot\\Scripts\\python.exe observe_match.py [seconds]
"""
import sys
import time

import numpy as np

from rlbot.managers import MatchManager

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60
mm = MatchManager()
mm.connect_and_run(wants_match_communications=False, wants_ball_predictions=False, close_between_matches=False,
                   background_thread=True)
from rlbot import flat
mm.rlbot_interface.send_msg(flat.InitComplete())
t0 = time.time()
rows = []
while time.time() - t0 < secs:
    pk = mm.packet
    if pk is not None and pk.players and pk.balls:
        me = pk.players[0]
        b = pk.balls[0]
        rows.append((time.time() - t0, me.physics.location.x, me.physics.location.y, me.physics.location.z,
                     np.linalg.norm([me.physics.velocity.x, me.physics.velocity.y, me.physics.velocity.z]),
                     b.physics.location.x, b.physics.location.y, b.physics.location.z, me.boost,
                     int(me.air_state), pk.teams[0].score, pk.teams[1].score, int(pk.match_info.match_phase),
                     me.latest_touch is not None and me.latest_touch.game_seconds))
    time.sleep(0.25)
if not rows:
    print("no packets received"); import os; os._exit(1)
r = np.array([[x if not isinstance(x, (bool, np.bool_)) else float(x) for x in row] for row in rows], dtype=float)
print("samples", len(r))
for row in r[::8]:
    print("t=%5.1f car=(%5.0f,%5.0f,%4.0f) spd=%4.0f ball=(%5.0f,%5.0f,%4.0f) boost=%3.0f air=%d score=%d-%d phase=%d" % tuple(row[:13]))
dist = np.linalg.norm(r[:, 1:4] - r[:, 5:8], axis=1)
print("min car-ball dist %.0f  mean %.0f  max speed %.0f  mean speed %.0f  airborne frac %.2f" % (
    dist.min(), dist.mean(), r[:, 4].max(), r[:, 4].mean(), (r[:, 9] != 0).mean()))
print("final score", r[-1, 10], "-", r[-1, 11], " touches (latest touch time)", r[-1, 13])
import os
os._exit(0)
