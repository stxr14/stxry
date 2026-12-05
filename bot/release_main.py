"""Entry point of a compiled stxry release. Everything it needs sits in the data folder next to the program.

    stxry.exe              play (RLBot starts it like this)
    stxry.exe --selftest   run 600 made-up game states through the bot and print a fingerprint of what it did
"""
import hashlib
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

FROZEN = getattr(sys, "frozen", False)
HOME = Path(sys.executable).parent if FROZEN else Path(__file__).parent.parent
DATA = Path(os.environ.get("STXRY_DATA") or HOME / "data")

# a release is fixed: ignore whatever options happen to be set on this PC
# (touches off: the network has not learned the touch-before-reset rule yet, so resets count at once)
os.environ.update(FREESTYLE_POLICY=str(DATA / "PPO_POLICY.pt"), FREESTYLE_SCRIPT_KICKOFF="0", FREESTYLE_SAMPLE="0",
                  FREESTYLE_SWITCH="1", FREESTYLE_TOUCHES="0")
os.environ.pop("FREESTYLE_AIR_POLICY", None)
if not FROZEN:
    sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

import bot  # noqa: E402
import live_update  # noqa: E402

VERSION = "1.2"

bot.HERE = DATA          # sim_pads.json


def selftest():
    import json
    rng = np.random.default_rng(7)
    vec = lambda a: NS(x=float(a[0]), y=float(a[1]), z=float(a[2]))
    pads = np.array(json.load(open(DATA / "sim_pads.json")), dtype=float)
    order = np.lexsort((pads[:, 0], pads[:, 1]))
    big = (np.abs(pads[:, 0]) > 3000) & ((np.abs(pads[:, 1]) > 4000) | (np.abs(pads[:, 1]) < 10))
    field = NS(boost_pads=[NS(location=vec((pads[j, 0], pads[j, 1], 73.0 if big[j] else 70.0)), is_full_boost=bool(big[j]))
                           for j in order])
    me = bot.StxryBot.__new__(bot.StxryBot)
    me.team, me.index, me.field_info = 0, 0, field
    me.logger = logging.getLogger("selftest")
    me.initialize()
    digest = hashlib.sha256()

    def physics(pos):
        return NS(location=vec(pos), velocity=vec(rng.uniform(-1200, 1200, 3)), angular_velocity=vec(rng.uniform(-3, 3, 3)),
                  rotation=NS(pitch=float(rng.uniform(-1, 1)), yaw=float(rng.uniform(-3, 3)), roll=float(rng.uniform(-1, 1))))

    for step in range(600):
        ground = bool(rng.random() < 0.5)
        players = [NS(team=t, physics=physics((rng.uniform(-3500, 3500), rng.uniform(-4500, 4500), 17 if ground else 600)),
                      air_state=0 if ground else 3, boost=float(rng.uniform(0, 100)), has_double_jumped=False, has_dodged=False,
                      has_jumped=not ground, dodge_timeout=-1.0 if ground else 0.8, demolished_timeout=-1.0) for t in (0, 1)]
        ball = NS(physics=physics((rng.uniform(-3500, 3500), rng.uniform(-4800, 4800), rng.uniform(93, 1200))))
        if step % 50 == 0:      # a kickoff now and then
            ball.physics.location, ball.physics.velocity = vec((0, 0, 93)), vec((0, 0, 0))
        states = [NS(is_active=bool(rng.random() < 0.8), timer=float(rng.uniform(0, 3))) for _ in range(34)]
        packet = NS(match_info=NS(frame_num=8 * (step + 1), match_phase=3), players=players, balls=[ball], boost_pads=states)
        bot.StxryBot.get_output(me, packet)
        digest.update(np.asarray(me.prev_action, dtype=np.float32).tobytes())
    print("stxry V%s selftest ok, fingerprint %s" % (VERSION, digest.hexdigest()[:16]))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        if os.environ.get("STXRY_NO_UPDATE") != "1":
            live_update.update(DATA / "PPO_POLICY.pt")       # the newest snapshot, if there is one and we can get it
        bot.StxryBot("stxry/v%s" % VERSION).run()
