"""Record the first kickoff(s) of a running RLBot match: .venv-bot\Scripts\python.exe -u observe_kickoff.py [max_seconds]"""
import os, sys, time
import numpy as np
from rlbot import flat
from rlbot.managers import MatchManager

mm = MatchManager()
mm.connect_and_run(wants_match_communications=False, wants_ball_predictions=False, close_between_matches=False, background_thread=True)
mm.rlbot_interface.send_msg(flat.InitComplete())
from pathlib import Path
if 'restart' in sys.argv:
    mm.rlbot_interface.start_match(Path('bot/vs_psyonix_epic.toml')); print('restarting match', flush=True)
t0 = time.time(); max_s = float(sys.argv[1]) if len(sys.argv) > 1 else 200
rows = []; seen_ko = 0; in_ko = False
while time.time() - t0 < max_s:
    pk = mm.packet
    if pk is not None and pk.players and pk.balls:
        ph = int(pk.match_info.match_phase); me = pk.players[0]; b = pk.balls[0]
        if ph == 2:
            if not in_ko: in_ko = True; seen_ko += 1; print("--- kickoff", seen_ko, "start", flush=True); kt = time.time(); rows = []
            v = me.physics.velocity
            rows.append((time.time() - kt, me.physics.location.x, me.physics.location.y, float(np.linalg.norm([v.x, v.y, v.z])), b.physics.location.x, b.physics.location.y, int(me.air_state)))
        elif in_ko:
            in_ko = False
            for r in rows[::6]: print("t=%.2f car=(%5.0f,%5.0f) spd=%4.0f ball=(%4.0f,%4.0f) air=%d" % r, flush=True)
            print("kickoff phase lasted %.2f s, max car speed %.0f" % (rows[-1][0], max(r[3] for r in rows)), flush=True)
            if seen_ko >= 2: break
    time.sleep(0.04)
print("done, kickoffs seen:", seen_ko, flush=True); os._exit(0)
