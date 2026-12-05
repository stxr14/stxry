"""Tune / test the scripted kickoff (bot/scripts.py) in the simulator.

    .venv\\Scripts\\python.exe tune_kickoff.py tune     # grid search per spawn kind (opponent stands still)
    .venv\\Scripts\\python.exe tune_kickoff.py test     # all 5 spawns x both teams vs a plain boost-at-ball opponent
"""
import itertools
import os
import sys

import numpy as np

os.environ["FREESTYLE_P_PLAY"] = "1.0"
import freestyle.drills as D
from freestyle.env import build_env
from freestyle.actions import make_lookup_table
from bot.scripts import KickoffScript, KICKOFF_PARAMS, _row

T = make_lookup_table()
_IDX = {}
for i, a in enumerate(T):
    _IDX.setdefault((float(a[0]), float(a[1]), float(a[2]), float(a[4]), float(a[5]), float(a[6])), i)


def to_index(row):
    return _IDX[(float(row[0]), float(row[1]), float(row[2]), float(row[4]), float(row[5]), float(row[6]))]


NOOP = int(np.where((T == 0).all(1))[0][0])
SPAWNS = list(D.KICKOFFS)
holder = []
env = build_env("mixed", manager_out=holder)
mgr = holder[0]
mgr.p_play = 1.0
mgr.kickoff_frac = 1.0


def own_view(state, i):
    p = state.players[i]
    orange = p.team_num == 1
    c = p.inverted_car_data if orange else p.car_data
    b = state.inverted_ball if orange else state.ball
    return p, c.position, c.forward(), c.right(), b.position, float(np.linalg.norm(b.linear_velocity))


def plain(state, i):
    _, pos, fwd, right, bp, _ = own_view(state, i)
    tb = bp - pos
    f2 = fwd[:2] / (np.linalg.norm(fwd[:2]) + 1e-9)
    t2 = tb[:2] / (np.linalg.norm(tb[:2]) + 1e-9)
    cross = f2[0] * t2[1] - f2[1] * t2[0]
    return to_index(_row(steer=0.0 if abs(cross) < 0.04 else float(np.sign(cross))))


def episode(spawn, scripted, opp="still", params=None, steps=75, team=0, persp=None, fresh=False):
    """scripted: list of player indices driven by the script. Returns dict with first touch info."""
    global env, mgr
    if fresh:
        env = build_env("mixed", manager_out=(h := []))
        mgr = h[0]
        mgr.p_play = 1.0
        mgr.kickoff_frac = 1.0
    D.KICKOFFS[:] = [spawn]
    env.reset()
    scripts = {i: KickoffScript(params) for i in scripted}
    res = {"first_touch": 99, "toucher": None, "vy": 0.0, "bally": 0.0, "touches": [None, None], "pvy": 0.0}
    st = env._prev_state
    for t in range(steps):
        a = []
        for i in range(2):
            if i in scripted:
                _, pos, fwd, right, bp, bs = own_view(st, i)
                row = scripts[i].act(pos, fwd, right, st.players[i].on_ground, bp, bs)
                a.append(to_index(row) if row is not None else plain(st, i))
            elif opp == "plain":
                a.append(plain(st, i))
            else:
                a.append(NOOP)
        obs, r, done, info = env.step(a)
        st = info["state"]
        for i in range(2):
            if st.players[i].ball_touched and res["touches"][i] is None:
                res["touches"][i] = t
            if st.players[i].ball_touched and res["toucher"] is None:
                res["toucher"], res["first_touch"] = i, t
        if res["toucher"] is not None and t == res["first_touch"] + 6:
            ball = st.inverted_ball if res["toucher"] == 1 else st.ball
            res["vy"] = float(ball.linear_velocity[1])
            res["bally"] = float(ball.position[1])
            if persp is not None:
                pb = st.inverted_ball if persp == 1 else st.ball
                res["pvy"] = float(pb.linear_velocity[1])
        if done:
            break
    return res


def tune():
    for kind, spawn in ((0, SPAWNS[0]), (1, SPAWNS[2]), (2, SPAWNS[4])):
        best = []
        for j0, cl, rl, fd in itertools.product(range(4, 13), (2, 3, 4, 5), (0, 1, 2, 3), (550, 800)):
            p = dict(j0=j0, gap=2, cl=cl, rl=rl, flip_d=fd)
            r = episode(spawn, [0], "still", p)
            if r["toucher"] != 0:
                continue
            best.append((r["first_touch"] - 0.01 * r["vy"], r["first_touch"], r["vy"], p))
        best.sort(key=lambda x: x[0])
        print("kind", kind, "spawn", spawn)
        for b in best[:3]:
            print("   first touch %2d  ball vy %5.0f  %s" % (b[1], b[2], b[3]))
        base = episode(spawn, [], "still")
        pl = episode(spawn, [0], "still", None) if False else None
    D.KICKOFFS[:] = SPAWNS


def test():
    print("scripted (blue or orange) vs plain boost-at-ball opponent; 'win' = scripted car touches first")
    tot = 0
    wins = 0
    for si, sp in enumerate(SPAWNS):
        for team in (0, 1):
            # opponent spawn is also drawn from the same single-element list (mirrored spawn), like a real kickoff
            r = episode(sp, [team], "plain", None, persp=team, fresh=True)
            ts = r["touches"]
            ok = r["pvy"] > 500
            tot += 1
            wins += int(ok)
            print("spawn %d %-6s scripted touch@%s plain touch@%s -> ball speed toward scripted car's attack direction %6.0f  %s" % (
                si, "blue" if team == 0 else "orange", ts[team], ts[1 - team], r["pvy"], "GOOD" if ok else "bad"))
    print("kickoffs where the ball ends up flying toward the opponent goal after the first contacts: %d / %d" % (wins, tot))
    # baseline: same, but the 'scripted' side is also plain (who wins when both just boost?)
    D.KICKOFFS[:] = SPAWNS


if __name__ == "__main__":
    {"tune": tune, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
