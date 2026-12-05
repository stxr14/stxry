"""Play stxry's latest checkpoint against ChronosV2 in the simulator and count the freestyle mechanics.

    .venv\Scripts\python.exe chronos_test.py [--pairs stxry:chronos] [--minutes 20] [--sample]

Reads Chronos's weights from the local RLBot bot pack. Private, offline testing only.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "bot"))
import core  # noqa: E402
from freestyle.chronos_opponent import ChronosBrain  # noqa: E402
from freestyle.env import build_env  # noqa: E402

torch.set_num_threads(2)
TABLE = core.make_lookup_table()


def v(x):
    return np.array([x.x, x.y, x.z], dtype=np.float64)


class World:
    def __init__(self, game):
        self.game = game
        pads = game.arena.get_boost_pads()
        pos = np.array([v(p.get_pos()) for p in pads])
        self.order = np.lexsort((pos[:, 0], pos[:, 1]))           # the standard (y, x) pad order
        self.pads_pos = pos[self.order]
        self.mirror_pad = np.array([int(np.argmin(np.linalg.norm(self.pads_pos[:, :2] - p[:2] * np.array([-1, 1]), axis=1)))
                                    for p in self.pads_pos])

    def update(self):
        g = self.game
        self.ball = g.arena.ball.get_state()
        cars = sorted(g.cars, key=lambda c: int(c.team))
        self.cars = [c.get_state() for c in cars]
        states = [p.get_state() for p in g.arena.get_boost_pads()]
        self.pads_active = np.array([1.0 if states[j].is_active else 0.0 for j in self.order])
        self.pads = np.array([1.0 if states[j].is_active else 1.0 / (1.0 + states[j].cooldown) for j in self.order])


class Agent:
    def __init__(self, kind, brains):
        self.kind, self.brains = kind, brains
        self.prev = np.zeros(8)

    def act(self, w, state, i, obs):
        if self.kind == "chronos":
            def info(cs):
                body = core.Body(v(cs.pos), v(cs.vel), v(cs.ang_vel), v(cs.rot_mat.forward), v(cs.rot_mat.up))
                return core.CarInfo(body, cs.boost / 100.0, bool(cs.is_on_ground), bool(cs.has_flip_or_jump()),
                                    bool(cs.is_demoed), bool(cs.has_jumped))
            ball = core.Body(v(w.ball.pos), v(w.ball.vel), v(w.ball.ang_vel))
            a = self.brains["chronos"].act(info(w.cars[i]), info(w.cars[1 - i]), ball, w.pads, self.prev, i == 1)
        else:
            a = self.brains["stxry"].act(obs)
        self.prev = TABLE[a]
        return a


KEYS = ["touches", "air touches (high)", "air dribbles (3+ air touches)", "flip resets (given by game)", "reset then flip into ball",
        "wall to air touch", "ceiling to air touch", "double touch", "goals", "goals finished in the air"]


class Counter:
    """Freestyle events of one car, from the raw simulator state."""

    def __init__(self):
        self.n = {k: 0 for k in KEYS}
        self.new_episode()

    def new_episode(self):
        self.had_flip, self.chain, self.last_air_touch, self.t_wall, self.t_ceil = True, 0, -999, -999, -999
        self.reset_t, self.flip_t, self.was_touch, self.last_touch_air = -999, -999, False, False

    def step(self, t, cs, ball, touched):
        p = v(cs.pos)
        flip = bool(cs.has_flip_or_jump())
        on = bool(cs.is_on_ground)
        d = float(np.linalg.norm(p - v(ball.pos)))
        off_surfaces = p[2] > 300 and abs(p[0]) < 3900 and abs(p[1]) < 4950 and p[2] < 1900
        if not self.had_flip and flip and off_surfaces and d < 230:
            self.n["flip resets (given by game)"] += 1
            self.reset_t = t
        if self.had_flip and not flip and self.reset_t > 0 and t - self.reset_t < 90 and bool(cs.has_flipped or cs.has_double_jumped):
            self.flip_t = t
            self.reset_t = -999                      # one use per reset
        self.had_flip = flip
        if on and p[2] > 1900:
            self.t_ceil = t
        elif on and p[2] > 300 and (abs(p[0]) > 3900 or abs(p[1]) > 4950) and d >= 230:
            self.t_wall = t
        if on and p[2] < 100:
            self.chain, self.last_air_touch = 0, -999
        new_touch = touched and not self.was_touch
        self.was_touch = touched
        if touched:
            self.last_touch_air = (not on) and p[2] > 250
        if not new_touch:
            return
        self.n["touches"] += 1
        if 0 <= t - self.flip_t <= 10:
            self.n["reset then flip into ball"] += 1
            self.flip_t = -999
        if on or p[2] < 300 or ball.pos.z < 300:
            return
        self.n["air touches (high)"] += 1
        gap = t - self.last_air_touch
        self.chain = self.chain + 1 if gap <= 30 else 1
        if self.chain == 3:
            self.n["air dribbles (3+ air touches)"] += 1
        if 10 <= gap <= 45:
            self.n["double touch"] += 1
        self.last_air_touch = t
        if t - self.t_ceil <= 45:
            self.n["ceiling to air touch"] += 1
            self.t_ceil = -999
        elif t - self.t_wall <= 30:
            self.n["wall to air touch"] += 1
            self.t_wall = -999


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="stxry:chronos")
    ap.add_argument("--minutes", type=float, default=10, help="game minutes per colour assignment")
    ap.add_argument("--sample", action="store_true", help="Chronos samples instead of taking its best action")
    a = ap.parse_args()
    ck = max(glob.glob(os.path.join("checkpoints", "mixed", "*")), key=lambda d: int(os.path.basename(d)))
    holder = []
    env = build_env("mixed", manager_out=holder)
    holder[0].p_play, holder[0].kickoff_frac = 1.0, 1.0
    w = World(env._game)
    brains = {"chronos": ChronosBrain(w.pads_pos, deterministic=not a.sample), "stxry": core.Policy(os.path.join(ck, "PPO_POLICY.pt"))}
    for pair in a.pairs.split(","):
        names = pair.split(":")
        counts = [Counter(), Counter()]          # by side of the pairing, not by colour
        total_steps = 0
        for swapped in (False, True):
            order = names[::-1] if swapped else names          # index 0 = blue
            agents = [Agent(k, brains) for k in order]
            slot = [1, 0] if swapped else [0, 1]               # which Counter each colour feeds
            steps = 0
            while steps < a.minutes * 60 * 15:
                obs, info = env.reset(return_info=True)
                state = info["state"]
                for ag in agents:
                    ag.prev = np.zeros(8)
                for c in counts:
                    c.new_episode()
                start = (state.blue_score, state.orange_score)
                done, t = False, 0
                while not done:
                    w.update()
                    acts = [agents[i].act(w, state, i, obs[i]) for i in range(2)]
                    obs, _, done, info = env.step(acts)
                    state = info["state"]
                    w.update()
                    t += 1
                    for i in range(2):
                        counts[slot[i]].step(t, w.cars[i], w.ball, bool(state.players[i].ball_touched))
                steps += t
                for i, scored in enumerate((state.blue_score > start[0], state.orange_score > start[1])):
                    if scored:
                        c = counts[slot[i]]
                        c.n["goals"] += 1
                        c.n["goals finished in the air"] += int(c.last_touch_air)
            total_steps += steps
        minutes = total_steps / 15 / 60
        print("\n%s vs %s - %.0f minutes of game (colours swapped half way)" % (names[0], names[1], minutes))
        print("  %-32s %10s %10s" % ("", names[0], names[1]))
        for k in KEYS:
            print("  %-32s %10d %10d" % (k, counts[0].n[k], counts[1].n[k]), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
