"""ChronosV2 as stxry's training and test opponent (V1.2 on). Chronos is not part of the bot any more.

The weights are read from the locally installed RLBot bot pack and are not copied into this project. The input layout
follows its public source (AdvancedObsPadded(3), DefaultAction(true)).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "bot"))
import core  # noqa: E402

CHRONOS_DIR = (Path(os.environ.get("LOCALAPPDATA", "")) / "RLBot5" / "bots" / "bob_build_x86_64-windows" / "ChronosV2"
                   / "x86_64-pc-windows-msvc")
TABLE = core.make_lookup_table()
# a mirrored player has steer / yaw / roll negated
MIRROR_IDX = np.array([int(np.where((TABLE == row * np.array([1, -1, 1, -1, -1, 1, 1, 1])).all(1))[0][0]) for row in TABLE])
IS_JUMP = TABLE[:, 5] > 0
IS_BOOST = TABLE[:, 6] > 0
POS_COEF, VEL_COEF, ANG_COEF = 1 / 5000.0, 1 / 2300.0, 1 / 3.0
_INV = np.array([-1.0, -1.0, 1.0])
_X = np.array([-1.0, 1.0, 1.0])


def available():
    return (CHRONOS_DIR / "POLICY.lt").exists() and (CHRONOS_DIR / "SHARED_HEAD.lt").exists()


CACHE_DIR = Path(__file__).parent.parent / "logs" / "chronos_shared"


class SharedNet:
    """Chronos's network in numpy, reading its weights from memory-mapped files.

    Every training worker maps the same files, so there is one copy in RAM and in the CPU cache. With a copy per process
    (plain torch) 16 workers ran into the memory bandwidth limit and were no faster than 8.
    """

    def __init__(self):
        self.build_cache()
        n = len(list(CACHE_DIR.glob("w*.npy")))
        self.layers = [(np.asarray(np.load(CACHE_DIR / ("w%02d.npy" % i), mmap_mode="r")),
                        np.asarray(np.load(CACHE_DIR / ("b%02d.npy" % i), mmap_mode="r"))) for i in range(n)]

    @staticmethod
    def build_cache():
        """Write the weights out as .npy files (once; again if the bot pack's files are newer)."""
        source = [CHRONOS_DIR / "SHARED_HEAD.lt", CHRONOS_DIR / "POLICY.lt"]
        done = CACHE_DIR / "done"
        if done.exists() and done.stat().st_mtime >= max(f.stat().st_mtime for f in source):
            return
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        weights = []
        for f in source:
            weights += [t.numpy().astype(np.float32) for t in torch.jit.load(str(f), map_location="cpu").state_dict().values()]
        for i in range(len(weights) // 2):
            np.save(CACHE_DIR / ("w%02d.npy" % i), np.ascontiguousarray(weights[2 * i]))
            np.save(CACHE_DIR / ("b%02d.npy" % i), np.ascontiguousarray(weights[2 * i + 1]))
        done.touch()

    def __call__(self, v):
        # linear layers have a 2-D weight and are followed by a LayerNorm (1-D weight) + ReLU; the last one is plain
        for w, b in self.layers:
            if w.ndim == 2:
                v = w.dot(v)
                v += b
            else:
                v -= v.mean()
                v *= w / np.sqrt(v.dot(v) / v.size + 1e-5, dtype=np.float32)
                v += b
                np.maximum(v, 0, out=v)
        return v


class ChronosBrain:
    def __init__(self, pads_pos, deterministic=True):
        """pads_pos: (34, 3) pad positions in any order; act() takes the pad values in that same order."""
        pads_pos = np.asarray(pads_pos, dtype=np.float64)
        self.order = np.lexsort((pads_pos[:, 0], pads_pos[:, 1]))      # the standard (y, x) order
        ordered = pads_pos[self.order]
        self.mirror_pad = np.array([int(np.argmin(np.linalg.norm(ordered[:, :2] - p[:2] * np.array([-1, 1]), axis=1)))
                                    for p in ordered])
        self.net = SharedNet()
        self.det = deterministic
        # repeatable when deterministic; otherwise seeded by the OS so every training worker mixes differently
        self.rng = np.random.default_rng(0 if deterministic else None)

    @staticmethod
    def _block(car, inv, mirror, ball_pos, ball_vel):
        c = car.body
        pos, vel, ang, fwd, up = c.pos, c.vel, c.ang, c.fwd, c.up
        right = np.cross(up, fwd)
        if inv:
            pos, vel, ang, fwd, right, up = (a * _INV for a in (pos, vel, ang, fwd, right, up))
        if mirror:
            pos, vel, fwd, up = pos * _X, vel * _X, fwd * _X, up * _X
            right = right * -_X
            ang = ang * -_X
        rot = np.stack([fwd, right, up])
        return np.concatenate([pos * POS_COEF, fwd, up, vel * VEL_COEF, ang * ANG_COEF, (rot @ ang) * ANG_COEF,
                               (rot @ (ball_pos - pos)) * POS_COEF, (rot @ (ball_vel - vel)) * VEL_COEF,
                               [car.boost, float(car.on_ground), float(car.has_flip), float(car.demoed),
                                float(car.has_jumped)]])

    def _logits(self, me, enemy, ball, pads, prev_action, orange):
        """Masked action logits in Chronos's own (possibly left-right mirrored) frame, and whether it mirrored."""
        inv = bool(orange)
        mx = (me.body.pos * (_INV if inv else 1.0))[0] > 0
        bp, bv, ba = ball.pos, ball.vel, ball.ang
        if inv:
            bp, bv, ba = bp * _INV, bv * _INV, ba * _INV
        if mx:
            bp, bv, ba = bp * _X, bv * _X, ba * -_X
        sign = -1 if mx else 1
        prev = prev_action * np.array([1, sign, 1, sign, sign, 1, 1, 1])
        pads = np.asarray(pads, dtype=np.float64)[self.order]
        if inv:
            pads = pads[::-1]
        if mx:
            pads = pads[self.mirror_pad]
        blocks = [bp * POS_COEF, bv * VEL_COEF, ba * ANG_COEF, prev, pads, self._block(me, inv, mx, bp, bv),
                  np.zeros(29), np.zeros(29)]
        opponents = [self._block(enemy, inv, mx, bp, bv), np.zeros(29), np.zeros(29)]
        self.rng.shuffle(opponents)
        obs = np.concatenate(blocks + opponents).astype(np.float32)
        logits = self.net(obs)
        mask = np.zeros(90, dtype=bool)
        if me.on_ground:
            mask[:24] = True
        else:
            mask[24:] = ~IS_JUMP[24:]
        if me.boost <= 0:
            mask &= ~IS_BOOST
        if me.has_flip:
            mask |= IS_JUMP
        return np.where(mask, logits, -np.inf), mx

    def probs(self, me, enemy, ball, pads, prev_action, orange):
        """Probability of each action of the shared table, in world frame (what distill.py copies)."""
        logits, mx = self._logits(me, enemy, ball, pads, prev_action, orange)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        if not mx:
            return p.astype(np.float32)
        return np.bincount(MIRROR_IDX, weights=p, minlength=90).astype(np.float32)

    def act(self, me, enemy, ball, pads, prev_action, orange):
        """me / enemy: core.CarInfo, ball: core.Body, all in world coordinates. pads: 34 values, 1 = ready,
        otherwise 1 / (1 + seconds until it respawns). Returns an index into the shared 90-action table."""
        logits, mx = self._logits(me, enemy, ball, pads, prev_action, orange)
        if self.det:
            a = int(np.argmax(logits))
        else:
            p_ = np.exp(logits - logits.max())
            a = int(self.rng.choice(90, p=p_ / p_.sum()))
        return int(MIRROR_IDX[a]) if mx else a


def _v(x):
    return np.array([x.x, x.y, x.z], dtype=np.float64)


def _car(cs):
    body = core.Body(_v(cs.pos), _v(cs.vel), _v(cs.ang_vel), _v(cs.rot_mat.forward), _v(cs.rot_mat.up))
    return core.CarInfo(body, cs.boost / 100.0, bool(cs.is_on_ground), bool(cs.has_flip_or_jump()), bool(cs.is_demoed),
                        bool(cs.has_jumped))


class SimChronos:
    """Chronos driving one car of an rlgym_sim game, straight from the raw simulator state."""

    def __init__(self, game, deterministic=True):
        self.game = game
        pads = game.arena.get_boost_pads()
        self.brain = ChronosBrain(np.array([_v(p.get_pos()) for p in pads]), deterministic)
        self.reset()

    def reset(self):
        self.prev = {0: np.zeros(8), 1: np.zeros(8)}

    def act(self, i):
        """i: 0 = blue, 1 = orange. Returns an index into the shared 90-action table."""
        a = self.brain.act(*self._inputs(i))
        self.prev[i] = TABLE[a]
        return a

    def probs(self, i):
        """What Chronos would do with car i. The caller sets self.prev[i] to the action the car really takes."""
        return self.brain.probs(*self._inputs(i))

    def _inputs(self, i):
        cars = [c.get_state() for c in sorted(self.game.cars, key=lambda c: int(c.team))]
        b = self.game.arena.ball.get_state()
        states = [p.get_state() for p in self.game.arena.get_boost_pads()]
        pads = np.array([1.0 if s.is_active else 1.0 / (1.0 + s.cooldown) for s in states])
        ball = core.Body(_v(b.pos), _v(b.vel), _v(b.ang_vel))
        return _car(cars[i]), _car(cars[1 - i]), ball, pads, self.prev[i], i == 1
