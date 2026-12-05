"""Scripted behaviours for the stxry bot (pure python/numpy; no rlbot / rlgym imports so they can be tested in the simulator).

Everything works in the team's OWN frame: attacking toward +Y (orange passes inverted positions / vectors, which is a
rotation by pi about the z axis, so 'right' stays 'right').
"""
import numpy as np

# tuned in the simulator by tune_kickoff.py (kind: 0 = diagonal spawn, 1 = offset back spawn, 2 = center back spawn)
KICKOFF_PARAMS = {
    0: dict(j0=4, gap=2, cl=5, rl=1, flip_d=800),
    1: dict(j0=10, gap=2, cl=3, rl=1, flip_d=800),
    2: dict(j0=8, gap=2, cl=3, rl=1, flip_d=800),
}


def kickoff_kind(pos):
    if abs(pos[0]) > 1500:
        return 0
    return 2 if abs(pos[0]) < 60 else 1


def _row(throttle=1.0, steer=0.0, pitch=0.0, roll=0.0, jump=0.0, boost=1.0):
    # [throttle/boost, steer, pitch, yaw, roll, jump, boost, handbrake] - same layout as the 90-action table
    if jump:
        steer = 0.0  # the table has no jump/dodge actions with steering
    return np.array([throttle, steer, pitch, steer, roll, jump, boost, 0.0], dtype=np.float32)


class KickoffScript:
    """Boost straight at the ball, speedflip (diagonal flip + back-pitch cancel), then a front flip into the ball."""

    def __init__(self, params=None, max_steps=60):
        self.params = params
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.k = 0
        self.kind = None
        self.flip_start = None
        self.finished = False
        self.side = None

    def act(self, pos, fwd, right, on_ground, ball_pos, ball_speed):
        """-> 8-float action row, or None when the kickoff is over (hand control back to the policy)."""
        if self.finished or self.k >= self.max_steps or ball_speed > 80:
            self.finished = True
            return None
        pos, fwd, right, ball_pos = (np.asarray(x, dtype=np.float64) for x in (pos, fwd, right, ball_pos))
        if self.kind is None:
            self.kind = kickoff_kind(pos)
        p = self.params or KICKOFF_PARAMS[self.kind]
        tb = ball_pos - pos
        d = float(np.linalg.norm(tb[:2]))
        f2 = fwd[:2] / (np.linalg.norm(fwd[:2]) + 1e-9)
        t2 = tb[:2] / (d + 1e-9)
        cross = float(f2[0] * t2[1] - f2[1] * t2[0])  # > 0: ball is to the right (RL's +y is right of +x)
        steer = 0.0 if abs(cross) < 0.04 else float(np.sign(cross))
        if self.side is None or self.k <= p["j0"] + p["gap"]:
            # flip toward the ball's side; for straight-on spawns (ball almost dead ahead) always flip to the right
            lateral = float(np.dot(tb, right))
            self.side = 1.0 if (lateral >= 0 or abs(lateral) < 80) else -1.0
        side = self.side
        k = self.k
        self.k += 1

        j0, gap, cl, rl = p["j0"], p["gap"], p["cl"], p.get("rl", 0)
        # 1) the speedflip
        if k < j0:
            return _row(steer=steer)
        if k == j0:
            return _row(steer=steer, jump=1.0)
        if k < j0 + gap:
            return _row(steer=steer)                       # release jump, keep boosting
        if k == j0 + gap:
            return _row(pitch=-1.0, roll=side, jump=1.0)   # diagonal dodge toward the ball's side
        if k <= j0 + gap + cl:
            return _row(pitch=1.0, roll=side)              # cancel the front-flip rotation (pitch back) while air-rolling with the flip
        if k <= j0 + gap + cl + rl:
            return _row(roll=side)                         # keep rolling so the wheels come back down
        # 2) drive in, then flip into the ball
        if self.flip_start is None and d < p["flip_d"] and on_ground:
            self.flip_start = k
        if self.flip_start is not None:
            n = k - self.flip_start
            if n == 0:
                return _row(steer=steer, jump=1.0)
            if n == 1:
                return _row(steer=steer)
            if n == 2:
                return _row(pitch=-1.0, jump=1.0)
            return _row(steer=steer)
        return _row(steer=steer)


# ============================================================================== scripted gameplay
import math  # noqa: E402

try:
    from .core import predict_ball  # noqa: E402
except ImportError:  # imported as a top-level module by bot.py
    from core import predict_ball  # noqa: E402

OWN_GOAL = np.array([0.0, -5120.0, 0.0])
OPP_GOAL = np.array([0.0, 5120.0, 0.0])
HORIZONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


class Snap:
    """One car in the team's own frame."""

    def __init__(self, pos, vel, fwd, right, up, boost=0.0, on_ground=True, has_flip=True):
        self.pos, self.vel, self.fwd, self.right, self.up = (np.asarray(x, dtype=np.float64) for x in (pos, vel, fwd, right, up))
        self.boost, self.on_ground, self.has_flip = boost, on_ground, has_flip


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _angle_to(me, target):
    """Signed angle from the car's heading to the target on the ground plane; > 0 means the target is to the right."""
    f = _unit(me.fwd[:2])
    t = _unit(np.asarray(target[:2]) - me.pos[:2])
    return math.atan2(f[0] * t[1] - f[1] * t[0], float(np.dot(f, t)))


class Gameplay:
    """Scripted 1v1 on the ground: boost routes, shadow defense, clears, and fast shots at the corner away from the keeper.
    Returns None whenever the learned policy should act (ball in the air, car in the air / on a wall)."""

    def __init__(self):
        self.ko = KickoffScript()
        self.flip_n = None
        self.stuck = 0
        self.last = "none"

    # -- primitives
    def drive(self, me, target, boost=True, slow_dist=0.0, flip=None):
        ang = _angle_to(me, target)
        dist = float(np.linalg.norm(np.asarray(target[:2]) - me.pos[:2]))
        steer = 0.0 if abs(ang) < 0.07 else float(np.sign(ang))
        speed = float(np.linalg.norm(me.vel[:2]))
        hb = 1.0 if (abs(ang) > 1.25 and speed > 500 and dist > 400) else 0.0
        use_boost = boost and me.boost > 0.01 and abs(ang) < 0.22 and speed < 2250 and dist > max(600.0, 0.5 * speed)
        throttle = 1.0
        if slow_dist and dist < slow_dist:
            throttle, use_boost = (0.0 if speed > 350 else 1.0), False
        if abs(ang) > 2.4 and dist < 900 and speed < 700:  # target behind us: reverse
            throttle, steer, use_boost = -1.0, -steer, False
        return np.array([1.0 if use_boost else throttle, steer, 0, steer, 0, 0, 1.0 if use_boost else 0.0, hb], dtype=np.float32)

    def _flip_step(self, me, ball_pos):
        """jump -> release -> dodge into the ball."""
        n = self.flip_n
        self.flip_n += 1
        if n == 0:
            return _row(jump=1.0)
        if n == 1:
            return _row()
        if n == 2:
            return _row(pitch=-1.0, jump=1.0)
        self.flip_n = None
        return None

    def intercept(self, me, ball):
        fut = predict_ball(ball.pos, ball.vel)
        best = None
        for h, p in zip(HORIZONS, fut):
            t_car = max(0.0, float(np.linalg.norm(p[:2] - me.pos[:2])) - 110.0) / 1750.0
            if t_car <= h:
                return p, h
            best = (p, h)
        return best

    def pick_pad(self, me, pads, prefer_near=None):
        best, bd = None, 1e18
        for pos, active, big in pads:
            if not active:
                continue
            d = float(np.linalg.norm(pos[:2] - me.pos[:2])) * (0.45 if big else 1.0)
            if prefer_near is not None:
                d += 0.15 * float(np.linalg.norm(pos[:2] - prefer_near[:2]))
            if d < bd:
                best, bd = pos, d
        return best

    # -- main
    def act(self, me, opp, ball, pads, kickoff=False):
        if kickoff:
            row = self.ko.act(me.pos, me.fwd, me.right, me.on_ground, ball.pos, float(np.linalg.norm(ball.vel)))
            if row is not None:
                self.last = "kickoff"
                return row
        else:
            self.ko.reset()

        if self.flip_n is not None:                       # finish a started flip
            row = self._flip_step(me, ball.pos)
            if row is not None:
                self.last = "flip"
                return row
        if (not me.on_ground) or me.up[2] < 0.75:         # air / wall: the policy handles it
            self.last = "policy-air"
            return None

        speed = float(np.linalg.norm(me.vel[:2]))
        self.stuck = self.stuck + 1 if speed < 120 else 0
        if self.stuck > 20:                               # stuck: back out and turn
            self.last = "unstick"
            return np.array([-1.0, 1.0, 0, 1.0, 0, 0, 0, 0], dtype=np.float32) if self.stuck < 30 else _row(jump=1.0)

        icp, h = self.intercept(me, ball)
        t_me = max(0.0, float(np.linalg.norm(icp[:2] - me.pos[:2])) - 110.0) / 1750.0
        t_opp = max(0.0, float(np.linalg.norm(icp[:2] - opp.pos[:2])) - 110.0) / 1750.0
        if icp[2] > 330 and float(np.linalg.norm(icp[:2] - me.pos[:2])) < 2500:
            self.last = "policy-aerial"                   # the ball is going to be in the air: learned aerial / freestyle
            return None

        threat = icp[1] < -3800 and abs(icp[0]) < 1500 and ball.vel[1] < -300
        attack = (t_me <= t_opp + 0.25) or threat or (ball.pos[1] > 1500 and t_me <= t_opp + 0.6)
        # ---- boost: low boost and not needed on the ball -> grab pads
        if me.boost < 0.30 and not (t_me < 0.9 and attack):
            pad = self.pick_pad(me, pads, prefer_near=ball.pos if ball.pos[1] < 0 else OWN_GOAL)
            if pad is not None:
                self.last = "boost"
                return self.drive(me, pad, boost=me.boost < 0.15)
        if attack:
            return self.attack(me, opp, ball, icp, t_me, pads)
        return self.defend(me, opp, ball, pads)

    def aim_point(self, ball_pos, opp):
        """Where to send the ball: the corner away from the keeper (own frame, attacking +y)."""
        if ball_pos[1] < -2500:                           # deep in our half: clear to the side, away from the middle
            return np.array([float(np.sign(ball_pos[0]) or 1.0) * 3300.0, 1500.0, 0.0])
        side = -float(np.sign(opp.pos[0]) or 1.0)
        return np.array([side * 620.0, 5120.0, 0.0])

    def attack(self, me, opp, ball, icp, t_me, pads):
        self.last = "attack"
        P = icp.copy()
        aim = self.aim_point(P, opp)
        d = _unit(aim[:2] - P[:2])
        u = _unit(P[:2] - me.pos[:2])
        align = float(np.dot(u, d))
        dist = float(np.linalg.norm(P[:2] - me.pos[:2]))
        speed = float(np.linalg.norm(me.vel[:2]))
        # hard hit: flip into the ball when close, lined up, ball low and reachable
        if me.on_ground and me.has_flip and P[2] < 260 and dist < 240 + 0.2 * speed and align > 0.55 and abs(_angle_to(me, P)) < 0.45:
            self.flip_n = 0
            return self._flip_step(me, P)
        if align > 0.7 or dist < 450:
            target = np.array([P[0], P[1], 0.0])
        else:                                             # swing around to get behind the ball
            back = np.array([P[0] - d[0] * 650.0, P[1] - d[1] * 650.0, 0.0])
            back[0] = float(np.clip(back[0], -3500, 3500))
            back[1] = float(np.clip(back[1], -4700, 4700))
            target = back
        return self.drive(me, target, boost=True)

    def defend(self, me, opp, ball, pads):
        # shadow: stand between the ball and our goal, back from the play
        to_goal = _unit(OWN_GOAL[:2] - ball.pos[:2])
        back = float(np.clip(0.5 * np.linalg.norm(ball.pos[:2] - OWN_GOAL[:2]), 1100.0, 3200.0))
        spot = ball.pos[:2] + to_goal * back
        spot = np.array([float(np.clip(spot[0], -1800, 1800)), float(np.clip(spot[1], -4400, 3000)), 0.0])
        if me.boost < 0.6:
            pad = self.pick_pad(me, pads, prefer_near=spot)
            if pad is not None and float(np.linalg.norm(pad[:2] - me.pos[:2])) < 2600:
                self.last = "boost-shadow"
                return self.drive(me, pad, boost=False)
        self.last = "shadow"
        return self.drive(me, spot, boost=False, slow_dist=350.0)
