"""Mechanic drills with an automatic reverse curriculum.

Every episode the DrillManager picks either normal play or one drill. A drill places the cars/ball in a
set-up where the mechanic is possible, rewards the blue car for performing it, and reports success. Each drill
has a difficulty level L in [0, 1]: L = 0 starts right next to the finish of the mechanic, L = 1 starts from a
full set-up. The level rises automatically when the recent success rate is high (reverse curriculum).

Orange (the opponent) always plays normal play rewards, so blue's mechanics are practised against a real
challenger (this also trains fake-resistance). In the kickoff drill both cars get the kickoff reward.

Coordinates: blue attacks +Y (orange goal at y = +5120). Euler (pitch, yaw, roll): yaw pi/2 faces +Y,
roll +pi/2 puts the car on the right wall (x = +4096), roll -pi/2 the left wall, roll pi the ceiling.
"""
import json
import os
from collections import deque

import numpy as np
from rlgym_sim.utils import RewardFunction, TerminalCondition
from rlgym_sim.utils.common_values import BLUE_TEAM, ORANGE_TEAM
from rlgym_sim.utils.state_setters import StateSetter, RandomState

STEPS_PER_SEC = 15
GOAL_Y = 5120.0
GOAL_HALF_W = 892.0
GOAL_H = 642.0
CAR_MAX = 2300.0
HALF_PI = np.pi / 2


# ----------------------------------------------------------------------------- helpers
def fwd_vec(pitch, yaw):
    return np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])


def up_vec(pitch, yaw):
    return np.array([-np.sin(pitch) * np.cos(yaw), -np.sin(pitch) * np.sin(yaw), np.cos(pitch)])


def right_vec(pitch, yaw):
    return np.cross(up_vec(pitch, yaw), fwd_vec(pitch, yaw))


def set_car(c, pos, yaw=0.0, pitch=0.0, roll=0.0, vel=(0, 0, 0), boost=0.33):
    c.set_pos(*pos)
    c.set_rot(pitch, yaw, roll)
    c.set_lin_vel(*vel)
    c.set_ang_vel(0, 0, 0)
    c.boost = boost


def place_orange(sw, rng, y=4300.0, x_spread=600.0, boost=0.33):
    set_car(sw.cars[1], (rng.uniform(-x_spread, x_spread), y, 17.0), yaw=-HALF_PI, boost=boost)


def rel_to_car(car, vec):
    return np.array([np.dot(vec, car.forward()), np.dot(vec, car.right()), np.dot(vec, car.up())])


def own(player, state):
    """(car, ball) in the player's own attacking frame (orange gets the inverted frame)."""
    if player.team_num == ORANGE_TEAM:
        return player.inverted_car_data, state.inverted_ball
    return player.car_data, state.ball


def shot_quality(ball_pos, ball_vel, keeper_x):
    """How good a shot is (0..1): speed * on-target * how far from the keeper * corner bonus.
    Straight-line + gravity projection of the ball to the goal line (blue attacking frame)."""
    vy = ball_vel[1]
    if vy < 300:
        return 0.0
    t = (GOAL_Y - ball_pos[1]) / vy
    x = ball_pos[0] + ball_vel[0] * t
    z = ball_pos[2] + ball_vel[2] * t - 0.5 * 650.0 * t * t
    if abs(x) > GOAL_HALF_W - 60 or z > GOAL_H - 60 or z < 60:
        return 0.0
    speed = np.clip(np.linalg.norm(ball_vel) / 4500.0, 0.0, 1.0)
    away = np.clip(abs(x - keeper_x) / 1400.0, 0.0, 1.0)
    corner = 1.0 if abs(x) > 450 else 0.7
    return float(speed * (0.35 + 0.65 * away) * corner)


class Tracker:
    """Per-car bookkeeping shared by drills (wave-dash detection, flip-reset detection)."""

    def __init__(self):
        self.prev = {}

    def update(self, state):
        events = {}
        for p in state.players:
            pr = self.prev.get(p.car_id)
            speed = float(np.linalg.norm(p.car_data.linear_velocity))
            ev = {"dodged": False, "landed": False, "wavedash_gain": 0.0, "reset_gained": False}
            if pr is not None:
                if pr["has_flip"] and not p.has_flip and not p.on_ground:
                    ev["dodged"] = True
                    pr["dodge_speed"] = pr["speed"]
                    pr["dodge_t"] = 0
                if not pr["on_ground"] and p.on_ground and pr.get("dodge_t") is not None \
                        and pr["dodge_t"] < 12 and p.car_data.position[2] < 60:
                    ev["landed"] = True
                    ev["wavedash_gain"] = max(0.0, speed - pr.get("dodge_speed", speed))
                    pr["dodge_t"] = None
                # flip reset: the flip came back while off every arena surface and against the ball. (At that moment the game
                # reports the wheels as "on ground" because they are on the ball, so on_ground must not be checked.)
                cp = p.car_data.position
                if not pr["has_flip"] and p.has_flip and cp[2] > 300 and abs(cp[0]) < 3900 and abs(cp[1]) < 4950 \
                        and cp[2] < 1900 and np.linalg.norm(cp - state.ball.position) < 230:
                    ev["reset_gained"] = True
            cur = {"has_flip": p.has_flip, "on_ground": p.on_ground, "speed": speed,
                   "dodge_speed": (pr or {}).get("dodge_speed", speed),
                   "dodge_t": (pr or {}).get("dodge_t")}
            if cur["dodge_t"] is not None:
                cur["dodge_t"] += 1
            if ev["dodged"]:
                cur["dodge_speed"] = (pr or {}).get("speed", speed)
                cur["dodge_t"] = 0
            self.prev[p.car_id] = cur
            events[p.car_id] = ev
        return events


# ----------------------------------------------------------------------------- drills
def goal_bonus(state, ctx):
    """A goal made with the move is worth a lot; any other goal in a drill is worth almost nothing."""
    if state.blue_score > ctx["blue0"]:
        return 20.0 if "move_t" in ctx else 1.0
    return 0.0


def new_air_touch(p, state, mgr):
    """True on each separate touch with car and ball both off the ground (touch count kept in ctx["air_n"])."""
    ctx = mgr.ctx
    if not (p.ball_touched and not p.on_ground and p.car_data.position[2] > 300 and state.ball.position[2] > 300):
        return False
    new = mgr.t - ctx.get("air_t", -99) > 2
    ctx["air_t"] = mgr.t
    if new:
        ctx["air_n"] = ctx.get("air_n", 0) + 1
    return new


class Drill:
    goal_drill = False
    name = "drill"
    weight = 1.0
    max_seconds = 8.0
    both_cars = False  # True: both cars use the drill reward (kickoff)

    def setup(self, sw, L, rng, mgr):
        raise NotImplementedError

    def reward(self, p, state, prev_action, mgr):
        return 0.0

    def check(self, state, mgr):
        """-> (done, success)"""
        return False, False


class GoalDrill(Drill):
    """Success = the ball goes in AND the move was used to put it there. Doing the move without scoring does not count.
    Subclasses set ctx["move_t"] in track() when the touch that makes the move happens."""
    goal_drill = True
    finish_touch_must_score = False      # True: a later ordinary touch cancels it (flip reset / ceiling shot)
    window = 75                          # steps (5 s) the ball has to go in after the move

    def track(self, p, state, mgr):
        pass

    def dead(self, state, mgr):
        return False

    def check(self, state, mgr):
        p, ctx = state.players[0], mgr.ctx
        if self.finish_touch_must_score and "move_t" in ctx and p.ball_touched and mgr.t - ctx["move_t"] > 8:
            del ctx["move_t"]
        self.track(p, state, mgr)
        if state.blue_score > ctx["blue0"]:
            return True, "move_t" in ctx
        if "move_t" in ctx:
            over = mgr.t - ctx["move_t"] > self.window or (mgr.t - ctx["move_t"] > 12 and state.ball.linear_velocity[1] < -400)
            return bool(over), False
        return bool(self.dead(state, mgr)), False


class GluedAirDribble(GoalDrill):
    name = "glued_air_dribble"
    weight = 1.2
    max_seconds = 14.0

    def setup(self, sw, L, rng, mgr):
        Le = rng.uniform(0, L) if rng.random() < 0.7 else L
        if Le < 0.6:
            f = Le / 0.6
            yaw = HALF_PI + rng.uniform(-0.25, 0.25) * f
            pitch = 0.25
            pos = np.array([rng.uniform(-700, 700), rng.uniform(1200, 2600) - 3400 * f, rng.uniform(650, 1250)])
            vel = fwd_vec(pitch, yaw) * rng.uniform(900, 1500) + np.array([0, 0, 150])
            set_car(sw.cars[0], pos, yaw=yaw, pitch=pitch, vel=vel, boost=rng.uniform(0.6, 1.0))
            ball = pos + up_vec(pitch, yaw) * 125 + right_vec(pitch, yaw) * rng.uniform(-1, 1) * 70 * f \
                + fwd_vec(pitch, yaw) * rng.uniform(-1, 1) * 70 * f
            sw.ball.set_pos(*ball)
            sw.ball.set_lin_vel(*(vel + rng.uniform(-1, 1, 3) * 180 * f))
        else:
            f = (Le - 0.6) / 0.4
            yaw = HALF_PI + rng.uniform(-0.2, 0.2)
            pos = np.array([rng.uniform(-1200, 1200), rng.uniform(-3500, -1200), 17.0])
            vel = fwd_vec(0, yaw) * rng.uniform(900, 1500)
            set_car(sw.cars[0], pos, yaw=yaw, vel=vel, boost=1.0)
            sw.ball.set_pos(*(pos + fwd_vec(0, yaw) * (60 + 40 * f) + np.array([0, 0, 115])))
            sw.ball.set_lin_vel(*vel)
        place_orange(sw, rng)

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        rel = rel_to_car(c, b.position - c.position)
        d = np.linalg.norm(np.array([rel[0] - 20, rel[1], rel[2] - 125]))
        glue = float(np.exp(-d / 90.0))
        toward = np.clip(b.linear_velocity[1] / 3000.0, 0.0, 1.0)
        height = 1.0 if b.position[2] > 400 else 0.4
        r = 0.4 * glue * height + 0.4 * glue * toward
        mgr.ctx["glue_steps"] = mgr.ctx.get("glue_steps", 0) + (1 if glue > 0.5 else 0)
        return r + goal_bonus(state, mgr.ctx)

    def track(self, p, state, mgr):
        ctx = mgr.ctx
        new = new_air_touch(p, state, mgr)
        rel = rel_to_car(p.car_data, state.ball.position - p.car_data.position)
        if not p.on_ground and state.ball.position[2] > 300                 and np.linalg.norm(np.array([rel[0] - 20, rel[1], rel[2] - 125])) < 180:
            ctx["air_glued"] = ctx.get("air_glued", 0) + 1
        # the move: one second glued in the air (or three separate air touches), then keep it going into the net
        if ctx.get("air_glued", 0) >= 15 or ctx.get("air_n", 0) >= 3:
            if new or "move_t" not in ctx or p.ball_touched:
                ctx["move_t"] = mgr.t

    def dead(self, state, mgr):
        return state.ball.position[2] < 140 and mgr.t > 20


class FlipReset(GoalDrill):
    """A REAL flip reset only: the car starts with its jump and flip already used, and succeeds only when the game itself gives
    the flip back off the ball. Reverse curriculum: L = 0 starts just under the ball with the wheels up, L = 1 is a full approach."""
    name = "flip_reset"
    weight = 1.4
    max_seconds = 11.0
    finish_touch_must_score = True

    def setup(self, sw, L, rng, mgr):
        f = rng.uniform(0, L) if rng.random() < 0.7 else L
        side = rng.choice([-1, 1])
        ball = np.array([side * (rng.uniform(100, 800) + 2400 * f), rng.uniform(2200, 3200) - 1500 * f, rng.uniform(900, 1450)])
        ball_vel = np.array([0.0, rng.uniform(100, 500), rng.uniform(100, 350)])
        sw.ball.set_pos(*ball)
        sw.ball.set_lin_vel(*ball_vel)
        pos = ball + np.array([rng.uniform(-35, 35) * (1 + 3 * f) - side * 150 * f, rng.uniform(-35, 35) - 900 * f,
                               -(150 + 330 * f)])
        pos[2] = max(pos[2], 350)
        aim = ball - pos
        yaw = HALF_PI + f * (np.arctan2(aim[1], aim[0]) - HALF_PI)
        pitch = f * np.clip(np.arcsin(aim[2] / np.linalg.norm(aim)), -0.5, 1.0)
        roll = np.pi * (1.0 - min(1.0, 1.6 * f))               # wheels towards the ball at the easy end
        vel = (1 - f) * (ball_vel + np.array([0, 0, rng.uniform(250, 450)])) \
            + f * aim / np.linalg.norm(aim) * rng.uniform(700, 1300)
        set_car(sw.cars[0], pos, yaw=yaw, pitch=pitch, roll=roll, vel=vel, boost=rng.uniform(0.6, 1.0))
        mgr.ctx["flip_used"] = True                              # applied in env.py after the state is set
        place_orange(sw, rng)

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        ctx = mgr.ctx
        to_ball = b.position - c.position
        dist = np.linalg.norm(to_ball) + 1e-6
        dirb = to_ball / dist
        r = 0.0
        if not ctx.get("reset_flag"):                            # shaping: close in with the wheels first
            r += 0.15 * np.clip(np.dot(c.linear_velocity, dirb) / CAR_MAX, -1, 1)
            r += 0.35 * max(0.0, float(np.dot(-c.up(), dirb))) * float(np.exp(-dist / 500.0))
        if ctx.get("reset_step") == mgr.t:                       # set by check(): the game gave the flip back
            r += 12.0
        elif ctx.get("move_t") == mgr.t and not ctx.get("flipped_shot"):
            ctx["flipped_shot"] = True                           # hit it with the flip the reset gave
            r += 8.0 * float(np.clip(b.linear_velocity[1] / 5000.0, 0.0, 1.0)) \
                * (1.0 if shot_quality(b.position, b.linear_velocity, 0.0) > 0 else 0.4)
        return r + goal_bonus(state, ctx)

    def track(self, p, state, mgr):
        ctx = mgr.ctx
        ev = mgr.events.get(p.car_id, {})
        if ev.get("reset_gained") and not ctx.get("reset_flag"):
            ctx["reset_flag"] = True
            ctx["reset_step"] = mgr.t
        if ctx.get("reset_flag") and ev.get("dodged") and mgr.t > ctx["reset_step"]:
            ctx["flip_t"] = mgr.t                                # the regained flip is being used now
        if p.ball_touched and 0 <= mgr.t - ctx.get("flip_t", -99) <= 8:
            ctx["move_t"] = mgr.t
            ctx["flip_t"] = -99

    def dead(self, state, mgr):
        p = state.players[0]
        near = np.linalg.norm(p.car_data.position - state.ball.position) < 250
        return (p.on_ground and not near and mgr.t > 12) or (state.ball.position[2] < 140 and mgr.t > 10)


class DoubleTouch(GoalDrill):
    name = "double_touch"
    weight = 1.0
    max_seconds = 10.0

    def setup(self, sw, L, rng, mgr):
        Le = rng.uniform(0, L) if rng.random() < 0.7 else L
        side = rng.choice([-1, 1])
        ball = np.array([side * (rng.uniform(300, 1100) + 1900 * Le), rng.uniform(4350, 4700), rng.uniform(750, 1200)])
        sw.ball.set_pos(*ball)
        sw.ball.set_lin_vel(rng.uniform(-150, 150), rng.uniform(200, 500), rng.uniform(100, 300))
        back = 500 + 1100 * Le
        pos = ball + np.array([rng.uniform(-200, 200), -back, -(250 + 200 * Le)])
        pos[2] = max(pos[2], 250)
        aim = ball - pos
        yaw = np.arctan2(aim[1], aim[0])
        pitch = np.clip(np.arcsin(aim[2] / np.linalg.norm(aim)), -0.4, 1.0)
        set_car(sw.cars[0], pos, yaw=yaw, pitch=pitch, vel=aim / np.linalg.norm(aim) * rng.uniform(900, 1500),
                boost=rng.uniform(0.7, 1.0))
        place_orange(sw, rng, y=3800)

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        to_ball = b.position - c.position
        dist = np.linalg.norm(to_ball) + 1e-6
        ctx = mgr.ctx
        r = 0.12 * np.clip(np.dot(c.linear_velocity, to_ball / dist) / CAR_MAX, -1, 1)
        if b.position[1] > 4950 and not ctx.get("bb_hit"):
            ctx["bb_hit"] = True
            r += 1.5
        if p.ball_touched:
            if not ctx.get("touch1"):
                ctx["touch1"] = True
                r += 0.5 + 1.0 * float(b.linear_velocity[1] > 300)
            elif ctx.get("bb_hit") and not ctx.get("touch2"):
                ctx["touch2"] = True
                ctx["move_t"] = mgr.t
                r += 8.0 * float(np.clip(b.linear_velocity[1] / 5000.0, 0.0, 1.0))
        return r + goal_bonus(state, ctx)

    def dead(self, state, mgr):
        return state.ball.position[2] < 130 and mgr.t > 10


class CeilingShot(GoalDrill):
    name = "ceiling_shot"
    weight = 0.8
    max_seconds = 11.0
    finish_touch_must_score = True

    def setup(self, sw, L, rng, mgr):
        Le = rng.uniform(0, L) if rng.random() < 0.7 else L
        x = rng.uniform(-700, 700) * (1 + 1.5 * Le)
        y = rng.uniform(600, 2000) - 2100 * Le
        if Le < 0.5:
            pos = np.array([x, y, 2020.0])
            set_car(sw.cars[0], pos, yaw=HALF_PI, roll=np.pi, vel=(0, rng.uniform(900, 1400), 0), boost=0.8)
        else:
            side = rng.choice([-1, 1])
            pos = np.array([side * 4030.0, y, rng.uniform(1100, 1500)])
            set_car(sw.cars[0], pos, yaw=HALF_PI, roll=side * HALF_PI,
                    vel=(0, rng.uniform(800, 1200), rng.uniform(500, 900)), boost=1.0)
        # ball hangs near the ceiling just ahead of the car so it can be reached before it falls
        # (closer at low levels, farther at high levels)
        ahead = 450 + 1100 * Le
        sw.ball.set_pos(x, y + ahead, rng.uniform(1500, 1850))
        sw.ball.set_lin_vel(rng.uniform(-100, 100), rng.uniform(-100, 250), rng.uniform(150, 450))
        place_orange(sw, rng)

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        ctx = mgr.ctx
        to_ball = b.position - c.position
        dist = np.linalg.norm(to_ball) + 1e-6
        r = 0.1 * np.clip(np.dot(c.linear_velocity, to_ball / dist) / CAR_MAX, -1, 1)
        on_ceiling = c.position[2] > 1900 and c.up()[2] < -0.7
        if on_ceiling:
            r += 0.08
        if p.ball_touched and not ctx.get("touched"):
            ctx["touched"] = True
            ceil_touch = c.position[2] > 1300 and c.up()[2] < 0.2
            ctx["ceil_touch"] = ceil_touch
            r += 1.0 + (3.0 if ceil_touch else 0.0)
            r += (6.0 if ceil_touch else 1.5) * shot_quality(b.position, b.linear_velocity, 0.0)
            r += 1.5 * float(np.clip(b.linear_velocity[1] / 5000.0, 0, 1))
        if ctx.get("move_t") == mgr.t:
            r += 6.0 + 6.0 * shot_quality(b.position, b.linear_velocity, 0.0)
        return r + goal_bonus(state, ctx)

    def track(self, p, state, mgr):
        ctx = mgr.ctx
        c = p.car_data
        if p.on_ground and c.position[2] > 1900 and c.up()[2] < -0.7:
            ctx["ceiled"] = True
        left = ctx.get("ceiled") and not p.on_ground and c.position[2] < 1950
        if left and mgr.events.get(p.car_id, {}).get("dodged"):
            ctx["flip_t"] = mgr.t                                # using the flip kept from the ceiling
        if p.ball_touched and 0 <= mgr.t - ctx.get("flip_t", -99) <= 8:
            ctx["move_t"] = mgr.t
            ctx["flip_t"] = -99

    def dead(self, state, mgr):
        return state.ball.position[2] < 120 and mgr.t > 10


KICKOFFS = [  # (x, y, yaw) blue spawns
    (-2048.0, -2560.0, np.pi * 0.25),
    (2048.0, -2560.0, np.pi * 0.75),
    (-256.0, -3840.0, HALF_PI),
    (256.0, -3840.0, HALF_PI),
    (0.0, -4608.0, HALF_PI),
]


class Kickoff(Drill):
    name = "kickoff"
    weight = 2.0
    max_seconds = 6.0
    both_cars = True

    def setup(self, sw, L, rng, mgr):
        kb = KICKOFFS[rng.integers(len(KICKOFFS))]
        ko = KICKOFFS[rng.integers(len(KICKOFFS))]
        set_car(sw.cars[0], (kb[0], kb[1], 17.0), yaw=kb[2], boost=0.33)
        set_car(sw.cars[1], (-ko[0], -ko[1], 17.0), yaw=kb_to_orange_yaw(ko[2]), boost=0.33)
        sw.ball.set_pos(0, 0, 93.0)
        sw.ball.set_lin_vel(0, 0, 0)

    def reward(self, p, state, prev_action, mgr):
        c, b = own(p, state)
        ctx = mgr.ctx
        to_ball = b.position - c.position
        dist = np.linalg.norm(to_ball) + 1e-6
        r = 0.25 * np.clip(np.dot(c.linear_velocity, to_ball / dist) / CAR_MAX, -1, 1)
        ev = mgr.events.get(p.car_id, {})
        if ev.get("landed") and ev.get("wavedash_gain", 0) > 0:
            r += 1.2 * float(np.clip(ev["wavedash_gain"] / 700.0, 0, 1))
        if p.ball_touched:
            first = ctx.setdefault("first_touch", p.car_id)
            if first == p.car_id and not ctx.get(("scored", p.car_id)):
                ctx[("scored", p.car_id)] = True
                r += 4.0
                r += 3.0 * float(np.clip(b.linear_velocity[1] / 3000.0, -0.5, 1.0))
            else:
                r += 0.5
        # conceding / scoring
        if p.team_num == BLUE_TEAM:
            if state.orange_score > ctx["orange0"]:
                r -= 3.0
            if state.blue_score > ctx["blue0"]:
                r += 5.0
        else:
            if state.blue_score > ctx["blue0"]:
                r -= 3.0
            if state.orange_score > ctx["orange0"]:
                r += 5.0
        return r

    def check(self, state, mgr):
        if state.blue_score > mgr.ctx["blue0"] or state.orange_score > mgr.ctx["orange0"]:
            return True, state.blue_score > mgr.ctx["blue0"]
        if mgr.ctx.get("first_touch") is not None:
            mgr.ctx.setdefault("touch_t", mgr.t)
            if mgr.t - mgr.ctx["touch_t"] > 30:
                won = mgr.ctx["first_touch"] == state.players[0].car_id and state.ball.position[1] > 0
                return True, bool(won)
        return False, False


def kb_to_orange_yaw(yaw_blue):
    """Orange kickoff yaw: mirror of the blue spawn (rotate by pi)."""
    return yaw_blue + np.pi


class WallDash(GoalDrill):
    """Wall dash = chain-dash on / near a side wall: dodge repeatedly to build speed with (almost) no boost, often
    followed by a wall-to-ground transfer (jump off the wall, wave-dash on landing to keep the speed).
    No ball touch is rewarded: the ball is only a far-away direction marker."""
    name = "wall_dash"
    weight = 0.9
    max_seconds = 10.0
    window = 120

    def setup(self, sw, L, rng, mgr):
        side = rng.choice([-1, 1])
        y = rng.uniform(-1500, 800) - 2000 * L
        speed = rng.uniform(700, 1300)
        if L < 0.25 and rng.random() < 0.5:
            # easiest: chain-dash on the ground (the base skill), no boost
            set_car(sw.cars[0], (rng.uniform(-1500, 1500), y, 17.0), yaw=HALF_PI, vel=(0, speed, 0), boost=0.0)
        else:
            set_car(sw.cars[0], (side * 4040.0, y, rng.uniform(300, 900)), yaw=HALF_PI, roll=side * HALF_PI,
                    vel=(0, speed, 0), boost=0.0)
        sw.ball.set_pos(rng.uniform(-300, 300), 3800.0, 93.0)  # far marker ahead, not a target to hit
        sw.ball.set_lin_vel(0, 0, 0)
        place_orange(sw, rng, y=4800)

    def reward(self, p, state, prev_action, mgr):
        c = p.car_data
        ctx = mgr.ctx
        ctx.setdefault("window", 0)
        ctx.setdefault("wd", 0)
        ctx.setdefault("max_speed", 0.0)
        speed = float(np.linalg.norm(c.linear_velocity))
        fwd_speed = float(c.linear_velocity[1])  # blue drives toward +Y
        prev = ctx.get("prev_speed", speed)
        ev = mgr.events.get(p.car_id, {})
        near_wall = abs(c.position[0]) > 3650
        r = 0.3 * float(np.clip((fwd_speed - 900.0) / 1200.0, 0.0, 1.0))
        if speed < 500:
            r -= 0.05
        if ev.get("dodged") and near_wall:
            ctx["window"] = 10  # speed gained in the next steps is credited to the wall dash
            ctx["wd"] += 1
        if ctx["window"] > 0:
            r += 0.8 * float(np.clip((speed - prev) / 150.0, 0.0, 1.0))
            ctx["window"] -= 1
        if ev.get("landed") and ev.get("wavedash_gain", 0) > 0:
            r += 1.2 * float(np.clip(ev["wavedash_gain"] / 700.0, 0, 1))  # wall transfer / wave dash landing
            ctx["wd"] += 1
        ctx["prev_speed"] = speed
        ctx["max_speed"] = max(ctx["max_speed"], speed)
        if p.boost_amount > 0.01:
            r -= 0.05  # drill starts with empty boost; picking up pads is not the point
        to_ball = state.ball.position - c.position
        if ctx["wd"] >= 1:                                       # dashed: now take the speed to the ball
            r += 0.1 * float(np.clip(np.dot(c.linear_velocity, to_ball / (np.linalg.norm(to_ball) + 1e-6)) / CAR_MAX, -1, 1))
        return r + goal_bonus(state, ctx)

    def track(self, p, state, mgr):
        ev = mgr.events.get(p.car_id, {})
        dashed = (ev.get("dodged") and abs(p.car_data.position[0]) > 3650) \
            or (ev.get("landed") and ev.get("wavedash_gain", 0) > 0)
        if dashed and "move_t" not in mgr.ctx:
            mgr.ctx["move_t"] = mgr.t


class PrecisionShot(GoalDrill):
    name = "precision_shot"
    weight = 2.2
    max_seconds = 7.0

    def setup(self, sw, L, rng, mgr):
        Le = rng.uniform(0, L) if rng.random() < 0.7 else L
        pos = np.array([rng.uniform(-2600, 2600), rng.uniform(300, 2600), 17.0])
        tgt = np.array([rng.uniform(-900, 900), GOAL_Y, 300])
        yaw = np.arctan2(tgt[1] - pos[1], tgt[0] - pos[0]) + rng.uniform(-1, 1) * 0.6 * Le
        dist = 450 + 500 * Le
        set_car(sw.cars[0], pos, yaw=yaw, vel=fwd_vec(0, yaw) * rng.uniform(900, 1500), boost=rng.uniform(0.4, 1.0))
        ball = pos + fwd_vec(0, yaw) * dist
        ball[2] = 93.0 + (rng.uniform(0, 450) * Le)
        sw.ball.set_pos(*ball)
        sw.ball.set_lin_vel(rng.uniform(-300, 300) * Le, rng.uniform(-200, 500) * Le, rng.uniform(0, 400) * Le)
        kx = rng.uniform(-900, 900)
        set_car(sw.cars[1], (kx, rng.uniform(4300, 4900), 17.0), yaw=-HALF_PI, boost=0.33)

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        ctx = mgr.ctx
        to_ball = b.position - c.position
        dist = np.linalg.norm(to_ball) + 1e-6
        r = 0.1 * np.clip(np.dot(c.linear_velocity, to_ball / dist) / CAR_MAX, -1, 1)
        if p.ball_touched and not ctx.get("touched"):
            ctx["touched"] = True
            keeper_x = state.players[1].car_data.position[0]
            q = shot_quality(b.position, b.linear_velocity, keeper_x)
            ctx["quality"] = q
            r += 0.3 + 7.0 * q
        return r + goal_bonus(state, ctx)

    def track(self, p, state, mgr):
        if p.ball_touched:
            mgr.ctx["move_t"] = mgr.t


class Flick(Drill):
    name = "flick"
    weight = 1.8
    max_seconds = 8.0

    def setup(self, sw, L, rng, mgr):
        Le = rng.uniform(0, L) if rng.random() < 0.7 else L
        yaw = HALF_PI + rng.uniform(-0.25, 0.25)
        pos = np.array([rng.uniform(-1500, 1500), rng.uniform(-2500, 500), 17.0])
        vel = fwd_vec(0, yaw) * rng.uniform(700, 1500)
        set_car(sw.cars[0], pos, yaw=yaw, vel=vel, boost=rng.uniform(0.5, 1.0))
        sw.ball.set_pos(*(pos + fwd_vec(0, yaw) * (70 + 50 * Le) + np.array([0, 0, 112])))
        sw.ball.set_lin_vel(*vel)
        place_orange(sw, rng, y=rng.uniform(2200, 3800))

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        ctx = mgr.ctx
        rel = rel_to_car(c, b.position - c.position)
        carry = float(np.exp(-np.linalg.norm(np.array([rel[0] - 40, rel[1], rel[2] - 112])) / 90.0))
        # carrying only pays for the first ~3 s so that dribbling forever is not a local optimum
        if p.on_ground and carry > 0.3:
            ctx["carry_steps"] = ctx.get("carry_steps", 0) + 1
        fade = max(0.0, 1.0 - ctx.get("carry_steps", 0) / 45.0)
        r = fade * (0.1 * carry + 0.2 * carry * float(np.clip(b.linear_velocity[1] / 2500.0, 0, 1)))
        speed_ball = float(np.linalg.norm(b.linear_velocity))
        # stepping stones: jumping while the ball is on the car, then touching it in the air at speed
        if not p.on_ground and carry > 0.3 and not ctx.get("jumped_carry"):
            ctx["jumped_carry"] = True
            r += 0.4
        if p.ball_touched and not p.on_ground and ctx.get("jumped_carry") and not ctx.get("air_touch"):
            ctx["air_touch"] = True
            r += 1.0 * float(np.clip((speed_ball - 1200.0) / 1200.0, 0, 1))
        if p.ball_touched and not p.on_ground and speed_ball > 1800 and not ctx.get("flicked"):
            ctx["flicked"] = True
            q = shot_quality(b.position, b.linear_velocity, state.players[1].car_data.position[0])
            ctx["quality"] = q
            r += 2.0 + 6.0 * q + 3.0 * float(np.clip(b.linear_velocity[1] / 5000.0, 0, 1))
        if state.blue_score > ctx["blue0"]:
            r += 8.0
        return r

    def check(self, state, mgr):
        if state.blue_score > mgr.ctx["blue0"]:
            return True, True
        if mgr.ctx.get("flicked") and mgr.t - mgr.ctx.setdefault("flick_t", mgr.t) > 35:
            return True, mgr.ctx.get("quality", 0) >= 0.25 or state.ball.linear_velocity[1] > 2200
        rel = rel_to_car(state.players[0].car_data, state.ball.position - state.players[0].car_data.position)
        if np.linalg.norm(rel) > 700 and mgr.t > 10 and not mgr.ctx.get("flicked"):
            return True, False
        return False, False


class Defense(Drill):
    """Anti-fake drill: blue defends against an attacking orange. Blue is punished for committing early
    (jumping/dodging while the opponent is closer to the ball) and for being out of position."""
    name = "defense"
    weight = 1.4
    max_seconds = 9.0

    def setup(self, sw, L, rng, mgr):
        bx = rng.uniform(-2200, 2200)
        by = rng.uniform(-3200, -800)
        sw.ball.set_pos(bx, by, 93.0)
        sw.ball.set_lin_vel(rng.uniform(-300, 300), rng.uniform(-900, 200), 0)
        set_car(sw.cars[0], (rng.uniform(-600, 600), rng.uniform(-4700, -3600), 17.0), yaw=HALF_PI, boost=0.33)
        # attacker behind the ball, facing it, with speed
        att = np.array([bx + rng.uniform(-400, 400), by + rng.uniform(600, 1500), 17.0])
        aim = np.array([bx, by]) - att[:2]
        set_car(sw.cars[1], att, yaw=np.arctan2(aim[1], aim[0]),
                vel=np.append(aim / np.linalg.norm(aim) * rng.uniform(600, 1400), 0), boost=rng.uniform(0.3, 1.0))

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        ctx = mgr.ctx
        opp = state.players[1].car_data
        goal = np.array([0.0, -GOAL_Y, 0.0])
        gb = b.position[:2] - goal[:2]
        gb_n = gb / (np.linalg.norm(gb) + 1e-6)
        off = np.array([c.position[0] - goal[0], c.position[1] - goal[1]])
        along = np.dot(off, gb_n)
        lateral = np.linalg.norm(off - along * gb_n)
        r = 0.08 * float(np.exp(-lateral / 450.0)) * float(0.2 < along / (np.linalg.norm(gb) + 1e-6) < 0.9)
        d_me = np.linalg.norm(b.position - c.position)
        d_opp = np.linalg.norm(b.position - opp.position)
        jumped = prev_action is not None and len(prev_action) > 5 and prev_action[5] > 0.5
        if jumped and d_me > 1100 and d_opp < d_me:
            r -= 0.35  # got baited into committing
        if p.ball_touched:
            if b.linear_velocity[1] > -200:
                r += 2.0 + 1.5 * float(np.clip(b.linear_velocity[1] / 3000.0, 0, 1))
            else:
                r += 0.2
        if state.orange_score > ctx["orange0"]:
            r -= 6.0
        if state.blue_score > ctx["blue0"]:
            r += 6.0
        return r

    def check(self, state, mgr):
        if state.orange_score > mgr.ctx["orange0"]:
            return True, False
        if state.blue_score > mgr.ctx["blue0"]:
            return True, True
        if mgr.t > 75 and state.ball.position[1] > -2000:
            return True, True
        return False, False


class Save(Drill):
    """Shot-stopping: a shot is flying at blue's goal. Reward intercepting and clearing it (incl. high/aerial saves)."""
    name = "save"
    weight = 1.8
    max_seconds = 6.0

    def setup(self, sw, L, rng, mgr):
        Le = rng.uniform(0, L) if rng.random() < 0.7 else L
        shooter_x = rng.uniform(-2500, 2500)
        start = np.array([shooter_x, rng.uniform(-2600, -1200), rng.uniform(150, 350 + 700 * Le)])
        tx = rng.uniform(-1, 1) * (250 + 600 * Le)
        tz = rng.uniform(120, 250 + 350 * Le)
        target = np.array([tx, -GOAL_Y, tz])
        d = target - start
        speed = 1400 + 2200 * Le * rng.uniform(0.5, 1.0)
        vel = d / np.linalg.norm(d) * speed
        # lob so it arrives at tz under gravity-free approximation; add some z arc for higher levels
        vel[2] += 200 * Le * rng.uniform(0, 1)
        sw.ball.set_pos(*start)
        sw.ball.set_lin_vel(*vel)
        set_car(sw.cars[0], (rng.uniform(-700, 700), rng.uniform(-4600, -3300), 17.0), yaw=HALF_PI, boost=rng.uniform(0.3, 1.0))
        set_car(sw.cars[1], (shooter_x, start[1] + 1200, 17.0), yaw=-HALF_PI, boost=0.33)
        mgr.ctx["shot_speed"] = speed

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        ctx = mgr.ctx
        # where will the ball cross our goal line (straight line + gravity)?
        vy = b.linear_velocity[1]
        r = 0.0
        if vy < -200 and b.position[1] > -GOAL_Y:
            t = (-GOAL_Y - b.position[1]) / vy
            cross = np.array([b.position[0] + b.linear_velocity[0] * t,
                              b.position[2] + b.linear_velocity[2] * t - 0.5 * 650 * t * t])
            on_target = abs(cross[0]) < GOAL_HALF_W and 0 < cross[1] < GOAL_H
            if on_target:
                # be at the ball's path: lateral error to the crossing point (and height)
                err = np.linalg.norm(np.array([c.position[0] - cross[0], 0.4 * (c.position[2] - cross[1])]))
                r += 0.15 * float(np.exp(-err / 500.0))
        if p.ball_touched and not ctx.get("saved"):
            ctx["saved"] = True
            ctx["save_t"] = mgr.t
            if b.linear_velocity[1] > -300:
                r += 6.0 + 2.0 * float(np.clip(b.linear_velocity[1] / 3000.0, 0.0, 1.0))
            else:
                r += 0.5
        if state.orange_score > ctx["orange0"]:
            r -= 6.0
        return r

    def check(self, state, mgr):
        if state.orange_score > mgr.ctx["orange0"]:
            return True, False
        if mgr.ctx.get("saved") and mgr.t - mgr.ctx["save_t"] > 20:
            return True, state.ball.linear_velocity[1] > -300 or state.ball.position[1] > -4000
        if state.ball.linear_velocity[1] > 800 and mgr.t > 10:
            return True, True
        return False, False


class WallSetup(GoalDrill):
    """Take it to a side wall, let it climb, go up after it. Reverse curriculum in three steps:
    L < 0.35  already driving up the wall right behind the popped ball: just go and get it
    L < 0.7   on the ground, ball rolling to the wall ahead of the car
    else      the whole thing from the ground: boost the ball to the wall, let it go, follow it up"""
    name = "wall_setup"
    weight = 3.0
    max_seconds = 14.0

    def setup(self, sw, L, rng, mgr):
        Le = rng.uniform(0, L) if rng.random() < 0.7 else L
        side = float(rng.choice([-1.0, 1.0]))
        y = rng.uniform(200, 2200) - 2200 * Le
        if Le < 0.35:
            z, vz = rng.uniform(150, 400), rng.uniform(750, 1050)
            set_car(sw.cars[0], (side * 4079.0, y, z), yaw=0.0 if side > 0 else np.pi, pitch=HALF_PI,
                    vel=(0, 0, vz), boost=rng.uniform(0.7, 1.0))
            sw.ball.set_pos(side * 3975.0, y + rng.uniform(-40, 80), z + rng.uniform(220, 360))
            sw.ball.set_lin_vel(-side * rng.uniform(100, 280), rng.uniform(0, 200), vz + rng.uniform(50, 250))
            opp_y = rng.uniform(2500, 4300)
        else:
            if Le < 0.7:
                car_x, ahead, push = rng.uniform(2000, 2900), rng.uniform(300, 550), rng.uniform(1100, 1500)
            else:
                car_x, ahead, push = rng.uniform(400, 1800), rng.uniform(220, 400), rng.uniform(400, 900)
            fwd_y = rng.uniform(0.2, 0.55)                      # angled a little towards the opponent goal
            yaw = float(np.arctan2(fwd_y, side))
            d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            car = np.array([side * car_x, y, 17.0])
            set_car(sw.cars[0], car, yaw=yaw, vel=d * rng.uniform(700, 1200), boost=rng.uniform(0.6, 1.0))
            ball = car + d * ahead
            sw.ball.set_pos(ball[0], ball[1], 93.0)
            sw.ball.set_lin_vel(*(d * push))
            opp_y = rng.uniform(800, 4300)                      # sometimes the opponent is close
        mgr.ctx["side"] = side
        place_orange(sw, rng, y=opp_y, x_spread=1500.0)

    def reward(self, p, state, prev_action, mgr):
        c, b = p.car_data, state.ball
        ctx = mgr.ctx
        side = ctx.get("side", 1.0)
        to_ball = b.position - c.position
        dist = float(np.linalg.norm(to_ball)) + 1e-6
        r = 0.05 * float(np.clip(np.dot(c.linear_velocity, to_ball / dist) / CAR_MAX, -1, 1))
        if p.ball_touched and p.on_ground and c.position[2] < 100 and not ctx.get("pushed") \
                and 600 < b.linear_velocity[0] * side < 2200:
            ctx["pushed"] = True                                 # sent it to the wall at a pace it can climb with
            r += 1.0
        if b.position[2] > 350 and abs(b.position[0]) > 3400 and dist < 1200 and not ctx.get("climbed"):
            ctx["climbed"] = True                                # ball is up the wall and we are with it
            r += 1.0
        if c.position[2] > 220 and dist < 600 and ctx.get("follow", 0.0) < 1.5:
            ctx["follow"] = ctx.get("follow", 0.0) + 0.05        # following it up (capped)
            r += 0.05
        if ctx.get("air_step") == mgr.t:                         # set by check() on each new air touch
            n = ctx["air_n"]
            if n == 1:
                r += 4.0 + 2.0 * float(np.clip(b.linear_velocity[1] / 2000.0, -0.5, 1.0))
            elif n <= 5:
                r += 1.5
        return r + goal_bonus(state, ctx)

    def track(self, p, state, mgr):
        ctx = mgr.ctx
        if new_air_touch(p, state, mgr):
            ctx["air_step"] = mgr.t                              # reward() pays for it
            ctx["move_t"] = mgr.t
        if state.ball.position[2] > 350:
            ctx["high"] = True

    def dead(self, state, mgr):
        return mgr.ctx.get("high") and state.ball.position[2] < 120


ALL_DRILLS = [GluedAirDribble, FlipReset, DoubleTouch, CeilingShot, Kickoff, WallDash, PrecisionShot, Flick, Defense, Save,
              WallSetup]


# ----------------------------------------------------------------------------- manager + gym glue
class DrillManager:
    def __init__(self, p_play=0.3, seed=None, log_dir=None, start_level=0.0, classes=None):
        self.rng = np.random.default_rng(seed)
        self.p_play = p_play
        self.kickoff_frac = 0.3  # share of normal-play episodes that start from a kickoff
        self.drills = {d.name: d for d in (c() for c in (classes or ALL_DRILLS))}
        self.levels = {n: start_level for n in self.drills}
        self.hist = {n: deque(maxlen=60) for n in self.drills}
        self.counts = {n: 0 for n in self.drills}
        self.current = None
        self.ctx = {}
        self.events = {}
        self.tracker = Tracker()
        self.t = 0
        self.log_dir = log_dir
        self.episodes = 0
        self._rand_state = RandomState(ball_rand_speed=True, cars_rand_speed=True, cars_on_ground=False)
        # drills named in FREESTYLE_SKIP_DRILLS are never picked (none by default since V1.2)
        skip = {n.strip() for n in os.environ.get("FREESTYLE_SKIP_DRILLS", "").split(",") if n.strip()}
        w = np.array([0.0 if n in skip else d.weight for n, d in self.drills.items()])
        self._names = list(self.drills.keys())
        self._probs = w / w.sum()

    def force(self, name, level=None, p_play=0.0):
        """Testing helper: only run this drill (optionally at a fixed level)."""
        self._probs = np.array([1.0 if n == name else 0.0 for n in self._names])
        self.p_play = p_play
        if level is not None:
            self.levels[name] = level

    # -- episode start
    def begin(self, sw):
        self.ctx = {}
        self.events = {}
        self.tracker = Tracker()
        self.t = 0
        if self.rng.random() < self.p_play:
            self.current = None
            if self.rng.random() < self.kickoff_frac:
                # normal game that starts with a real kickoff (5 spawn types, both cars)
                self.drills["kickoff"].setup(sw, 0.0, self.rng, self)
                self.ctx["kickoff_start"] = True
            else:
                self._rand_state.reset(sw)
            return
        name = self._names[self.rng.choice(len(self._names), p=self._probs)]
        self.current = self.drills[name]
        self.current.setup(sw, self.levels[name], self.rng, self)
        if self.current.goal_drill and self.rng.random() > self.levels[name]:
            # easy end: the defender starts out in a corner, so the net is open (still ahead of us, which is what the
            # bot is used to seeing)
            corner = float(self.rng.choice([-1.0, 1.0]))
            set_car(sw.cars[1], (corner * self.rng.uniform(2600, 3300), self.rng.uniform(3900, 4600), 17.0), yaw=-HALF_PI,
                    boost=0.0)
        self.counts[name] += 1

    def start_state(self, state):
        self.ctx["blue0"] = state.blue_score
        self.ctx["orange0"] = state.orange_score
        self.events = self.tracker.update(state)

    # -- per step (called from the terminal condition, before rewards)
    def step(self, state):
        self.t += 1
        self.events = self.tracker.update(state)
        goal = state.blue_score > self.ctx["blue0"] or state.orange_score > self.ctx["orange0"]
        if self.current is None:
            return goal
        done, success = self.current.check(state, self)
        if goal and not done:
            done, success = True, state.blue_score > self.ctx["blue0"]
        if not done and self.t >= self.ctx.get("max_seconds", self.current.max_seconds) * STEPS_PER_SEC:
            done, success = True, False
        if done:
            self._finish(success)
        return done

    def _finish(self, success):
        n = self.current.name
        if self.ctx.get("graded", True):                  # a drill can keep easier attempts out of its level
            self.hist[n].append(1.0 if success else 0.0)
        if len(self.hist[n]) >= 30:
            rate = float(np.mean(self.hist[n]))
            if rate > (0.3 if self.current.goal_drill else 0.6):
                self.levels[n] = min(1.0, self.levels[n] + 0.05)
                self.hist[n].clear()
            elif rate < (0.02 if self.current.goal_drill else 0.1) and self.levels[n] > 0:
                self.levels[n] = max(0.0, self.levels[n] - 0.05)
                self.hist[n].clear()
        self.episodes += 1
        if self.log_dir and self.episodes % 20 == 0:
            self.dump()

    def dump(self):
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            data = {n: {"level": round(self.levels[n], 2), "episodes": self.counts[n],
                        "recent_success": (round(float(np.mean(self.hist[n])), 2) if self.hist[n] else None)}
                    for n in self.drills}
            with open(os.path.join(self.log_dir, f"worker_{os.getpid()}.json"), "w") as f:
                json.dump(data, f)
        except OSError:
            pass


class DrillSetter(StateSetter):
    def __init__(self, mgr):
        super().__init__()
        self.mgr = mgr

    def reset(self, state_wrapper):
        self.mgr.begin(state_wrapper)


class DrillTerminal(TerminalCondition):
    def __init__(self, mgr):
        super().__init__()
        self.mgr = mgr

    def reset(self, initial_state):
        self.mgr.start_state(initial_state)

    def is_terminal(self, current_state):
        return self.mgr.step(current_state)


class DrillReward(RewardFunction):
    """Blue: drill reward (or play reward); orange: play reward, except in two-sided drills (kickoff)."""

    def __init__(self, mgr, play_reward):
        super().__init__()
        self.mgr = mgr
        self.play = play_reward

    def reset(self, initial_state):
        self.play.reset(initial_state)

    def get_reward(self, player, state, previous_action):
        d = self.mgr.current
        if d is not None and (player.team_num == BLUE_TEAM or d.both_cars):
            r = float(d.reward(player, state, previous_action, self.mgr))
            ctx = self.mgr.ctx
            if d.goal_drill and ctx.get("move_t") == self.mgr.t and not ctx.get("aim_paid"):
                # stepping stone towards the goal: the move itself should send the ball at the net
                ctx["aim_paid"] = True
                b = state.ball
                to_goal = np.array([0.0, GOAL_Y + 200, 300.0]) - b.position
                toward = float(np.dot(b.linear_velocity, to_goal / (np.linalg.norm(to_goal) + 1e-6)))
                r += 4.0 * float(np.clip(toward / 3000.0, -0.5, 1.0)) + 6.0 * shot_quality(b.position, b.linear_velocity, 0.0)
            return r
        return float(self.play.get_reward(player, state, previous_action))

    def get_final_reward(self, player, state, previous_action):
        return self.get_reward(player, state, previous_action)
