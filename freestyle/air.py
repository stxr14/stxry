"""The freestyle network's training: slow carry to the net, flip reset chains, double tap (V1.2).

Plan: docs/superpowers/specs/2026-12-04-freestyle-network-design.md. A second network learns only these; the bot switches
to it when it is safe (bot/core.py freestyle_takeover). Blue is the learner; orange is parked or driven by a frozen copy
of the match network.

The learner's observation is the usual 143 values plus core.AIR_EXTRA: resets done, resets wanted, whether a double tap
is wanted, whether the backboard has been hit, how long it has carried, that it is freestyling, and how many controlled
air touches it has made. Without them it could not know whether to touch, go for a reset or finish.

The reset chains want touches first: after the setup, core.TOUCHES_FIRST soft touches with the car upright and facing
their net, then an air roll to get the wheels under the ball for the reset, then the goal. Only upright touches facing
their net count, and a reset taken before they are done ends the attempt with a penalty.

Every stage succeeds only on a goal. Reverse curriculum: at level 0 the drill starts next to the finish (for reset
chains, with all but the last reset already counted), at level 1 from a full set-up with nothing counted. At every
level a third of the attempts start on the ground instead, so the bot makes the wall setup itself and cannot forget it.
A level only moves on attempts at its own difficulty (not the easier draws, not the ground starts).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import rlgym_sim
from rlgym_sim.utils import RewardFunction
from rlgym_sim.utils.terminal_conditions.common_conditions import TimeoutCondition

from .actions import LookupAction
from .drills import (DrillManager, DrillReward, DrillSetter, DrillTerminal, GoalDrill, HALF_PI, STEPS_PER_SEC, fwd_vec,
                     goal_bonus, place_orange, right_vec, set_car, up_vec)
from .env import TICK_SKIP, _fresh_jump_state
from .obs import PredictiveObs

sys.path.insert(0, str(Path(__file__).parent.parent / "bot"))
import core  # noqa: E402

MATCH_DIR = Path(__file__).parent.parent / "checkpoints" / "keep" / "match_net"
CACHE_DIR = Path(__file__).parent.parent / "logs" / "match_shared"
TABLE = core.make_lookup_table()
IDLE = int(np.argmin(np.abs(TABLE).sum(1)))             # the do-nothing action


# ----------------------------------------------------------------------------- observation / reward glue
class AirObs(PredictiveObs):
    """PredictiveObs + the freestyle inputs for blue (zeros for orange). Also advances the reset counter, because
    observations are built before the drill's own step logic runs."""

    def __init__(self, mgr):
        super().__init__()
        self.mgr = mgr

    def reset(self, initial_state):
        super().reset(initial_state)
        self._first = True

    def pre_step(self, state):
        super().pre_step(state)
        ctx = self.mgr.ctx
        counter = ctx.get("counter")
        if self._first:           # a freshly placed car still reports the last episode's wheel contact: do not count it
            self._first = False
            return
        if counter is None:
            return
        p, b = state.players[0], state.ball
        touches = ctx.get("touch_count")
        if touches is not None and touches.update(p.on_ground, p.car_data.position, p.car_data.linear_velocity,
                                                  b.position, b.linear_velocity, p.car_data.forward(), p.car_data.up()):
            ctx["touch_pending"] = True
        allowed = counter.done > 0 or touches is None or touches.done >= ctx.get("touches_first", 0)
        if counter.update(p.on_ground, p.car_data.position, b.position, allowed=allowed):
            ctx["reset_pending"] = True
        if counter.early:                                  # took the reset before the touches: the attempt is over
            ctx["early_reset"] = True
        if core.air_control(p.car_data.position, b.position):
            ctx["carry"] = ctx.get("carry", 0) + 1
        if ctx.get("touch1") and b.position[1] > 4950 and b.position[2] > 600:
            ctx["bb"] = True

    def build_obs(self, player, state, previous_action):
        base = super().build_obs(player, state, previous_action)
        ctx = self.mgr.ctx
        if player.team_num == 0 and "counter" in ctx:
            extra = core.air_extras(ctx["counter"].done, ctx["need"], ctx["double"], ctx.get("bb", False), ctx.get("carry", 0),
                                    ctx["touch_count"].done)
        else:
            extra = np.zeros(core.AIR_EXTRA, dtype=np.float32)
        return np.concatenate([base, extra])


class _NoReward(RewardFunction):
    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        return 0.0


# ----------------------------------------------------------------------------- drills
class AirDrill(GoalDrill):
    need = 0                  # flip resets wanted
    touches_first = 0         # controlled air touches wanted before the first reset
    double = False            # finish with a double tap off the backboard
    window = 75
    ground_frac = 1.0 / 3     # attempts that start with the wall setup still to be made
    ground_extra = 5.0        # seconds those get on top
    defender_y = None

    def pre_count(self, f):
        return 0

    def air_start(self, sw, f, pre, rng, mgr):
        raise NotImplementedError

    def setup(self, sw, L, rng, mgr):
        f = self.pick_f(L, rng)
        ground = bool(rng.random() < self.ground_frac)
        pre = self.pre_count(f)
        # like the resets, the touches are partly done already at the easy end (all of them if a reset is)
        mgr.ctx["pre_touch"] = self.touches_first if pre else int(round(self.touches_first * (1.0 - f)))
        if ground:
            self.from_ground(sw, rng)
        else:
            self.air_start(sw, f, pre, rng, mgr)
        if self.defender_y is None:
            place_orange(sw, rng)
        else:
            place_orange(sw, rng, y=self.defender_y)
        self.start_common(sw, mgr, rng, f, pre)
        mgr.ctx.update(ground=ground, setting_up=ground, graded=bool(not ground and f >= L - 1e-9))
        if ground:
            mgr.ctx["max_seconds"] = self.max_seconds + self.ground_extra

    def from_ground(self, sw, rng):
        """The standard wall setup from its start: the car on the ground behind a ball going to a side wall."""
        side = float(rng.choice([-1.0, 1.0]))
        if rng.random() < 0.5:                                   # already rolling there
            car_x, ahead, push = rng.uniform(2000, 2900), rng.uniform(300, 550), rng.uniform(1100, 1500)
        else:                                                    # send it there first
            car_x, ahead, push = rng.uniform(400, 1800), rng.uniform(220, 400), rng.uniform(400, 900)
        yaw = float(np.arctan2(rng.uniform(0.2, 0.55), side))    # angled a little towards the opponent goal
        d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        car = np.array([side * car_x, rng.uniform(-2000, 1500), 17.0])
        set_car(sw.cars[0], car, yaw=yaw, vel=d * rng.uniform(700, 1200), boost=rng.uniform(0.7, 1.0))
        ball = car + d * ahead
        sw.ball.set_pos(ball[0], ball[1], 93.0)
        sw.ball.set_lin_vel(*(d * push))

    def watch_setup(self, state, mgr):
        """Ground starts: is the setup still being made, and did it end with the car in the air with the ball?"""
        p, ctx = state.players[0], mgr.ctx
        car, ball = p.car_data.position, state.ball.position
        dist = float(np.linalg.norm(ball - car))
        if ball[2] > 350 and abs(ball[0]) > 3400 and dist < 1200:
            ctx["up_wall"] = True
        if p.on_ground or car[2] <= 200 or ball[2] <= 350:
            return
        if dist < 600:
            ctx["setting_up"] = False
        if ctx.get("up_wall") and car[2] > 300 and abs(car[0]) < 3850 and dist < 300:
            ctx["with_ball"] = ctx.get("with_ball", 0) + 1

    def check(self, state, mgr):
        if mgr.ctx.get("ground"):
            self.watch_setup(state, mgr)
        return super().check(state, mgr)

    def start_common(self, sw, mgr, rng, f, pre):
        ctx = mgr.ctx
        pre_touch = ctx["pre_touch"]
        ctx.update(need=self.need, double=self.double, pre=pre, f=f, counter=core.ResetCounter(pre),
                   touches_first=self.touches_first, touch_count=core.TouchCounter(pre_touch),
                   need_carry=int(STEPS_PER_SEC * 3 * f))          # "slow": up to 3 s of carrying at the hard end
        ctx["defender_active"] = bool(f >= 0.4 and rng.random() < f)

    def under_ball(self, sw, rng, f, flip_used, mgr):
        """Car below the ball in the air (wheels up at the easy end), both moving gently towards the orange goal."""
        side = float(rng.choice([-1.0, 1.0]))
        ball = np.array([side * (rng.uniform(100, 700) + 1800 * f), rng.uniform(1600, 3000) - 2000 * f, rng.uniform(900, 1450)])
        ball_vel = np.array([-side * rng.uniform(0, 150), rng.uniform(150, 550), rng.uniform(150, 400)])
        sw.ball.set_pos(*ball)
        sw.ball.set_lin_vel(*ball_vel)
        pos = ball + np.array([rng.uniform(-35, 35) * (1 + 3 * f) - side * 150 * f, rng.uniform(-35, 35) - 700 * f,
                               -(150 + 300 * f)])
        pos[2] = max(pos[2], 350)
        aim = ball - pos
        yaw = HALF_PI + f * (np.arctan2(aim[1], aim[0]) - HALF_PI)
        pitch = f * np.clip(np.arcsin(aim[2] / np.linalg.norm(aim)), -0.5, 1.0)
        roll = np.pi * (1.0 - min(1.0, 1.3 * f))
        vel = (1 - f) * (ball_vel + np.array([0, 0, rng.uniform(250, 450)])) \
            + f * aim / np.linalg.norm(aim) * rng.uniform(600, 1100)
        set_car(sw.cars[0], pos, yaw=yaw, pitch=pitch, roll=roll, vel=vel, boost=rng.uniform(0.7, 1.0))
        mgr.ctx["flip_used"] = flip_used                     # env.py applies it after the state is set

    def touch_start(self, sw, f, rng, mgr):
        """For attempts that still have touches to make: flying upright, the ball just above the nose and coming down on
        it, the flip already used. (Under the ball with the wheels up, it could only reset, which would end the attempt.)"""
        yaw = HALF_PI + rng.uniform(-0.2, 0.2) * (1 + f)
        pitch = rng.uniform(0.25, 0.5)
        pos = np.array([rng.uniform(-700, 700) * (1 + f), rng.uniform(900, 2200) - 2200 * f, rng.uniform(600, 1100)])
        vel = fwd_vec(pitch, yaw) * rng.uniform(700, 1100) + np.array([0, 0, rng.uniform(100, 250)])
        set_car(sw.cars[0], pos, yaw=yaw, pitch=pitch, vel=vel, boost=rng.uniform(0.7, 1.0))
        ball = pos + fwd_vec(pitch, yaw) * rng.uniform(30, 90) + up_vec(pitch, yaw) * rng.uniform(165, 190 + 90 * f) \
            + right_vec(pitch, yaw) * rng.uniform(-30, 30) * (1 + f)
        sw.ball.set_pos(*ball)
        sw.ball.set_lin_vel(*(vel - up_vec(pitch, yaw) * rng.uniform(120, 260) + rng.uniform(-40, 40, 3) * (1 + f)))
        mgr.ctx["flip_used"] = True

    def from_wall(self, sw, rng, mgr):
        """Driving up a side wall right behind a ball that is coming off it."""
        side = float(rng.choice([-1.0, 1.0]))
        y = rng.uniform(-1500, 1500)
        z, vz = rng.uniform(150, 400), rng.uniform(750, 1050)
        set_car(sw.cars[0], (side * 4079.0, y, z), yaw=0.0 if side > 0 else np.pi, pitch=HALF_PI, vel=(0, 0, vz),
                boost=rng.uniform(0.8, 1.0))
        sw.ball.set_pos(side * 3975.0, y + rng.uniform(-40, 80), z + rng.uniform(220, 360))
        sw.ball.set_lin_vel(-side * rng.uniform(150, 320), rng.uniform(50, 300), vz + rng.uniform(50, 250))

    def pick_f(self, L, rng):
        return float(rng.uniform(0, L) if rng.random() < 0.7 else L)

    def reward(self, p, state, prev_action, mgr):
        c, b, ctx = p.car_data, state.ball, mgr.ctx
        to_ball = b.position - c.position
        dist = float(np.linalg.norm(to_ball)) + 1e-6
        dirb = to_ball / dist
        done, need = ctx["counter"].done, self.need
        wanted, touches = ctx["touches_first"], ctx["touch_count"].done
        touching = done == 0 and touches < wanted            # first the touches, then the reset
        # how much the car faces their net (level with the ground), 0..1: kept up through touches and air roll
        to_net = np.array([-c.position[0], 5120.0 - c.position[1], 0.0])
        nose = max(0.0, float(np.dot(c.forward(), to_net / (np.linalg.norm(to_net) + 1e-6))))
        r = 0.0
        if ctx.get("early_reset") and not ctx.get("early_paid"):
            ctx["early_paid"] = True
            r -= 3.0
        # approach / position shaping, capped per episode so that hovering never beats scoring
        key = "tshape" if touching else "shape"
        if (need == 0 or done < need) and ctx.get(key, 0.0) < 6.0:
            s = 0.04 * float(np.clip(np.dot(c.linear_velocity, dirb) / 2300.0, 0.0, 1.0))
            if need == 0:                                    # carry: ball just above the nose / roof, in the air
                rel = np.array([np.dot(to_ball, c.forward()), np.dot(to_ball, c.right()), np.dot(to_ball, c.up())])
                if b.position[2] > 300 and c.position[2] > 150:
                    s += 0.1 * float(np.exp(-np.linalg.norm(rel - np.array([20.0, 0.0, 125.0])) / 90.0))
            elif touching:                                   # right way up, facing their net, close to the ball
                if b.position[2] > 300 and c.position[2] > 250:
                    s += 0.1 * max(0.0, float(c.up()[2])) * (0.4 + 0.6 * nose) * float(np.exp(-max(0.0, dist - 150) / 250.0))
            else:                                            # reset: air roll the wheels under the ball, nose still forward
                s += 0.1 * max(0.0, float(np.dot(-c.up(), dirb))) * (0.4 + 0.6 * nose) \
                    * (1.0 if dirb[2] > 0 else 0.5) * float(np.exp(-dist / 400.0))
            ctx[key] = ctx.get(key, 0.0) + s
            r += s
        if ctx.get("air_touch_step") == mgr.t and done == 0 and touches <= wanted:
            r += 2.0                                         # one of the touches wanted before the reset
        # moving it towards their net slowly, under control
        if core.air_control(c.position, b.position) and 200 < b.linear_velocity[1] < 1500 and ctx.get("slow", 0.0) < 4.0:
            ctx["slow"] = ctx.get("slow", 0.0) + 0.04
            r += 0.04
        if ctx.get("reset_step") == mgr.t and done <= need:
            r += 5.0 + 2.0 * (done - 1)                      # later resets in a chain are worth more
        if done < need and not ctx.get("hard") and b.linear_velocity[1] > 2200:
            ctx["hard"] = True                               # blasted it away before the chain was finished
            r -= 1.0
        if ctx.get("move_t") == mgr.t and not ctx.get("paid"):
            ctx["paid"] = True
            r += 4.0
        return r + goal_bonus(state, ctx)

    def track(self, p, state, mgr):
        ctx = mgr.ctx
        if ctx.pop("touch_pending", False):
            ctx["air_touch_step"] = mgr.t
        if ctx.pop("reset_pending", False):
            ctx["reset_step"] = mgr.t
        carried = ctx.get("carry", 0) >= ctx["need_carry"]
        if self.need == 0:
            if carried and ctx.get("carry", 0) >= 8 and p.ball_touched:
                ctx["move_t"] = mgr.t
            return
        # the chain is complete: finish with the flip the last reset gave
        if ctx["counter"].done >= self.need and carried:
            if mgr.events.get(p.car_id, {}).get("dodged") and mgr.t > ctx.get("reset_step", 0):
                ctx["flip_t"] = mgr.t
            if p.ball_touched and 0 <= mgr.t - ctx.get("flip_t", -99) <= 8:
                ctx["move_t"] = mgr.t
                ctx["flip_t"] = -99

    def dead(self, state, mgr):
        p, b = state.players[0], state.ball
        if mgr.ctx.get("early_reset"):
            return True
        if mgr.ctx.get("setting_up"):                            # the ball starts on the floor: other rules
            if b.position[2] > 350:
                mgr.ctx["high"] = True
            dropped = mgr.ctx.get("high") and b.position[2] < 120
            far = np.linalg.norm(p.car_data.position - b.position) > 2500
            return bool(mgr.t > 8 * STEPS_PER_SEC or far or dropped)
        if mgr.t <= 10:
            return False
        floor = p.on_ground and p.car_data.position[2] < 50
        return b.position[2] < 150 or (floor and mgr.t > 20 and np.linalg.norm(p.car_data.position - b.position) > 500)


class AirCarry(AirDrill):
    """Stage 1: carry it through the air to the net, slowly, and score."""
    name = "air_carry"
    weight = 1.0
    max_seconds = 14.0

    def setup(self, sw, L, rng, mgr):
        super().setup(sw, L, rng, mgr)
        mgr.ctx["need_carry"] = max(mgr.ctx["need_carry"], 8)

    def air_start(self, sw, f, pre, rng, mgr):
        if f >= 0.6 and rng.random() < 0.5:
            self.from_wall(sw, rng, mgr)
        else:
            g = min(1.0, f / 0.6)
            yaw = HALF_PI + rng.uniform(-0.25, 0.25) * g
            pitch = 0.25
            pos = np.array([rng.uniform(-700, 700), rng.uniform(2400, 3400) - 3200 * g, rng.uniform(650, 1250)])
            vel = fwd_vec(pitch, yaw) * rng.uniform(800, 1300) + np.array([0, 0, 150])
            set_car(sw.cars[0], pos, yaw=yaw, pitch=pitch, vel=vel, boost=rng.uniform(0.7, 1.0))
            ball = pos + up_vec(pitch, yaw) * 125 + right_vec(pitch, yaw) * rng.uniform(-1, 1) * 70 * g \
                + fwd_vec(pitch, yaw) * rng.uniform(-1, 1) * 70 * g
            sw.ball.set_pos(*ball)
            sw.ball.set_lin_vel(*(vel + rng.uniform(-1, 1, 3) * 150 * g))


class ResetChain(AirDrill):
    """Stages 2-4: touches, then `need` flip resets, then score with the last one."""
    finish_touch_must_score = True
    touches_first = core.TOUCHES_FIRST

    def pre_count(self, f):
        return int(round((self.need - 1) * (1.0 - f)))       # easy end: only the last reset is left to do

    def air_start(self, sw, f, pre, rng, mgr):
        if f >= 0.75 and rng.random() < 0.5:
            self.from_wall(sw, rng, mgr)
        elif mgr.ctx["pre_touch"] < self.touches_first:
            self.touch_start(sw, f, rng, mgr)
        else:
            self.under_ball(sw, rng, f, flip_used=(pre == 0), mgr=mgr)


class OneReset(ResetChain):
    name, need, weight, max_seconds = "one_reset", 1, 1.5, 15.0


class TwoResets(ResetChain):
    name, need, weight, max_seconds = "two_resets", 2, 1.5, 18.0


class ThreeResets(ResetChain):
    name, need, weight, max_seconds = "three_resets", 3, 1.5, 21.0


class ResetDoubleTap(AirDrill):
    """Stage 5: a reset, play it off the backboard, touch it again into the net."""
    name, need, double, weight, max_seconds = "reset_double_tap", 1, True, 1.0, 14.0
    defender_y = 3800

    def pre_count(self, f):
        return 1 if f < 0.5 else 0

    def setup(self, sw, L, rng, mgr):
        super().setup(sw, L, rng, mgr)
        mgr.ctx["need_carry"] = 0

    def air_start(self, sw, f, pre, rng, mgr):
        if pre:                                              # easy: the reset is done, now the double tap
            side = float(rng.choice([-1.0, 1.0]))
            ball = np.array([side * (rng.uniform(300, 1100) + 1200 * f), rng.uniform(4300, 4650), rng.uniform(750, 1200)])
            sw.ball.set_pos(*ball)
            sw.ball.set_lin_vel(rng.uniform(-150, 150), rng.uniform(200, 500), rng.uniform(100, 300))
            pos = ball + np.array([rng.uniform(-200, 200), -(500 + 800 * f), -(250 + 200 * f)])
            pos[2] = max(pos[2], 250)
            aim = ball - pos
            yaw = np.arctan2(aim[1], aim[0])
            pitch = np.clip(np.arcsin(aim[2] / np.linalg.norm(aim)), -0.4, 1.0)
            set_car(sw.cars[0], pos, yaw=yaw, pitch=pitch, vel=aim / np.linalg.norm(aim) * rng.uniform(900, 1500),
                    boost=rng.uniform(0.7, 1.0))
            mgr.ctx["flip_used"] = False
        else:
            self.under_ball(sw, rng, f, flip_used=True, mgr=mgr)

    def reward(self, p, state, prev_action, mgr):
        ctx = mgr.ctx
        r = super().reward(p, state, prev_action, mgr)
        if ctx.get("bb") and not ctx.get("bb_paid"):
            ctx["bb_paid"] = True
            r += 3.0
        if ctx.get("touch_step") == mgr.t:
            r += 1.0
        return r

    def track(self, p, state, mgr):
        ctx = mgr.ctx
        if ctx.pop("reset_pending", False):
            ctx["reset_step"] = mgr.t
        if p.ball_touched and not ctx.get("setting_up") and ctx["counter"].done >= self.need:
            if not ctx.get("touch1"):
                ctx["touch1"] = True                         # the play off the backboard
                ctx["touch_step"] = mgr.t
            elif ctx.get("bb"):
                ctx["move_t"] = mgr.t                        # second touch after the backboard


AIR_DRILLS = [AirCarry, OneReset, TwoResets, ThreeResets, ResetDoubleTap]


# ----------------------------------------------------------------------------- environment
class MatchNet:
    """The frozen match network (the defender), in numpy with weights shared between workers through memory mapping."""

    @staticmethod
    def build_cache():
        import torch
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        sd = torch.load(MATCH_DIR / "PPO_POLICY.pt", map_location="cpu")
        for i, k in enumerate(sorted((k for k in sd if k.endswith("weight")), key=lambda k: int(k.split(".")[1]))):
            np.save(CACHE_DIR / ("w%02d.npy" % i), np.ascontiguousarray(sd[k].numpy()))
            np.save(CACHE_DIR / ("b%02d.npy" % i), np.ascontiguousarray(sd[k.replace("weight", "bias")].numpy()))

    def __init__(self):
        if not (CACHE_DIR / "w00.npy").exists():
            self.build_cache()
        n = len(list(CACHE_DIR.glob("w*.npy")))
        self.layers = [(np.asarray(np.load(CACHE_DIR / ("w%02d.npy" % i), mmap_mode="r")),
                        np.asarray(np.load(CACHE_DIR / ("b%02d.npy" % i), mmap_mode="r"))) for i in range(n)]

    def act(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        for n, (w, b) in enumerate(self.layers):
            x = w.dot(x)
            x += b
            if n < len(self.layers) - 1:
                np.maximum(x, 0, out=x)
        return int(np.argmax(x))


class AirEnv:
    """Only blue learns. Orange idles at the easy end of a drill and is the match network at higher levels."""

    def __init__(self, env, mgr, log_dir=None):
        self.env, self.mgr = env, mgr
        self.observation_space, self.action_space = env.observation_space, env.action_space
        self.defender = MatchNet()
        self.log_dir = log_dir
        self.stats = {d.name: {"episodes": 0, "goals": 0, "resets": 0, "resets_in_goals": 0, "chains3": 0, "ground": 0,
                               "setups": 0, "touches": 0, "touch_wanted": 0, "touch_done": 0}
                      for d in (c() for c in AIR_DRILLS)}
        self.count = 0
        self._orange = None

    def reset(self):
        obs = self.env.reset()
        self._orange = obs[1]
        return np.asarray([obs[0]], dtype=np.float32)

    def step(self, actions):
        a = int(np.asarray(actions).reshape(-1)[0])
        d = self.defender.act(self._orange[:-core.AIR_EXTRA]) if self.mgr.ctx.get("defender_active") else IDLE
        obs, rew, done, info = self.env.step(np.array([a, d]))
        self._orange = obs[1]
        if done:
            self._record(info["state"])
        return np.asarray([obs[0]], dtype=np.float32), [float(rew[0])], done, info

    def _record(self, state):
        ctx = self.mgr.ctx
        s = self.stats[self.mgr.current.name]
        gained = ctx["counter"].done - ctx["pre"]
        scored = state.blue_score > ctx["blue0"] and "move_t" in ctx
        s["episodes"] += 1
        s["touches"] += ctx["touch_count"].done - ctx["pre_touch"]
        if ctx["pre_touch"] < ctx["touches_first"]:         # attempts that still had touches to make
            s["touch_wanted"] += 1
            s["touch_done"] += int(ctx["touch_count"].done >= ctx["touches_first"])
        s["goals"] += int(scored)
        s["resets"] += gained
        s["resets_in_goals"] += gained if scored else 0
        s["chains3"] += int(gained >= 3)               # three real resets in one episode, nothing pre-counted
        s["ground"] += int(ctx.get("ground", False))
        s["setups"] += int(ctx.get("with_ball", 0) >= 2 * STEPS_PER_SEC)     # 2 s+ in the air with the ball
        self.count += 1
        if self.log_dir and self.count % 20 == 0:
            try:
                os.makedirs(self.log_dir, exist_ok=True)
                data = {n: dict(v, level=round(self.mgr.levels[n], 2)) for n, v in self.stats.items()}
                with open(os.path.join(self.log_dir, "worker_%d.json" % os.getpid()), "w") as f:
                    json.dump(data, f)
            except OSError:
                pass

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()


def build_air_env(manager_out: list = None, log_dir=os.path.join("logs", "air")):
    mgr = DrillManager(p_play=0.0, classes=AIR_DRILLS,
                       start_level=float(os.environ.get("FREESTYLE_START_LEVEL", "0.0")))
    if manager_out is not None:
        manager_out.append(mgr)
    env = rlgym_sim.make(tick_skip=TICK_SKIP, team_size=1, spawn_opponents=True,
                         terminal_conditions=[DrillTerminal(mgr), TimeoutCondition(STEPS_PER_SEC * 30)],
                         reward_fn=DrillReward(mgr, _NoReward()), obs_builder=AirObs(mgr), action_parser=LookupAction(),
                         state_setter=DrillSetter(mgr))
    _fresh_jump_state(env, mgr)
    return AirEnv(env, mgr, log_dir)


# ----------------------------------------------------------------------------- starting point
def make_start(folder=os.path.join("checkpoints", "freestyle_air", "1"), layers=(1024, 1024, 512, 512)):
    """The freestyle network starts as the match network (it can already drive and fly) with zero weights on the new
    inputs, so at first it plays exactly like it. The critic and both optimizers start fresh.

        .venv\Scripts\python.exe -m freestyle.air
    """
    import torch
    from rlgym_ppo.ppo.discrete_policy import DiscreteFF
    from rlgym_ppo.ppo.value_estimator import ValueEstimator
    from rlgym_ppo.util import WelfordRunningStat
    if os.path.exists(folder):
        raise SystemExit("already exists: %s" % folder)
    sd = torch.load(MATCH_DIR / "PPO_POLICY.pt", map_location="cpu")
    old = sd["model.0.weight"]
    sd["model.0.weight"] = torch.cat([old, torch.zeros(old.shape[0], core.AIR_EXTRA)], 1)
    n = sd["model.0.weight"].shape[1]
    torch.manual_seed(0)
    policy = DiscreteFF(n, len(TABLE), layers, "cpu")
    policy.load_state_dict(sd)
    value = ValueEstimator(n, layers, "cpu")
    os.makedirs(folder)
    torch.save(policy.state_dict(), os.path.join(folder, "PPO_POLICY.pt"))
    torch.save(value.state_dict(), os.path.join(folder, "PPO_VALUE_NET.pt"))
    torch.save(torch.optim.Adam(policy.parameters(), lr=1e-4).state_dict(), os.path.join(folder, "PPO_POLICY_OPTIMIZER.pt"))
    torch.save(torch.optim.Adam(value.parameters(), lr=2e-4).state_dict(), os.path.join(folder, "PPO_VALUE_NET_OPTIMIZER.pt"))
    book = {"cumulative_timesteps": 1, "cumulative_model_updates": 0, "policy_average_reward": 0.0, "epoch": 0,
            "ts_since_last_save": 0, "reward_running_stats": WelfordRunningStat(1).to_json()}
    with open(os.path.join(folder, "BOOK_KEEPING_VARS.json"), "w") as f:
        json.dump(book, f, indent=4)
    print(folder, "inputs", n)


if __name__ == "__main__":
    make_start()
