"""Policy + observation code for the RLBot wrapper. No rlbot imports here so it can be tested against the simulator.

The observation must match freestyle/obs.py (PredictiveObs = rlgym_sim AdvancedObs + ball prediction) exactly.
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn

POS_STD = 2300.0
ANG_STD = math.pi
TICK_SKIP = 8          # training repeated each action for 8 physics ticks (120 Hz) -> 15 decisions / s
GRAVITY = -650.0
BALL_R = 92.75
X_WALL, Y_WALL, Z_CEIL = 4096.0, 5120.0, 2044.0
BOUNCE = 0.6
HORIZONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
DT = 0.05
_SNAP = {int(round(h / DT)): i for i, h in enumerate(HORIZONS)}
_NSTEPS = int(round(HORIZONS[-1] / DT))
_LIM = np.array([X_WALL - BALL_R, Y_WALL - BALL_R])
_FLIP = np.array([-1.0, -1.0, 1.0])


def make_lookup_table() -> np.ndarray:
    """Same 90-action table as freestyle/actions.py."""
    actions = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = int(jump == 1 and (pitch != 0 or yaw != 0 or roll != 0))
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.array(actions, dtype=np.float32)


def predict_ball(pos, vel):
    """One cheap ballistic pass with floor / wall / ceiling bounces (goal mouths ignored).
    Returns (len(HORIZONS), 3) array of future ball positions. Pure-python floats (faster than tiny numpy ops)."""
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
    lx, ly = float(_LIM[0]), float(_LIM[1])
    zmax = Z_CEIL - BALL_R
    out = np.empty((len(HORIZONS), 3))
    for k in range(1, _NSTEPS + 1):
        vz += GRAVITY * DT
        px += vx * DT
        py += vy * DT
        pz += vz * DT
        if px > lx:
            px, vx = lx, vx * -BOUNCE
        elif px < -lx:
            px, vx = -lx, vx * -BOUNCE
        if py > ly:
            py, vy = ly, vy * -BOUNCE
        elif py < -ly:
            py, vy = -ly, vy * -BOUNCE
        if pz < BALL_R:
            pz, vz = BALL_R, vz * -BOUNCE
        elif pz > zmax:
            pz, vz = zmax, vz * -BOUNCE
        i = _SNAP.get(k)
        if i is not None:
            out[i, 0], out[i, 1], out[i, 2] = px, py, pz
    return out


def euler_to_fwd_up(pitch, yaw, roll):
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    fwd = np.array([cp * cy, cp * sy, sp])
    up = np.array([-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr])
    return fwd, up


class Body:
    """Minimal physics object: position, velocity, angular velocity, forward, up (already in the team's frame)."""

    def __init__(self, pos, vel, ang, fwd=None, up=None):
        self.pos, self.vel, self.ang, self.fwd, self.up = (np.asarray(pos, dtype=np.float64), np.asarray(vel, dtype=np.float64),
                                                          np.asarray(ang, dtype=np.float64), fwd, up)

    def inverted(self):
        f = _FLIP
        return Body(self.pos * f, self.vel * f, self.ang * f,
                    None if self.fwd is None else self.fwd * f, None if self.up is None else self.up * f)


class CarInfo:
    def __init__(self, body: Body, boost, on_ground, has_flip, demoed, has_jumped=False):
        self.body, self.boost, self.on_ground, self.has_flip, self.demoed = body, boost, on_ground, has_flip, demoed
        self.has_jumped = has_jumped          # only Chronos looks at this


def _v(x):
    return np.array([x.x, x.y, x.z], dtype=np.float64)


def car_from_packet(p) -> CarInfo:
    ph = p.physics
    fwd, up = euler_to_fwd_up(ph.rotation.pitch, ph.rotation.yaw, ph.rotation.roll)
    body = Body(_v(ph.location), _v(ph.velocity), _v(ph.angular_velocity), fwd, up)
    on_ground = int(p.air_state) == 0
    if on_ground:
        has_flip = True
    else:
        has_flip = (not p.has_double_jumped) and (not p.has_dodged) and (p.dodge_timeout > 0 or not p.has_jumped)
    return CarInfo(body, p.boost / 100.0, on_ground, has_flip, p.demolished_timeout > 0, bool(p.has_jumped))


def ball_from_packet(b) -> Body:
    ph = b.physics
    return Body(_v(ph.location), _v(ph.velocity), _v(ph.angular_velocity))


def _player_block(car: CarInfo, ball: Body):
    c = car.body
    return [(ball.pos - c.pos) / POS_STD, (ball.vel - c.vel) / POS_STD, c.pos / POS_STD, c.fwd, c.up,
            c.vel / POS_STD, c.ang / ANG_STD, [car.boost, int(car.on_ground), int(car.has_flip), int(car.demoed)]]


def build_obs(me: CarInfo, enemy: CarInfo, ball: Body, pads: np.ndarray, prev_action: np.ndarray, orange: bool):
    """me / enemy / ball in world coordinates. pads: 34 floats (1 = active) in RLBot order (y then x)."""
    if orange:
        me = CarInfo(me.body.inverted(), me.boost, me.on_ground, me.has_flip, me.demoed)
        enemy = CarInfo(enemy.body.inverted(), enemy.boost, enemy.on_ground, enemy.has_flip, enemy.demoed)
        ball = ball.inverted()
        pads = pads[::-1]
    obs = [ball.pos / POS_STD, ball.vel / POS_STD, ball.ang / ANG_STD, prev_action, pads]
    for part in _player_block(me, ball):
        obs.append(np.asarray(part, dtype=np.float64))
    for part in _player_block(enemy, ball):
        obs.append(np.asarray(part, dtype=np.float64))
    obs.append((enemy.body.pos - me.body.pos) / POS_STD)
    obs.append((enemy.body.vel - me.body.vel) / POS_STD)
    base = np.concatenate(obs)
    fut = predict_ball(ball.pos, ball.vel)
    rel = (fut - me.body.pos) / POS_STD
    return np.concatenate([base, (fut / POS_STD).reshape(-1), rel.reshape(-1)]).astype(np.float32)


class Policy:
    def __init__(self, path):
        self._build(torch.load(path, map_location="cpu"))

    @classmethod
    def from_state(cls, state_dict):
        self = cls.__new__(cls)
        self._build(state_dict)
        return self

    def _build(self, sd):
        sizes = []
        i = 0
        while f"model.{i}.weight" in sd:
            sizes.append(tuple(sd[f"model.{i}.weight"].shape))
            i += 2
        layers = []
        for n, (o, inp) in enumerate(sizes):
            layers.append(nn.Linear(inp, o))
            if n < len(sizes) - 1:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.net.load_state_dict({k.replace("model.", ""): v for k, v in sd.items()})
        self.net.eval()
        self.obs_dim = sizes[0][1]
        torch.set_num_threads(1)

    @torch.no_grad()
    def act(self, obs, deterministic=True, allowed=None):
        """allowed: optional boolean mask over the action table; only those actions can be chosen.
        Extra inputs are only ever added at the end, so an older (smaller) network is given the ones it knows."""
        logits = self.net(torch.as_tensor(obs, dtype=torch.float32)[:self.obs_dim])
        if allowed is not None:
            logits = logits.masked_fill(~torch.as_tensor(allowed), float("-inf"))
        if deterministic:
            return int(torch.argmax(logits))
        return int(torch.multinomial(torch.softmax(logits, -1), 1))

# ----------------------------------------------------------------------------- match rule: no setup off our back wall
def no_jump_or_boost(table):
    return (table[:, 5] == 0) & (table[:, 6] == 0)


def shot_on_own_net(ball: Body, orange: bool) -> bool:
    """The ball is in front of our goal or on its way into it: a save, where no rule may hold the car back."""
    side = -1.0 if orange else 1.0
    x, y, z = float(ball.pos[0]), side * float(ball.pos[1]), float(ball.pos[2])    # our goal line is at y = -Y_WALL
    if y < -4300 and abs(x) < 1100:
        return True
    vy = side * float(ball.vel[1])
    if vy > -200:
        return False
    t = (y + Y_WALL) / -vy
    at_x = x + float(ball.vel[0]) * t
    at_z = z + float(ball.vel[2]) * t + 0.5 * GRAVITY * t * t
    return t < 3.0 and abs(at_x) < 1100 and at_z < 900


class BackwallRule:
    """No setup off our own back wall: from the moment the car is up that wall (or our corners) until it is back on the
    floor, it may not jump or boost. Saves are exempt. step() once per decision; True while the rule applies."""

    def __init__(self):
        self.on = False

    def step(self, me: CarInfo, ball: Body, orange: bool) -> bool:
        side = -1.0 if orange else 1.0
        x, y, z = float(me.body.pos[0]), side * float(me.body.pos[1]), float(me.body.pos[2])
        up_it = me.on_ground and z > 150 and y > -5200 and (y < -4850 or (y < -3900 and abs(x) - y > 7800))
        if me.demoed or shot_on_own_net(ball, orange):
            self.on = False
        elif up_it:
            self.on = True
        elif me.on_ground and z < 100:
            self.on = False
        return self.on


# ----------------------------------------------------------------------------- freestyling (freestyle/air.py)
# inputs on top of build_obs(), all zero while it is not freestyling: resets done, resets wanted, double tap wanted,
# backboard hit, carry time, freestyling now, controlled air touches so far
AIR_EXTRA = 7
TOUCHES_FIRST = 3       # controlled touches in the air before it goes for the first flip reset


class TouchCounter:
    """Counts separate controlled touches in the air, from how the ball moves, so that the simulator and the game count the
    same way: with the car right at it, the ball changes speed by more than gravity does. Only a touch with the car the
    right way up and facing their net counts (a tumbling bump or a wheel contact does not)."""
    QUIET = 3           # steps (0.2 s) without a kick before another one is a new touch

    def __init__(self, done=0):
        self.done = done
        self.quiet = self.QUIET
        self.ball_vel = None
        self.dist = 0.0

    def update(self, on_ground, car_pos, car_vel, ball_pos, ball_vel, car_fwd, car_up, side=1.0, dt=TICK_SKIP / 120.0):
        """side: +1 when their net is at +y (blue, world coordinates), -1 at -y. True when a new touch is counted."""
        ball_vel = np.array(ball_vel, dtype=np.float64)
        dist = float(np.linalg.norm(np.asarray(ball_pos) - np.asarray(car_pos)))
        prev_vel, prev_dist = self.ball_vel, self.dist
        self.ball_vel, self.dist = ball_vel, dist
        if prev_vel is None:
            return False
        kick = ball_vel - prev_vel - np.array([0.0, 0.0, GRAVITY * dt])
        if min(dist, prev_dist) > 260 or float(np.linalg.norm(kick)) < 90:
            self.quiet += 1
            return False
        x, y, z = float(ball_pos[0]), float(ball_pos[1]), float(ball_pos[2])
        in_open_air = 300 < z < 1900 and abs(x) < 3900 and abs(y) < 4950 and float(car_pos[2]) > 250
        soft = float(np.linalg.norm(ball_vel - np.asarray(car_vel))) < 1100
        # roof up within 60 degrees, and the nose heading within 60 degrees of the way to their net
        to_x, to_y = -float(car_pos[0]), side * Y_WALL - float(car_pos[1])
        fx, fy = float(car_fwd[0]), float(car_fwd[1])
        facing = fx * to_x + fy * to_y > 0.5 * math.hypot(fx, fy) * math.hypot(to_x, to_y)
        upright = float(car_up[2]) > 0.5
        new = bool(in_open_air and soft and upright and facing and not on_ground and self.quiet >= self.QUIET)
        self.quiet = 0
        if new:
            self.done += 1
        return new


class ResetCounter:
    """Counts flip resets: each separate time the wheels meet the ball in the air, even if the flip was never used in
    between. Two contacts closer than MIN_OFF steps count once, so bouncing the wheels on the ball is not a chain."""
    MIN_OFF = 6         # steps (0.4 s) the wheels must have been free

    def __init__(self, done=0):
        self.done = done
        self.off = self.MIN_OFF
        self.early = False          # a reset was taken while it did not count yet

    def update(self, on_ground, car_pos, ball_pos, allowed=True):
        """car_pos / ball_pos in any frame (the arena is symmetric). True when a new reset is counted.
        allowed=False: a contact now does not count (it came before the touches)."""
        if not on_ground:
            self.off += 1
            return False
        x, y, z = float(car_pos[0]), float(car_pos[1]), float(car_pos[2])
        near = 300 < z < 1900 and abs(x) < 3900 and abs(y) < 4950             and float(np.linalg.norm(np.asarray(car_pos) - np.asarray(ball_pos))) < 230
        contact = bool(near and self.off >= self.MIN_OFF)
        self.early = self.early or (contact and not allowed)
        new = contact and bool(allowed)
        self.off = 0
        if new:
            self.done += 1
        return new


def air_control(car_pos, ball_pos):
    """The car is carrying the ball through the air."""
    return ball_pos[2] > 300 and car_pos[2] > 200 and float(np.linalg.norm(np.asarray(car_pos) - np.asarray(ball_pos))) < 350


def air_extras(done, need, double, backboard, carry_steps, touches=0):
    return np.array([min(done, 3) / 3.0, need / 3.0, float(double), float(backboard), min(carry_steps / 45.0, 1.0),
                     1.0, min(touches, TOUCHES_FIRST) / TOUCHES_FIRST], dtype=np.float32)


def switch_for(obs_dim, touch_rule=True):
    """The match switch for the network that will do the freestyling: a reset waits for the touches only for a network
    that has the touch input and (touch_rule) has been trained long enough to know the rule."""
    return FreestyleSwitch(TOUCHES_FIRST if touch_rule and obs_dim >= 143 + AIR_EXTRA else 0)


def policy_input(obs, extra):
    """What the one network is given: build_obs() plus the freestyle inputs, zero in normal play (extra=None).
    (A network without those inputs ignores them, see Policy.act.)"""
    return np.concatenate([obs, np.zeros(AIR_EXTRA, dtype=np.float32) if extra is None else extra]).astype(np.float32)


def freestyle_takeover(me: CarInfo, enemy: CarInfo, ball: Body, orange: bool, active: bool) -> bool:
    """Should the freestyle network drive? `active`: it is driving now (it keeps the car under looser conditions)."""
    side = -1.0 if orange else 1.0
    mine = float(np.linalg.norm(ball.pos - me.body.pos))
    theirs = float(np.linalg.norm(ball.pos - enemy.body.pos))
    if me.demoed:
        return False
    if active:
        floor = me.on_ground and me.body.pos[2] < 60
        return bool(ball.pos[2] > 200 and mine < 900 and theirs > 700 and not floor and side * ball.pos[1] > -3500)
    off_floor = not me.on_ground or me.body.pos[2] > 150
    return bool(ball.pos[2] > 350 and off_floor and mine < 600 and theirs > mine + 800 and theirs > 1500
                and side * ball.pos[1] > -1000 and me.boost > 0.4)


SETUP_STEPS = 90        # decisions (6 s) to get from the ground into the air with the ball
SETUP_COOLDOWN = 45     # decisions (3 s) before another try after a failed one


def setup_chance(me: CarInfo, enemy: CarInfo, ball: Body, orange: bool) -> bool:
    """A wall setup is there to be made: the ball is on the ground going to a side wall, we are right behind it, the
    opponent is far away."""
    side = -1.0 if orange else 1.0
    mine = float(np.linalg.norm(ball.pos - me.body.pos))
    theirs = float(np.linalg.norm(ball.pos - enemy.body.pos))
    behind = (ball.pos[0] - me.body.pos[0]) * np.sign(ball.vel[0]) > 0
    return bool(not me.demoed and me.on_ground and me.body.pos[2] < 60 and ball.pos[2] < 250 and abs(ball.vel[0]) > 300
                and behind and mine < 700 and theirs > mine + 800 and theirs > 2000 and side * ball.pos[1] > -1000
                and me.boost > 0.5)


class FreestyleSwitch:
    """Per-match state of the switch. step() once per decision: the freestyle network's extra inputs while it should
    drive, None while the match network should."""

    def __init__(self, touches_first=TOUCHES_FIRST):
        self.touches_first = touches_first      # 0 for a network trained before the touch rule
        self.active = False
        self.setting_up = False     # took over on the ground, not yet in the air with the ball
        self.timer = 0
        self.high = False
        self.cooldown = 0
        self.counter = ResetCounter()
        self.touches = TouchCounter()
        self.carry = 0

    def _setup(self, me: CarInfo, enemy: CarInfo, ball: Body):
        self.timer += 1
        self.high = self.high or ball.pos[2] > 350
        mine = float(np.linalg.norm(ball.pos - me.body.pos))
        theirs = float(np.linalg.norm(ball.pos - enemy.body.pos))
        lost = me.demoed or mine > 1500 or theirs < mine + 300 or theirs < 1200
        if not lost and not me.on_ground and me.body.pos[2] > 200 and ball.pos[2] > 350 and mine < 600:
            self.setting_up = False                                  # made it: the usual rules from here
        elif lost or self.timer > SETUP_STEPS or (self.high and ball.pos[2] < 120):
            self.setting_up = self.active = False
            self.cooldown = SETUP_COOLDOWN

    def step(self, me: CarInfo, enemy: CarInfo, ball: Body, orange: bool):
        self.cooldown = max(0, self.cooldown - 1)
        if self.setting_up:
            self._setup(me, enemy, ball)
        elif self.active:
            self.active = freestyle_takeover(me, enemy, ball, orange, True)
        else:
            in_air = freestyle_takeover(me, enemy, ball, orange, False)
            on_ground = not in_air and not self.cooldown and setup_chance(me, enemy, ball, orange)
            if in_air or on_ground:
                self.active, self.setting_up, self.timer, self.high = True, on_ground, 0, False
                self.counter, self.touches, self.carry = ResetCounter(), TouchCounter(), 0
        if not self.active:
            return None
        self.touches.update(me.on_ground, me.body.pos, me.body.vel, ball.pos, ball.vel, me.body.fwd, me.body.up,
                            -1.0 if orange else 1.0)
        self.counter.update(me.on_ground, me.body.pos, ball.pos,
                            allowed=self.counter.done > 0 or self.touches.done >= self.touches_first)
        self.carry += int(air_control(me.body.pos, ball.pos))
        # in a match: touches first, then up to three resets
        return air_extras(self.counter.done, 3, False, False, self.carry, self.touches.done)
