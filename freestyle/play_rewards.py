"""Freestyle bonuses used inside NORMAL 1v1 games (no drills): small, rare, capped rewards for the mechanics we want,
added on top of the basics reward (goals, touches, ...). Works for both teams through the own-frame helper.
"""
import numpy as np
from rlgym_sim.utils import RewardFunction
from rlgym_sim.utils.common_values import ORANGE_TEAM

from .drills import STEPS_PER_SEC, own, rel_to_car, shot_quality

CAP = {"air_carry": 12.0, "reset": 3, "reset_hit": 3, "wall": 6, "ceiling": 3, "flick": 4, "dash": 8, "double": 3,
       "shot": 12, "kick": 1, "speedflip": 1, "sideflip": 4, "cancel": 6, "dj": 400, "dodge_far": 400, "goal": 1, "pop": 4, "airtouch": 8, "wallset": 3, "setup_hit": 3}
KICKOFF_STEPS = 75   # 5 s: the kickoff phase of a kickoff-start episode, until the first touch
KICKOFF_OUTCOME_STEPS = 30   # 2 s after the first touch the kickoff is judged


class FreestylePlay(RewardFunction):
    def __init__(self, mgr, scale=1.0):
        super().__init__()
        self.mgr = mgr
        self.scale = scale
        self.st = {}

    def reset(self, initial_state):
        self.st = {}

    def _s(self, p):
        s = self.st.get(p.car_id)
        if s is None:
            s = {"touch_t": -999, "touch_air": False, "streak": 0, "carry_t": -999, "reset_t": -999, "dodge_after_reset": -999,
                 "n": {}, "air_carry": 0.0}
            self.st[p.car_id] = s
        return s

    @staticmethod
    def _ok(s, key, amount=1):
        """Capped counter: True while the budget for this mechanic in this episode is not used up."""
        used = s["n"].get(key, 0.0)
        if used >= CAP[key]:
            return False
        s["n"][key] = used + amount
        return True

    def get_reward(self, player, state, previous_action):
        mgr = self.mgr
        t = mgr.t
        s = self._s(player)
        c, b = own(player, state)
        ev = mgr.events.get(player.car_id, {})
        other = next((q for q in state.players if q.car_id != player.car_id), None)
        keeper_x = 0.0
        if other is not None:
            keeper_x = float((other.inverted_car_data if player.team_num == ORANGE_TEAM else other.car_data).position[0])
        rel = rel_to_car(c, b.position - c.position)
        dist = float(np.linalg.norm(rel))
        ball_speed = float(np.linalg.norm(b.linear_velocity))
        touched = bool(player.ball_touched)
        r = 0.0
        # open chance: the opponent is far from the ball, so there is time to freestyle instead of dribbling it in
        opp_far = other is not None and float(np.linalg.norm(other.car_data.position - state.ball.position)) > 2200
        open_chance = opp_far and dist < 800 and b.position[1] > -2500

        # carrying the ball on the car (ground) - needed for the flick check
        if player.on_ground and dist < 260 and 60 < rel[2] < 190 and abs(rel[0]) < 160 and abs(rel[1]) < 160:
            s["carry_t"] = t
            s["carry_n"] = s.get("carry_n", 0) + 1
            # ground dribbling is only a setup for a flick: after ~3 s of it, every further step costs reward
            if s["carry_n"] > (15 if opp_far else 45):     # with space, set up quickly: pop it and go up
                r -= 0.25
        else:
            s["carry_n"] = 0

        a = np.asarray(previous_action, dtype=np.float64)  # the action taken this step: [thr, steer, pitch, yaw, roll, jump, boost, hb]
        in_ko = bool(mgr.ctx.get("kickoff_start")) and "first_touch" not in mgr.ctx and t <= KICKOFF_STEPS
        car_speed = float(np.linalg.norm(c.linear_velocity))

        if in_ko:
            # KICKOFF = SPEEDFLIP. Drive/boost straight at the ball fast, and take the diagonal forward flip (pitch + roll) that is
            # cancelled with back-pitch. The sideways wave-dash chain is NOT wanted: sideways dodges are punished here.
            to_ball = (b.position - c.position)
            toward = float(np.dot(c.linear_velocity, to_ball) / (np.linalg.norm(to_ball) + 1e-6))
            r += 0.04 * float(np.clip(toward / 2300.0, -1.0, 1.0))
            if a[6] > 0:
                r += 0.01
            if ev.get("dodged"):
                diag = a[2] < -0.5 and abs(a[4]) > 0.5
                side = abs(a[4]) > 0.5 and abs(a[2]) < 0.5
                if diag and self._ok(s, "speedflip"):
                    r += 1.5
                    s["sf_t"] = t
                elif side and self._ok(s, "sideflip"):
                    r -= 0.6
            if 0 <= t - s.get("sf_t", -999) <= 10 and a[2] > 0.5 and self._ok(s, "cancel", 0.5):
                r += 0.15  # pitch back to cancel the front-flip rotation (what makes a speedflip fast)

        # kickoff first touch: earlier and faster is better
        if mgr.ctx.get("kickoff_start") and touched and "first_touch" not in mgr.ctx:
            mgr.ctx["first_touch"] = player.car_id
            mgr.ctx["ko_touch_t"] = t
            if self._ok(s, "kick"):
                early = float(np.clip(1.0 - t / KICKOFF_STEPS, 0.0, 1.0))
                r += 1.0 + 2.0 * early + 2.0 * float(np.clip((car_speed - 1400.0) / 900.0, 0.0, 1.0)) \
                    + 1.0 * float(np.clip(b.linear_velocity[1] / 3000.0, -0.5, 1.0))

        # kickoff OUTCOME, ~2 s after the first touch, for both cars: who actually won it? (ball in the other half and
        # moving that way, and being the car nearer to it). This is what teaches a good kickoff rather than just a fast one.
        ko_t = mgr.ctx.get("ko_touch_t")
        if ko_t is not None and t - ko_t >= KICKOFF_OUTCOME_STEPS and not s.get("ko_judged"):
            s["ko_judged"] = True
            r += 3.0 * float(np.clip(b.position[1] / 3000.0, -1.0, 1.0)) \
                + 1.0 * float(np.clip(b.linear_velocity[1] / 2000.0, -1.0, 1.0))
            if other is not None:
                mine = np.linalg.norm(state.ball.position - player.car_data.position)
                theirs = np.linalg.norm(state.ball.position - other.car_data.position)
                r += 0.5 if mine < theirs else -0.5

        # wave dash: speed kept/gained by a dodge that is cancelled into the ground (not during the kickoff)
        if (not in_ko) and ev.get("landed") and ev.get("wavedash_gain", 0.0) > 150 and self._ok(s, "dash"):
            r += 0.3 * float(np.clip(ev["wavedash_gain"] / 600.0, 0, 1))

        # wasted jumps: a plain second jump (no direction) or a dodge far from the ball
        if ev.get("dodged") and not in_ko:
            plain = abs(a[2]) < 0.5 and abs(a[4]) < 0.5
            ball_high_near = dist < 700 and b.position[2] > 350
            if plain and not ball_high_near and self._ok(s, "dj"):
                r -= 0.4
            elif (not plain) and dist > 900 and self._ok(s, "dodge_far"):
                r -= 0.25

        # wasted jumps: every ground jump away from the ball costs a little, and so does a flip near the ball that misses it
        was_ground = s.get("was_ground", True)
        s["was_ground"] = bool(player.on_ground)
        # a jump = the button newly pressed while the car was on the ground (the wheels can still read "on ground" this step)
        pressed = a[5] > 0.5 and not s.get("prev_jump", False)
        s["prev_jump"] = bool(a[5] > 0.5)
        if pressed and was_ground and not in_ko and dist > 900 and c.position[2] < 120:
            r -= 0.12
        if touched:
            s["whiff_t"] = None
        elif ev.get("dodged") and not in_ko and dist <= 900:
            s["whiff_t"] = t
        elif s.get("whiff_t") is not None and t - s["whiff_t"] >= 10:
            s["whiff_t"] = None
            r -= 0.15

        # boost: picking it up pays (boost pads), wasting it above supersonic speed costs a little
        pb = s.get("prev_boost")
        if pb is not None and player.boost_amount > pb + 0.01 and pb < 0.9:
            r += 0.6 * float(player.boost_amount - pb)
        # boost is a stock: spending it costs what picking it up pays, so burning it and farming small pads is a wash.
        # Spending is free only right at the kickoff or close to the ball (that is what boost is for).
        if pb is not None and player.boost_amount < pb - 0.001 and not in_ko and dist > 1500:
            r -= 0.5 * float(pb - player.boost_amount)
        s["prev_boost"] = float(player.boost_amount)
        if a[6] > 0 and car_speed > 2250:
            r -= 0.02
        if a[6] > 0 and player.boost_amount < 0.01:
            r -= 0.01            # mashing boost with an empty tank
        if player.boost_amount < 0.05:
            r -= 0.004

        # play fast: small time pressure, and goals pay more when they are quick and hard (no more slow dribble-ins)
        r -= 0.002
        ctx = mgr.ctx
        scored = (state.blue_score > ctx.get("blue0", 1e9)) if player.team_num == 0 else (state.orange_score > ctx.get("orange0", 1e9))
        if scored and self._ok(s, "goal"):
            r += 3.0 * float(np.clip(ball_speed / 4500.0, 0.0, 1.0)) + 3.0 * float(np.clip(1.0 - t / 600.0, 0.0, 1.0))
            if s["touch_air"] and t - s["touch_t"] <= 90:
                r += 4.0          # freestyle goal: the finishing touch was in the air

        # flip reset: regained the flip in the air while touching the ball with the belly
        if ev.get("reset_gained") and self._ok(s, "reset"):   # the game gave the flip back off the ball
            r += 4.0
            s["reset_t"] = t
        if ev.get("dodged") and 0 <= t - s["reset_t"] <= 30:
            s["dodge_after_reset"] = t

        if touched:
            air = (not player.on_ground) and c.position[2] > 280
            q = shot_quality(b.position, b.linear_velocity, keeper_x)

            # with space: pop the ball up off the ground, then play it in the air
            if open_chance and not in_ko and not air:
                if b.linear_velocity[2] > 500 and ball_speed < 2800 and b.linear_velocity[1] > -200 and self._ok(s, "pop"):
                    r += 0.8
            if opp_far and air and not player.on_ground and b.linear_velocity[1] > -500 and self._ok(s, "airtouch"):
                r += 0.8 + 1.5 * float(np.clip((b.position[2] - 300.0) / 1200.0, 0.0, 1.0))

            # wall setup, even with the opponent near: take it to a side wall and leave it there at a controlled pace so it
            # climbs (boost to get there is free close to the ball), then go up after it
            if not in_ko and not air and b.position[1] > -2500 and abs(b.position[0]) > 2000 and b.linear_velocity[1] > 0                     and 700 < b.linear_velocity[0] * np.sign(b.position[0]) < 2200 and self._ok(s, "wallset"):
                r += 0.8
                s["wallset_t"] = t
            # ...and the pay-off: reaching it in the air within 5 s of that setup
            if air and not player.on_ground and 0 < t - s.get("wallset_t", -999) <= 75 and self._ok(s, "setup_hit"):
                r += 2.5
                s["wallset_t"] = -999

            # precise, hard shots away from the keeper
            if q > 0.3 and self._ok(s, "shot"):
                r += 1.5 * q

            # flip reset follow-up: the flip that was regained is used to hit the ball
            if 0 <= t - s["dodge_after_reset"] <= 8 and self._ok(s, "reset_hit"):
                r += 2.0 + 4.0 * q
                s["dodge_after_reset"] = -999

            # glued air dribble: repeated close air touches with the ball staying on top
            if air and dist < 300 and rel[2] > 20:
                gap = t - s["touch_t"]
                s["streak"] = s["streak"] + 1 if (s["touch_air"] and gap <= 15) else 1
                bonus = 0.1 * min(s["streak"], 8)
                if s["streak"] >= 2 and s["air_carry"] < CAP["air_carry"]:
                    s["air_carry"] += bonus
                    r += bonus
            else:
                s["streak"] = 0

            # double touch: a second, separate air touch shortly after the first (not a dribble)
            gap = t - s["touch_t"]
            if air and s["touch_air"] and 8 <= gap <= 45 and b.linear_velocity[1] > 1200 and self._ok(s, "double"):
                r += 1.0 + 3.0 * q

            # flick: hit the ball off the car hood within ~0.5 s of carrying it, sending it fast
            if (not player.on_ground) and t - s["carry_t"] <= 8 and ball_speed > 1800 and b.linear_velocity[1] > 1500 \
                    and c.position[2] < 600 and self._ok(s, "flick"):
                r += 1.0 + 4.0 * q

            # ceiling / wall touches (car upside down or on a side wall)
            up_z = float(c.up()[2]) if hasattr(c, "up") else 1.0
            if up_z < -0.6 and c.position[2] > 1600 and self._ok(s, "ceiling"):
                r += 1.0 + 1.5 * float(np.clip(b.linear_velocity[1] / 2500.0, 0, 1))
            elif up_z < 0.3 and c.position[2] > 300 and self._ok(s, "wall"):
                r += 0.3

            s["touch_t"] = t
            s["touch_air"] = air

        return float(r * self.scale)

    def get_final_reward(self, player, state, previous_action):
        return self.get_reward(player, state, previous_action)
