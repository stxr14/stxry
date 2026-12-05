"""The one merged network (match + freestyle), its inputs, and the aerial touches that come before a flip reset.

    .venv\\Scripts\\python.exe test_merged.py
"""
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "bot"))

import torch

torch.set_num_threads(2)

import core

FAILED = []
SOURCES = ROOT / "checkpoints" / "keep" / "merge_sources"


def check(name, fn):
    try:
        fn()
        print("PASS", name, flush=True)
    except Exception as e:                                           # noqa: BLE001
        FAILED.append(name)
        print("FAIL", name, "->", type(e).__name__, e, flush=True)
        if not isinstance(e, AssertionError):
            traceback.print_exc()


# --------------------------------------------------------------------------- inputs and starting point
def new_inputs_are_added_after_the_old_ones():
    x = core.air_extras(2, 3, False, True, 30, touches=2)
    assert x.shape == (core.AIR_EXTRA,) and core.AIR_EXTRA == 7, x.shape
    assert np.allclose(x, [2 / 3, 1.0, 0.0, 1.0, 30 / 45, 1.0, 2 / 3]), x    # old five, then "freestyle on" and touches
    assert core.air_extras(0, 0, False, False, 0).tolist() == [0, 0, 0, 0, 0, 1, 0], "carry drill must differ from a match"


def merged_net_starts_as_exactly_the_match_net():
    import merge
    a = core.Policy(str(SOURCES / "match_3778121503" / "PPO_POLICY.pt"))
    sd = merge.start_weights(SOURCES / "match_3778121503" / "PPO_POLICY.pt")
    assert sd["model.0.weight"].shape[1] == 143 + core.AIR_EXTRA
    m = core.Policy.from_state(sd)
    rng = np.random.default_rng(0)
    for _ in range(50):
        o = rng.normal(0, 0.5, 143).astype(np.float32)
        x = np.concatenate([o, np.zeros(core.AIR_EXTRA, np.float32)])
        with torch.no_grad():
            assert torch.allclose(a.net(torch.from_numpy(o)), m.net(torch.from_numpy(x)), rtol=0, atol=1e-3)


def an_older_network_ignores_inputs_it_does_not_have():
    a = core.Policy(str(SOURCES / "match_3778121503" / "PPO_POLICY.pt"))
    o = np.random.default_rng(1).normal(0, 0.5, 143).astype(np.float32)
    x = np.concatenate([o, np.ones(core.AIR_EXTRA, np.float32)])
    assert a.act(x) == a.act(o)


def the_bot_feeds_zeros_in_normal_play_and_the_switch_inputs_when_freestyling():
    o = np.arange(143, dtype=np.float32)
    normal = core.policy_input(o, None)
    assert normal.shape == (150,) and np.array_equal(normal[:143], o) and not normal[143:].any()
    extra = core.air_extras(1, 3, False, False, 9, 3)
    free = core.policy_input(o, extra)
    assert np.array_equal(free[:143], o) and np.array_equal(free[143:], extra) and free.dtype == np.float32


# --------------------------------------------------------------------------- counting touches
G = np.array([0.0, 0.0, core.GRAVITY * core.TICK_SKIP / 120.0])
CAR_V = np.array([0.0, 600.0, 200.0])


def feed(counter, kicks, car=(0, 0, 800), ball=(0, 120, 900), vel=(0, 700, 250), on_ground=False,
         fwd=(0, 1, 0), up=(0, 0, 1), side=1.0):
    """One step per entry of kicks: the extra change in ball speed that step (zeros = free flight)."""
    v = np.array(vel, float)
    counted = 0
    for k in kicks:
        v = v + G + np.array(k, float)
        counted += counter.update(on_ground, np.array(car, float), CAR_V, np.array(ball, float), v,
                                  np.array(fwd, float), np.array(up, float), side)
    return counted


FREE, POP = (0, 0, 0), (0, 0, 220)


def separate_pops_count_one_each():
    c = core.TouchCounter()
    assert feed(c, [FREE] + ([POP] + [FREE] * 4) * 3) == 3 and c.done == 3, c.done


def one_long_contact_counts_once():
    c = core.TouchCounter()
    assert feed(c, [FREE] + [(0, 0, 130)] * 12) == 1, c.done


def not_a_touch():
    cases = {
        "ball just falling": dict(kicks=[FREE] * 20),
        "kick with the car far away": dict(kicks=[FREE, POP], ball=(0, 900, 900)),
        "on the floor": dict(kicks=[FREE, POP], car=(0, 0, 17), ball=(0, 120, 93)),
        "wheels on the ball (that is a reset)": dict(kicks=[FREE, POP], on_ground=True),
        "ball bouncing off a wall": dict(kicks=[FREE, (-1400, 0, 0)], car=(3800, 0, 800), ball=(3990, 0, 850)),
        "blasting it away": dict(kicks=[FREE, (0, 2600, 400)]),
    }
    for name, kw in cases.items():
        assert feed(core.TouchCounter(), **kw) == 0, name


def only_touches_upright_and_facing_their_net_count():
    def one(**kw):
        return feed(core.TouchCounter(), [FREE, POP], **kw)

    s, c = np.sin(np.pi / 4), np.cos(np.pi / 4)
    assert one() == 1
    assert one(fwd=(0, c, s), up=(0, -s, c)) == 1, "nose up 45 degrees, as in a carry"
    assert one(up=(0, 0, -1)) == 0, "upside down"
    assert one(up=(1, 0, 0)) == 0, "on its side"
    assert one(fwd=(0, -1, 0)) == 0, "facing own net"
    assert one(fwd=(1, 0, 0)) == 0, "facing the side wall"
    assert one(fwd=(0, -1, 0), side=-1.0) == 1, "orange attacks the other way"
    assert one(side=-1.0) == 0


def no_reset_counts_before_the_touches():
    r = core.ResetCounter()
    me, b = np.array([0., 0, 800]), np.array([0., 0, 940])
    for _ in range(8):
        r.update(False, me, b)
    assert not r.update(True, me, b, allowed=False) and r.done == 0
    for _ in range(8):
        r.update(False, me, b)
    assert r.update(True, me, b, allowed=True) and r.done == 1


def the_switch_wants_touches_then_the_reset():
    def car(pos, ground=False):
        return core.CarInfo(core.Body(pos, (0, 600, 200), (0, 0, 0), np.array([0., 1, 0]), np.array([0., 0, 1])), 1.0,
                            ground, True, False)

    far = car((0, 4800, 17), True)
    sw, v = core.FreestyleSwitch(), np.array([0., 700, 250])

    def step(kick=FREE, ground=False):
        nonlocal v
        v = v + G + np.array(kick, float)
        return sw.step(car((0, 500, 800), ground), far, core.Body((0, 620, 900), v, (0, 0, 0)), False)

    for _ in range(8):
        e = step()
    assert e is not None and e[5] == 1 and e[6] == 0, e
    e = step(ground=True)                                   # a reset straight away does not count
    assert e[0] == 0, e
    for _ in range(3):
        for _ in range(4):
            step()
        e = step(POP)
    assert abs(e[6] - 1.0) < 1e-6, e
    for _ in range(8):
        step()
    e = step(ground=True)
    assert abs(e[0] - 1 / 3) < 1e-6, e


def an_older_freestyle_net_still_has_its_reset_counted_at_once():
    def car(ground):
        return core.CarInfo(core.Body((0, 500, 800), (0, 600, 200), (0, 0, 0), np.array([0., 1, 0]), np.array([0., 0, 1])),
                            1.0, ground, True, False)

    far = core.CarInfo(core.Body((0, 4800, 17), (0, 0, 0), (0, 0, 0)), 1.0, True, True, False)
    b = core.Body((0, 620, 900), (0, 700, 250), (0, 0, 0))
    old, new = core.switch_for(148), core.switch_for(150)
    for sw, counted in ((old, 1 / 3), (new, 0.0)):
        for _ in range(8):
            sw.step(car(False), far, b, False)
        e = sw.step(car(True), far, b, False)
        assert abs(e[0] - counted) < 1e-6, (counted, e)
    assert core.switch_for(150, touch_rule=False).touches_first == 0, "merged network before it has learned the touches"


# --------------------------------------------------------------------------- the training drills
from types import SimpleNamespace as NS

from freestyle import air

HOLDER = []
ENV = air.build_air_env(HOLDER, log_dir=None)
MGR = HOLDER[0]


def start(name, level, ground=0.0):
    MGR.force(name, level=level)
    MGR.drills[name].ground_frac = ground
    MGR.drills[name].pick_f = lambda L, rng: L
    obs = ENV.reset()
    return obs, MGR.drills[name]


def chain_drills_want_touches_first_and_the_others_do_not():
    for name in ("one_reset", "two_resets", "three_resets"):
        obs, _ = start(name, 0.0)
        assert MGR.ctx["touches_first"] == 3 and MGR.ctx["touch_count"].done == 3, (name, "easy: only the reset left")
        assert obs[0].shape == (143 + core.AIR_EXTRA,) and obs[0][-2] == 1 and obs[0][-1] == 1, obs[0][-7:]
        for ground in (0.0, 1.0):
            obs, _ = start(name, 1.0, ground)
            assert MGR.ctx["touch_count"].done == 0 and obs[0][-1] == 0, (name, ground)
    for name in ("air_carry", "reset_double_tap"):
        start(name, 1.0)
        assert MGR.ctx["touches_first"] == 0, name


def a_reset_does_not_count_until_the_touches_are_done():
    _, drill = start("one_reset", 1.0)
    obs = ENV.env._match._obs_builder
    state = ENV.env._prev_state
    p, b = state.players[0], state.ball
    p.car_data.position[:] = (0, 0, 800)
    b.position[:] = (0, 0, 940)

    def touch_the_ball_with_the_wheels():
        p.on_ground = False
        for _ in range(8):
            obs.pre_step(state)
        p.on_ground = True
        obs.pre_step(state)
        return MGR.ctx["counter"].done

    assert touch_the_ball_with_the_wheels() == 0, "no touches yet"
    MGR.ctx["touch_count"].done = 3
    assert touch_the_ball_with_the_wheels() == 1


def a_reset_before_the_touches_ends_the_attempt_and_costs():
    _, drill = start("one_reset", 1.0)
    obs = ENV.env._match._obs_builder
    state = ENV.env._prev_state
    p, b = state.players[0], state.ball
    p.car_data.position[:] = (0, 0, 800)
    b.position[:] = (0, 0, 940)
    MGR.t = 40
    p.on_ground = False
    for _ in range(8):
        obs.pre_step(state)
    assert not drill.dead(state, MGR) and not MGR.ctx.get("early_reset")
    MGR.ctx["shape"] = MGR.ctx["tshape"] = MGR.ctx["slow"] = 99.0        # leave only the penalty
    p.on_ground = True                                                   # wheels on the ball with no touches yet
    obs.pre_step(state)
    assert MGR.ctx.get("early_reset") and drill.dead(state, MGR), "the attempt must end"
    first, second = drill.reward(p, state, None, MGR), drill.reward(p, state, None, MGR)
    assert first == -3.0 and second == 0.0, (first, second)

    _, drill = start("one_reset", 0.0)                                   # touches already done: a reset is wanted
    obs, state = ENV.env._match._obs_builder, ENV.env._prev_state
    p, b = state.players[0], state.ball
    p.car_data.position[:] = (0, 0, 800)
    b.position[:] = (0, 0, 940)
    p.on_ground = False
    for _ in range(8):
        obs.pre_step(state)
    p.on_ground = True
    obs.pre_step(state)
    assert MGR.ctx["counter"].done == 1 and not MGR.ctx.get("early_reset")


def fake_car(forward, up, pos=(0.0, 0.0, 800.0), vel=(0.0, 500.0, 100.0)):
    f, u = np.array(forward, float), np.array(up, float)
    data = NS(position=np.array(pos, float), linear_velocity=np.array(vel, float), forward=lambda: f, up=lambda: u,
              right=lambda: np.cross(u, f))
    return NS(car_data=data, ball_touched=False, on_ground=False, car_id=1)


def shaping(touches, forward, up, ball=(0.0, 110.0, 900.0), drill="one_reset"):
    """What one step in this attitude pays, after `touches` touches."""
    d = MGR.drills[drill]
    MGR.t = 50
    MGR.ctx = {"touches_first": d.touches_first, "touch_count": core.TouchCounter(touches), "counter": core.ResetCounter(0),
               "blue0": 0}
    state = NS(ball=NS(position=np.array(ball, float), linear_velocity=np.array((0.0, 500.0, 100.0))), blue_score=0)
    return d.reward(fake_car(forward, up), state, None, MGR)


UPRIGHT, NOSE, UNDER = (0, 0, 1), (0, 1, 0), (0, 0, -1)
ABOVE = (0.0, 20.0, 940.0)


def attempts_that_still_need_touches_start_upright_under_the_ball_not_set_for_a_reset():
    rng_levels = (0.3, 0.5, 0.7)
    for name in ("one_reset",):
        for level in rng_levels:
            for _ in range(20):
                start(name, level)
                p, b = ENV.env._prev_state.players[0], ENV.env._prev_state.ball
                assert MGR.ctx["touch_count"].done < 3, level
                to_ball = b.position - p.car_data.position
                assert p.car_data.up()[2] > 0.75, (level, "car not upright", p.car_data.up())
                assert to_ball[2] > 100 and np.linalg.norm(to_ball) < 330, (level, "ball not just above the car", to_ball)
                assert not p.has_flip, "the reset must still be needed"
    start("one_reset", 0.0)                                 # all touches done: lined up for the reset, wheels up
    assert ENV.env._prev_state.players[0].car_data.up()[2] < -0.9


def touches_can_actually_be_made_from_those_starts():
    """The ball is coming down on the upright car, so the first upright touch comes even with no input: learnable."""
    MGR.rng = np.random.default_rng(0)
    np.random.seed(0)
    got = 0
    for _ in range(60):
        start("one_reset", 0.4)
        before = MGR.ctx["touch_count"].done
        for _ in range(25):
            _, _, done, _ = ENV.step([air.IDLE])
            if MGR.ctx["touch_count"].done > before:
                got += 1
                break
            if done:
                break
    assert got >= 45, "a counted touch in only %d of 60 attempts" % got


def before_the_touches_it_wants_the_car_upright_and_facing_the_net():
    good = shaping(0, NOSE, UPRIGHT)
    assert good > shaping(0, NOSE, UNDER) + 0.03, ("upright vs upside down", good, shaping(0, NOSE, UNDER))
    assert good > shaping(0, (0, -1, 0), UPRIGHT) + 0.01, "facing away from their net"


def after_the_touches_it_wants_the_wheels_under_the_ball_still_facing_forward():
    rolled = shaping(3, NOSE, UNDER, ABOVE)
    assert rolled > shaping(3, NOSE, UPRIGHT, ABOVE) + 0.03, "wheels towards the ball"
    assert rolled > shaping(3, (0, -1, 0), UNDER, ABOVE) + 0.01, "air rolled under it beats flipped over backwards"


def each_touch_before_the_reset_pays_but_only_three():
    d = MGR.drills["one_reset"]
    paid = []
    shaping(0, NOSE, UPRIGHT)                                # fills ctx
    MGR.ctx["tshape"] = MGR.ctx["shape"] = 99.0              # shaping used up: only the touch pay is left
    state = NS(ball=NS(position=np.array(ABOVE), linear_velocity=np.zeros(3)), blue_score=0)
    for n in range(1, 6):
        MGR.t += 10
        MGR.ctx["touch_count"].done = n
        MGR.ctx["air_touch_step"] = MGR.t
        paid.append(d.reward(fake_car(NOSE, UPRIGHT, vel=(0, 0, 0)), state, None, MGR))
    assert paid[:3] == [2.0, 2.0, 2.0] and paid[3:] == [0.0, 0.0], paid


for fn in (new_inputs_are_added_after_the_old_ones, merged_net_starts_as_exactly_the_match_net,
           an_older_network_ignores_inputs_it_does_not_have, separate_pops_count_one_each,
           the_bot_feeds_zeros_in_normal_play_and_the_switch_inputs_when_freestyling, one_long_contact_counts_once,
           not_a_touch, only_touches_upright_and_facing_their_net_count, a_reset_before_the_touches_ends_the_attempt_and_costs,
           no_reset_counts_before_the_touches, the_switch_wants_touches_then_the_reset,
           an_older_freestyle_net_still_has_its_reset_counted_at_once,
           chain_drills_want_touches_first_and_the_others_do_not, a_reset_does_not_count_until_the_touches_are_done,
           attempts_that_still_need_touches_start_upright_under_the_ball_not_set_for_a_reset,
           touches_can_actually_be_made_from_those_starts,
           before_the_touches_it_wants_the_car_upright_and_facing_the_net,
           after_the_touches_it_wants_the_wheels_under_the_ball_still_facing_forward,
           each_touch_before_the_reset_pays_but_only_three):
    check(fn.__name__, fn)
print("%d failed" % len(FAILED) if FAILED else "ALL PASS", flush=True)
os._exit(1 if FAILED else 0)
