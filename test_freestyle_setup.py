"""Wall setups in the freestyle training and in the match switch.

    .venv\\Scripts\\python.exe test_freestyle_setup.py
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
from freestyle import air
from freestyle.drills import STEPS_PER_SEC

FAILED = []


def check(name, fn):
    try:
        fn()
        print("PASS", name, flush=True)
    except Exception as e:                                           # noqa: BLE001
        FAILED.append(name)
        print("FAIL", name, "->", type(e).__name__, e, flush=True)
        if not isinstance(e, AssertionError):
            traceback.print_exc()


holder = []
ENV = air.build_air_env(holder, log_dir=None)
MGR = holder[0]


def start(name, level, ground):
    MGR.force(name, level=level)
    MGR.drills[name].ground_frac = ground
    ENV.reset()
    s = ENV.env._prev_state
    return s.players[0], s.ball


# --------------------------------------------------------------------------- training
def ground_start_in_every_drill():
    for cls in air.AIR_DRILLS:
        for level in (0.0, 1.0):
            for _ in range(10):
                p, b = start(cls.name, level, 1.0)
                assert p.car_data.position[2] < 40, (cls.name, "car not on the ground", p.car_data.position)
                assert b.position[2] < 150, (cls.name, "ball not on the ground", b.position)
                assert abs(b.linear_velocity[0]) > 300, (cls.name, "ball not rolling to a side wall", b.linear_velocity)
                assert b.linear_velocity[0] * p.car_data.forward()[0] > 0, (cls.name, "car faces away from the wall")


def a_third_of_attempts_start_on_the_ground():
    for cls in air.AIR_DRILLS:
        MGR.drills[cls.name].__dict__.pop("ground_frac", None)
        MGR.force(cls.name, level=0.0)
        n = 0
        for _ in range(300):
            ENV.reset()
            n += ENV.env._prev_state.players[0].car_data.position[2] < 40
        assert 0.25 < n / 300 < 0.42, (cls.name, n / 300)


def ground_attempt_is_not_cut_off_while_driving_to_the_wall():
    for cls in air.AIR_DRILLS:
        start(cls.name, 0.0, 1.0)
        for i in range(20):
            _, _, done, _ = ENV.step([air.IDLE])
            assert not done, (cls.name, "ended after %d steps" % (i + 1))
        assert MGR.ctx["max_seconds"] == MGR.current.max_seconds + 5, cls.name


def doing_nothing_on_the_ground_still_ends():
    start("air_carry", 0.0, 1.0)
    for i in range(int(STEPS_PER_SEC * 20)):
        _, _, done, _ = ENV.step([air.IDLE])
        if done:
            assert i < STEPS_PER_SEC * 10, "took %d steps" % i
            return
    raise AssertionError("never ended")


def levels_ignore_easy_and_ground_attempts():
    name = "two_resets"
    MGR.force(name, level=0.4)
    MGR.drills[name].__dict__.pop("ground_frac", None)
    graded = 0
    for _ in range(400):
        ENV.reset()
        ctx = MGR.ctx
        if ctx["graded"]:
            graded += 1
            assert abs(ctx["f"] - 0.4) < 1e-9 and not ctx["ground"], (ctx["f"], ctx["ground"])
    assert 40 < graded < 160, graded
    for flag, rises in ((False, False), (True, True)):
        MGR.levels[name] = 0.4
        MGR.hist[name].clear()
        MGR.current = MGR.drills[name]
        for _ in range(60):
            MGR.ctx = {"graded": flag}
            MGR._finish(True)
        assert (MGR.levels[name] > 0.4) == rises, (flag, MGR.levels[name])


def match_network_sets_up_from_the_ground_and_it_is_counted():
    policy = core.Policy(str(air.MATCH_DIR / "PPO_POLICY.pt"))
    torch.manual_seed(0)
    MGR.rng = np.random.default_rng(0)
    np.random.seed(0)
    for s in ENV.stats.values():
        for k in s:
            s[k] = 0
    for _ in range(80):
        start("air_carry", 1.0, 1.0)
        obs, done = ENV.env._prev_state, False
        o = ENV.reset()
        while not done:
            o, _, done, _ = ENV.step([policy.act(o[0][:143], deterministic=True)])
    s = ENV.stats["air_carry"]
    print("     match network, ground starts: setup done %d/%d, goals %d" % (s["setups"], s["ground"], s["goals"]))
    assert s["ground"] == 80, s
    assert s["setups"] >= 48, s


def every_attempt_starts_without_leftovers_from_the_last_one():
    game = ENV.env._game
    start("air_carry", 0.0, 1.0)
    for car_ in game.cars:                       # as after being demoed mid-powerslide at full speed
        cs = car_.get_state()
        cs.is_demoed, cs.demo_respawn_timer, cs.handbrake_val = True, 3.0, 1.0
        cs.is_supersonic, cs.supersonic_time, cs.is_flipping = True, 1.0, True
        car_.set_state(cs)
    p, _ = start("air_carry", 0.0, 1.0)
    for car_ in game.cars:
        cs = car_.get_state()
        left = (cs.is_demoed, cs.demo_respawn_timer, cs.handbrake_val, cs.is_supersonic, cs.is_flipping)
        assert left == (False, 0.0, 0.0, False, False), left
    assert not p.is_demoed and p.on_ground
    p, _ = start("two_resets", 0.0, 0.0)
    assert not p.on_ground, "a car placed in the air must not read as on the ground"


# --------------------------------------------------------------------------- the switch in a match
def car(pos, ground=True, boost=1.0):
    return core.CarInfo(core.Body(pos, (0, 0, 0), (0, 0, 0), np.array([1., 0, 0]), np.array([0., 0, 1])),
                        boost, ground, True, False)


def ball(pos, vel=(0, 0, 0)):
    return core.Body(pos, vel, (0, 0, 0))


FAR = car((0, 4800, 17))
ME = car((1500, 0, 17))
ROLLING = ball((1900, 80, 93), (900, 200, 0))


def takes_over_for_its_own_setup():
    assert core.FreestyleSwitch().step(ME, FAR, ROLLING, False) is not None
    mirrored = core.FreestyleSwitch().step(car((-1500, 0, 17)), car((0, -4800, 17)), ball((-1900, -80, 93), (-900, -200, 0)), True)
    assert mirrored is not None, "orange, other wall"


def leaves_the_ground_ball_alone_when_it_is_not_a_setup():
    cases = {
        "opponent close": (ME, car((2300, 900, 17)), ROLLING),
        "low boost": (car((1500, 0, 17), boost=0.2), FAR, ROLLING),
        "ball not going to a side wall": (ME, FAR, ball((1900, 80, 93), (0, 900, 0))),
        "car ahead of the ball": (car((2300, 80, 17)), FAR, ROLLING),
        "own half": (car((1500, -3000, 17)), FAR, ball((1900, -2900, 93), (900, 200, 0))),
    }
    for name, (me, enemy, b) in cases.items():
        assert core.FreestyleSwitch().step(me, enemy, b, False) is None, name


def keeps_the_car_through_the_setup_then_into_the_air():
    sw = core.FreestyleSwitch()
    assert sw.step(ME, FAR, ROLLING, False) is not None
    steps = [
        (car((2600, 150, 17)), ball((3000, 250, 93), (900, 200, 0))),          # chasing it to the wall
        (car((3600, 300, 17)), ball((3980, 400, 600), (0, 100, 700))),         # ball up the wall, car still below
        (car((4079, 400, 500)), ball((3975, 420, 900), (-100, 100, 400))),     # car climbing the wall
        (car((3600, 500, 900), ground=False), ball((3500, 560, 1050), (-300, 100, 100))),   # in the air with it
    ]
    for i, (me, b) in enumerate(steps):
        assert sw.step(me, FAR, b, False) is not None, "handed back at step %d" % i


def gives_up_the_setup_when_it_fails():
    sw = core.FreestyleSwitch()
    sw.step(ME, FAR, ROLLING, False)
    assert sw.step(car((2000, 100, 17)), car((2600, 700, 17)), ball((2400, 180, 93), (900, 200, 0)), False) is None, \
        "opponent arrived"
    sw = core.FreestyleSwitch()
    sw.step(ME, FAR, ROLLING, False)
    slow = (car((2000, 100, 17)), FAR, ball((2400, 180, 93), (400, 0, 0)), False)
    kept = [sw.step(*slow) is not None for _ in range(core.TICK_SKIP * 20)]
    assert kept[0] and not kept[100], "still setting up after 100 decisions"


for fn in (ground_start_in_every_drill, a_third_of_attempts_start_on_the_ground,
           ground_attempt_is_not_cut_off_while_driving_to_the_wall, doing_nothing_on_the_ground_still_ends,
           levels_ignore_easy_and_ground_attempts, match_network_sets_up_from_the_ground_and_it_is_counted,
           every_attempt_starts_without_leftovers_from_the_last_one, takes_over_for_its_own_setup,leaves_the_ground_ball_alone_when_it_is_not_a_setup,
           keeps_the_car_through_the_setup_then_into_the_air, gives_up_the_setup_when_it_fails):
    check(fn.__name__, fn)
print("%d failed" % len(FAILED) if FAILED else "ALL PASS", flush=True)
os._exit(1 if FAILED else 0)
