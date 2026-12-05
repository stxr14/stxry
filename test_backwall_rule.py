"""The match rule: no setup off its own back wall (bot/core.py BackwallRule).

    .venv\\Scripts\\python.exe test_backwall_rule.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "bot"))
import core

FAILED = []


def check(name, fn):
    try:
        fn()
        print("PASS", name)
    except Exception as e:                                           # noqa: BLE001
        FAILED.append(name)
        print("FAIL", name, "->", type(e).__name__, e)


def car(pos, ground=True):
    return core.CarInfo(core.Body(pos, (0, 0, 0), (0, 0, 0)), 1.0, ground, True, False)


def ball(pos, vel=(0, 0, 0)):
    return core.Body(pos, vel, (0, 0, 0))


UP_THE_WALL = ball((2400, -4900, 700), (0, 0, 300))


def blocks_on_its_own_back_wall_for_both_colours():
    assert core.BackwallRule().step(car((2400, -5100, 500)), UP_THE_WALL, False), "blue"
    assert core.BackwallRule().step(car((-2400, 5100, 500)), ball((-2400, 4900, 700), (0, 0, 300)), True), "orange"
    assert core.BackwallRule().step(car((3500, -4600, 500)), ball((3400, -4500, 700)), False), "own corner"


def leaves_everything_else_alone():
    cases = {
        "their back wall": (car((2400, 5100, 500)), ball((2400, 4900, 700))),
        "side wall": (car((4079, -2000, 500)), ball((3900, -2000, 700))),
        "floor by its own back wall": (car((2400, -4900, 17)), UP_THE_WALL),
        "midfield in the air": (car((0, 0, 600), ground=False), ball((0, 100, 800))),
    }
    for name, (me, b) in cases.items():
        assert not core.BackwallRule().step(me, b, False), name


def never_blocks_a_save():
    rule = core.BackwallRule()
    shot = ball((200, -3500, 500), (0, -2000, 200))
    assert not rule.step(car((1200, -5100, 400)), shot, False), "shot on net"
    assert not rule.step(car((300, -5100, 400)), ball((100, -4800, 300), (0, 0, 0)), False), "ball in front of the goal"


def stays_on_after_leaving_the_wall_until_back_on_the_floor():
    rule = core.BackwallRule()
    assert rule.step(car((2400, -5100, 500)), UP_THE_WALL, False)
    assert rule.step(car((2400, -4500, 800), ground=False), ball((2400, -4400, 950)), False), "jumped off: still blocked"
    assert not rule.step(car((2400, -3500, 17)), ball((2400, -3000, 93)), False), "landed"
    assert not rule.step(car((2400, -3500, 600), ground=False), ball((2400, -3400, 900)), False), "next aerial is free"


def blocked_choices_have_no_jump_or_boost():
    table = core.make_lookup_table()
    allowed = core.no_jump_or_boost(table)
    assert allowed.sum() > 10 and not table[allowed][:, 5].any() and not table[allowed][:, 6].any()
    policy = core.Policy(str(Path(__file__).parent / "checkpoints" / "keep" / "match_net" / "PPO_POLICY.pt"))
    rng = np.random.default_rng(0)
    for i in range(200):
        obs = rng.normal(0, 0.5, 143).astype(np.float32)
        for deterministic in (True, False):
            assert allowed[policy.act(obs, deterministic=deterministic, allowed=allowed)]


def freestyle_network_does_not_keep_the_car_deep_in_its_own_end():
    me, far = car((0, -3900, 600), ground=False), car((0, 4800, 17))
    deep = ball((0, -3800, 800))
    assert not core.freestyle_takeover(me, far, deep, False, True)
    assert core.freestyle_takeover(car((0, 500, 600), ground=False), far, ball((0, 600, 800)), False, True)


for fn in (blocks_on_its_own_back_wall_for_both_colours, leaves_everything_else_alone, never_blocks_a_save,
           stays_on_after_leaving_the_wall_until_back_on_the_floor, blocked_choices_have_no_jump_or_boost,
           freestyle_network_does_not_keep_the_car_deep_in_its_own_end):
    check(fn.__name__, fn)
print("%d failed" % len(FAILED) if FAILED else "ALL PASS")
sys.exit(1 if FAILED else 0)
