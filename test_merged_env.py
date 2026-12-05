"""The training environment of the one merged network: normal games and freestyle drills in every worker.

    .venv\\Scripts\\python.exe test_merged_env.py
"""
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "bot"))
os.environ["FREESTYLE_P_PLAY"] = "0.85"
os.environ["FREESTYLE_CHRONOS_FRAC"] = "0.5"

import torch

torch.set_num_threads(2)

import core
from freestyle.merged import build_merged_env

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


ENV = build_merged_env(log_dir=None)


def both_kinds_of_play_in_equal_shares_with_the_right_inputs():
    rng = np.random.default_rng(0)
    steps = {False: 0, True: 0}
    agents = set()
    while sum(steps.values()) < 6000:
        obs = ENV.reset()
        freestyle = ENV.freestyle
        done = False
        while not done:
            x = np.asarray(obs)
            assert x.ndim == 2 and x.shape[1] == 143 + core.AIR_EXTRA, x.shape
            if freestyle:
                assert x.shape[0] == 1 and x[0, 143 + 5] == 1, "a drill: one learner, freestyle input on"
            else:
                assert np.all(x[:, 143:] == 0), "a normal game: freestyle inputs off"
                agents.add(x.shape[0])
            obs, rew, done, _ = ENV.step(rng.integers(0, 90, len(x)))
            assert len(rew) == len(x), (len(rew), len(x))
            steps[freestyle] += len(x)
    share = steps[True] / sum(steps.values())
    assert 0.4 < share < 0.6, (share, steps)
    assert agents == {1, 2}, ("games against Chronos and self-play", agents)


def the_learner_sees_the_new_input_size():
    assert ENV.observation_space.shape[-1] == 143 + core.AIR_EXTRA, ENV.observation_space.shape


def focused_copying_gives_match_takeovers_a_third_of_the_samples():
    import merge
    sd = merge.start_weights(merge.MATCH / "PPO_POLICY.pt")
    keys = sorted((k for k in sd if k.endswith("weight")), key=lambda k: int(k.split(".")[1]))
    student = [(sd[k].numpy(), sd[k.replace("weight", "bias")].numpy()) for k in keys]
    feeder = merge.Feeder(student, {"match": 0.9, "air": 0.9}, np.random.default_rng(0), focus=True)
    n = {"normal": 0, "take": 0, "drill": 0}

    def emit(x, target, freestyle):
        if not freestyle:
            assert not x[143:].any()
            n["normal"] += 1
        else:
            assert x[143 + 5] == 1
            n["take" if feeder.in_match else "drill"] += 1

    while sum(n.values()) < 5000:
        feeder.play(emit)
    share = {k: v / sum(n.values()) for k, v in n.items()}
    assert all(0.22 < v < 0.45 for v in share.values()), share


for fn in (both_kinds_of_play_in_equal_shares_with_the_right_inputs, the_learner_sees_the_new_input_size,
           focused_copying_gives_match_takeovers_a_third_of_the_samples):
    check(fn.__name__, fn)
print("%d failed" % len(FAILED) if FAILED else "ALL PASS", flush=True)
os._exit(1 if FAILED else 0)
