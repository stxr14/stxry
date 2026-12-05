"""The match anchor: after each PPO update the one network is pulled back to its old normal-play choices.

    .venv\\Scripts\\python.exe test_anchor.py
"""
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "bot"))

import torch

torch.set_num_threads(4)

from rlgym_ppo.ppo.discrete_policy import DiscreteFF

import core
from freestyle.anchor import MatchAnchor

FAILED = []
TEACHER = ROOT / "checkpoints" / "keep" / "merged_before_touches" / "PPO_POLICY.pt"
DIM = 143 + core.AIR_EXTRA


def check(name, fn):
    try:
        fn()
        print("PASS", name, flush=True)
    except Exception as e:                                           # noqa: BLE001
        FAILED.append(name)
        print("FAIL", name, "->", type(e).__name__, e, flush=True)
        if not isinstance(e, AssertionError):
            traceback.print_exc()


def student(noise):
    torch.manual_seed(0)
    p = DiscreteFF(DIM, 90, (1024, 1024, 512, 512), "cpu")
    p.load_state_dict(torch.load(TEACHER, map_location="cpu"))
    with torch.no_grad():
        for w in p.parameters():
            w.add_(torch.randn_like(w) * noise)
    return p


def states(n, freestyle):
    x = torch.randn(n, DIM, generator=torch.Generator().manual_seed(1)) * 0.5
    x[:, 143:] = 0
    if freestyle:
        x[:, 143 + 5] = 1
    return x


def kl(p, teacher, x):
    with torch.no_grad():
        t = torch.log_softmax(teacher.model[:-1](x), -1)
        s = torch.log_softmax(p.model[:-1](x), -1)
        return float((t.exp() * (t - s)).sum(-1).mean())


def pulls_normal_play_back_to_the_teacher():
    p, teacher = student(0.002), student(0.0)
    x = torch.cat([states(3000, False), states(3000, True)])
    anchor = MatchAnchor(p, TEACHER, steps=30, batch=1024, lr=1e-4)
    before = kl(p, teacher, states(3000, False))
    anchor.run(x)
    after = kl(p, teacher, states(3000, False))
    assert before > 0.01 and after < before * 0.5, (before, after)


def never_trains_on_freestyle_states():
    p = student(0.002)
    kept = [w.clone() for w in p.parameters()]
    MatchAnchor(p, TEACHER, steps=5, batch=256, lr=1e-4).run(states(2000, True))
    assert all(torch.equal(a, b) for a, b in zip(kept, p.parameters()))


def runs_after_every_ppo_update():
    p = student(0.002)
    calls = []

    def learn(exp):
        calls.append("ppo")
        return {"Policy Entropy": 1.0}

    learner = NS(ppo_learner=NS(policy=p, learn=learn, device="cpu"))
    anchor = MatchAnchor.attach(learner, TEACHER, steps=2, batch=256)
    report = learner.ppo_learner.learn(NS(states=states(1000, False)))
    assert calls == ["ppo"] and report["Policy Entropy"] == 1.0 and report["Match Anchor KL"] >= 0, report
    assert anchor.policy is p


for fn in (pulls_normal_play_back_to_the_teacher, never_trains_on_freestyle_states, runs_after_every_ppo_update):
    check(fn.__name__, fn)
print("%d failed" % len(FAILED) if FAILED else "ALL PASS", flush=True)
os._exit(1 if FAILED else 0)
