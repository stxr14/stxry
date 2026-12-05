"""Keeps normal play from eroding while the one network learns freestyle moves.

rlgym-ppo does not normalise advantages, so the freestyle drills' large rewards move the shared network far more than
normal games do, and normal play drifts (measured 2026-12-05: 34% -> 25% of goals against Chronos' best move in 70M
steps). After every PPO update this takes the collected states that are normal play (all freestyle inputs zero) and
pulls the policy's choices on them back to a frozen copy of the network from before that training. Freestyle states are
left to PPO. While it is on, normal play is held at that level rather than improved.
"""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "bot"))
import core  # noqa: E402

TEACHER = Path(__file__).parent.parent / "checkpoints" / "keep" / "merged_before_touches" / "PPO_POLICY.pt"


def _log_probs(policy, obs):
    return torch.log_softmax(policy.model[:-1](obs), -1)      # model[-1] is the softmax


class MatchAnchor:
    def __init__(self, policy, teacher_path=TEACHER, steps=15, batch=8192, lr=2e-5):
        self.policy, self.steps, self.batch = policy, steps, batch
        self.teacher = copy.deepcopy(policy)
        device = next(policy.parameters()).device
        self.teacher.load_state_dict(torch.load(teacher_path, map_location=device))
        self.teacher.requires_grad_(False)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)     # its own, so PPO's momentum is untouched

    def run(self, states):
        """Pull the policy back on the normal-play rows of `states`; returns the mean KL from the teacher on them."""
        normal = torch.nonzero((states[:, -core.AIR_EXTRA:] == 0).all(1)).flatten()
        if not len(normal):
            return 0.0
        device = next(self.policy.parameters()).device
        total = 0.0
        for _ in range(self.steps):
            rows = normal[torch.randint(len(normal), (min(self.batch, len(normal)),), device=normal.device)]
            obs = states[rows].to(device)
            with torch.no_grad():
                wanted = _log_probs(self.teacher, obs)
            kl = (wanted.exp() * (wanted - _log_probs(self.policy, obs))).sum(-1).mean()
            self.optimizer.zero_grad()
            kl.backward()
            self.optimizer.step()
            total += kl.item()
        return total / self.steps

    @classmethod
    def attach(cls, learner, teacher_path=TEACHER, **kwargs):
        """Run the anchor after each PPO update of an rlgym-ppo Learner."""
        ppo = learner.ppo_learner
        anchor = cls(ppo.policy, teacher_path, **kwargs)
        learn = ppo.learn

        def learn_then_anchor(exp):
            report = learn(exp)
            report["Match Anchor KL"] = anchor.run(exp.states)
            print("Match Anchor KL: %.4f" % report["Match Anchor KL"], flush=True)
            return report

        ppo.learn = learn_then_anchor
        return anchor
