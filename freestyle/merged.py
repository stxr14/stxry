"""Training environment of the one merged network (match + freestyle, V1.2): every worker plays both.

Normal games (self-play, Chronos, a few drills; freestyle inputs zero) and the freestyle drills (freestyle/air.py;
freestyle inputs set) take turns so that each gives about half of the learner's samples (FREESTYLE_AIR_FRAC).
"""
import os

import numpy as np

from .air import build_air_env
from .env import build_env
from .opponent import ChronosOpponentEnv

import core  # noqa: E402  (bot/ is put on the path by freestyle.air)


class MergedEnv:
    def __init__(self, match_env, air_env, air_frac=0.5):
        self.match, self.air, self.air_frac = match_env, air_env, air_frac
        self.observation_space, self.action_space = air_env.observation_space, air_env.action_space
        self.steps = {False: 0, True: 0}            # learner samples from each kind of play
        self.freestyle = False

    def reset(self):
        total = sum(self.steps.values())
        self.freestyle = self.steps[True] < self.air_frac * total
        if self.freestyle:
            return self.air.reset()
        return self._pad(self.match.reset())

    def step(self, actions):
        if self.freestyle:
            obs, rew, done, info = self.air.step(actions)
        else:
            obs, rew, done, info = self.match.step(actions)
            obs = self._pad(obs)
        self.steps[self.freestyle] += len(obs)
        return obs, rew, done, info

    @staticmethod
    def _pad(obs):
        """A normal game: the freestyle inputs are zero."""
        obs = np.asarray(obs, dtype=np.float32)
        return np.concatenate([obs, np.zeros((len(obs), core.AIR_EXTRA), dtype=np.float32)], 1)

    def render(self):
        (self.air if self.freestyle else self.match).render()

    def close(self):
        self.match.close()
        self.air.close()


def build_merged_env(log_dir=os.path.join("logs", "vs_chronos")):
    holder = []
    match = ChronosOpponentEnv(build_env("mixed", manager_out=holder), holder[0], log_dir=log_dir)
    if log_dir is None:
        holder[0].log_dir = None
    air = build_air_env(log_dir=None if log_dir is None else os.path.join("logs", "air"))
    return MergedEnv(match, air, float(os.environ.get("FREESTYLE_AIR_FRAC", "0.5")))
