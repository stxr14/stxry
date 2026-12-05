"""Training environment from V1.2 on: some normal games are against Chronos (only stxry's car learns), the rest are
self-play (FREESTYLE_CHRONOS_FRAC sets the share, default 0.5).

Self-play and drills use stxry's network for both cars, so a step there gives two samples and a Chronos game step one.
Score against Chronos is written to logs/vs_chronos/worker_<pid>.json.
"""
import json
import os
from collections import deque

import numpy as np
import torch

from .chronos_opponent import SimChronos


class ChronosOpponentEnv:
    def __init__(self, env, mgr, log_dir=os.path.join("logs", "vs_chronos")):
        torch.set_num_threads(1)
        self.env, self.mgr = env, mgr
        self.observation_space, self.action_space = env.observation_space, env.action_space
        # Chronos samples its actions: against the always-same version stxry only learned to repeat one kickoff goal
        self.chronos = SimChronos(env._game, deterministic=False)
        self.rng = np.random.default_rng()
        self.chronos_frac = float(os.environ.get("FREESTYLE_CHRONOS_FRAC", "0.5"))
        self.me = None                  # stxry's car index in a game against Chronos, None in self-play or a drill
        self.log_dir = log_dir
        self.total = {"games": 0, "scored": 0, "conceded": 0, "touches": 0, "chronos_touches": 0, "steps": 0}
        for kind in ("kickoff", "open"):         # games by how they started
            self.total.update({kind + "_games": 0, kind + "_scored": 0, kind + "_conceded": 0})
        self.recent = deque(maxlen=100)          # +1 stxry scored, -1 Chronos scored, 0 nobody
        self.start = (0, 0)

    def reset(self):
        obs, info = self.env.reset(return_info=True)
        self.chronos.reset()
        if self.mgr.current is not None or self.rng.random() >= self.chronos_frac:
            self.me = None
            return np.asarray(obs, dtype=np.float32)
        self.me = int(self.rng.integers(2))
        self.start = (info["state"].blue_score, info["state"].orange_score)
        self._obs = obs
        return np.asarray([obs[self.me]], dtype=np.float32)

    def step(self, actions):
        actions = np.asarray(actions).reshape(-1)
        if self.me is None:
            obs, rew, done, info = self.env.step(actions)
            return np.asarray(obs, dtype=np.float32), list(rew), done, info
        me, other = self.me, 1 - self.me
        both = np.zeros(2)
        both[me] = actions[0]
        both[other] = self.chronos.act(other)
        obs, rew, done, info = self.env.step(both)
        state = info["state"]
        self.total["steps"] += 1
        self.total["touches"] += int(state.players[me].ball_touched)
        self.total["chronos_touches"] += int(state.players[other].ball_touched)
        if done:
            self._record(state)
        return np.asarray([obs[me]], dtype=np.float32), [float(rew[me])], done, info

    def _record(self, state):
        new = (state.blue_score - self.start[0], state.orange_score - self.start[1])
        mine, theirs = new[self.me] > 0, new[1 - self.me] > 0
        self.total["games"] += 1
        self.total["scored"] += int(mine)
        self.total["conceded"] += int(theirs)
        kind = "kickoff" if self.mgr.ctx.get("kickoff_start") else "open"
        self.total[kind + "_games"] += 1
        self.total[kind + "_scored"] += int(mine)
        self.total[kind + "_conceded"] += int(theirs)
        self.recent.append(int(mine) - int(theirs))
        if self.log_dir and self.total["games"] % 10 == 0:
            try:
                os.makedirs(self.log_dir, exist_ok=True)
                data = dict(self.total, recent_scored=sum(r > 0 for r in self.recent),
                            recent_conceded=sum(r < 0 for r in self.recent), recent_games=len(self.recent))
                with open(os.path.join(self.log_dir, "worker_%d.json" % os.getpid()), "w") as f:
                    json.dump(data, f)
            except OSError:
                pass

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()
