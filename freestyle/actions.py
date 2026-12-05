"""Lookup-table action parser (90 discrete actions)."""
import numpy as np
import gym.spaces
from rlgym_sim.utils.action_parsers import ActionParser
from rlgym_sim.utils.gamestates import GameState


def make_lookup_table() -> np.ndarray:
    actions = []
    # Ground: throttle, steer, pitch, yaw, roll, jump, boost, handbrake
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    # Air
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:  # only pitch/roll on dodges
                            continue
                        if pitch == roll == jump == 0:  # duplicate of ground actions
                            continue
                        handbrake = int(jump == 1 and (pitch != 0 or yaw != 0 or roll != 0))
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.array(actions, dtype=np.float32)


class LookupAction(ActionParser):
    def __init__(self):
        super().__init__()
        self._table = make_lookup_table()

    def get_action_space(self) -> gym.spaces.Space:
        return gym.spaces.Discrete(len(self._table))

    def parse_actions(self, actions, state: GameState) -> np.ndarray:
        actions = np.asarray(actions)
        if actions.ndim > 1:
            actions = actions.reshape(-1)
        return self._table[actions.astype(int)]
