"""Reward functions. Stage 1 'basics' now; one module per mechanic is added with the drills."""
import numpy as np
from rlgym_sim.utils import RewardFunction, common_values
from rlgym_sim.utils.gamestates import GameState, PlayerData
from rlgym_sim.utils.reward_functions import CombinedReward
from rlgym_sim.utils.reward_functions.common_rewards import EventReward
from rlgym_sim.utils.common_values import (BLUE_TEAM, ORANGE_GOAL_BACK, BLUE_GOAL_BACK,
                                           BALL_MAX_SPEED, CAR_MAX_SPEED)


class SpeedToBall(RewardFunction):
    """Reward driving toward the ball (potential-style, capped)."""
    def reset(self, initial_state): pass

    def get_reward(self, player, state, previous_action):
        to_ball = state.ball.position - player.car_data.position
        d = np.linalg.norm(to_ball)
        if d < 1:
            return 0.0
        return float(np.dot(player.car_data.linear_velocity, to_ball / d) / CAR_MAX_SPEED)


class FaceBall(RewardFunction):
    def reset(self, initial_state): pass

    def get_reward(self, player, state, previous_action):
        to_ball = state.ball.position - player.car_data.position
        d = np.linalg.norm(to_ball)
        if d < 1:
            return 0.0
        return float(np.dot(player.car_data.forward(), to_ball / d))


class BallToGoalSpeed(RewardFunction):
    def reset(self, initial_state): pass

    def get_reward(self, player, state, previous_action):
        goal = np.array(ORANGE_GOAL_BACK if player.team_num == BLUE_TEAM else BLUE_GOAL_BACK)
        to_goal = goal - state.ball.position
        d = np.linalg.norm(to_goal)
        return float(np.dot(state.ball.linear_velocity, to_goal / d) / BALL_MAX_SPEED)


class Touch(RewardFunction):
    """Reward HITTING the ball (not riding it): paid in proportion to how much the touch changed the ball's velocity,
    scaled up for aerial touches. Carrying the ball (touching every step, ball velocity barely changing) pays ~nothing -
    the old per-step touch reward made the bot dribble in circles forever."""
    def __init__(self, aerial_bonus=1.0):
        super().__init__()
        self.aerial_bonus = aerial_bonus
        self.prev_vel = {}

    def reset(self, initial_state):
        self.prev_vel = {}

    def get_reward(self, player, state, previous_action):
        v = np.array(state.ball.linear_velocity, dtype=np.float64)
        pv = self.prev_vel.get(player.car_id)
        self.prev_vel[player.car_id] = v
        if not player.ball_touched or pv is None:
            return 0.0
        impulse = float(np.clip((np.linalg.norm(v - pv) - 150.0) / 1200.0, 0.0, 1.0))
        h = max(0.0, state.ball.position[2] - 150.0) / 1800.0
        return impulse * (1.0 + self.aerial_bonus * min(h, 1.0))


class SaveBoost(RewardFunction):
    def reset(self, initial_state): pass

    def get_reward(self, player, state, previous_action):
        return float(np.sqrt(player.boost_amount))


class AirTime(RewardFunction):
    """Small reward for being airborne near the ball (encourages aerial attempts), capped."""
    def reset(self, initial_state): pass

    def get_reward(self, player, state, previous_action):
        if player.on_ground:
            return 0.0
        d = np.linalg.norm(state.ball.position - player.car_data.position)
        return float(np.exp(-d / 1500.0))


def basics_reward():
    goal = EventReward(team_goal=1.0, concede=-1.0, demo=0.05)
    fns = [goal, SpeedToBall(), FaceBall(), BallToGoalSpeed(), Touch(), SaveBoost(), AirTime()]
    weights = [10.0, 0.05, 0.01, 0.1, 0.5, 0.01, 0.01]
    return CombinedReward(tuple(fns), tuple(weights))
