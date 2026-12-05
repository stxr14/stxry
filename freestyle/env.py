import os

import RocketSim as rsim
import rlgym_sim
from rlgym_sim.utils.terminal_conditions.common_conditions import GoalScoredCondition, TimeoutCondition, NoTouchTimeoutCondition
from rlgym_sim.utils.state_setters import RandomState

from .actions import LookupAction
from .obs import PredictiveObs
from .rewards import basics_reward
from .drills import DrillManager, DrillSetter, DrillTerminal, DrillReward
from .play_rewards import FreestylePlay
from rlgym_sim.utils.reward_functions import CombinedReward

TICK_SKIP = 8
STEPS_PER_SEC = 120 // TICK_SKIP


def build_env(stage: str = None, manager_out: list = None):
    """Environment factory. Must be a module-level function so worker processes can import it.
    The stage comes from the FREESTYLE_STAGE environment variable when not given."""
    stage = stage or os.environ.get("FREESTYLE_STAGE", "basics")
    if stage == "basics":
        reward = basics_reward()
        setter = RandomState(ball_rand_speed=True, cars_rand_speed=True, cars_on_ground=False)
        terminals = [GoalScoredCondition(), TimeoutCondition(STEPS_PER_SEC * 60),
                     NoTouchTimeoutCondition(STEPS_PER_SEC * 15)]
    elif stage == "mixed":
        mgr = DrillManager(p_play=float(os.environ.get("FREESTYLE_P_PLAY", "0.3")),
                           log_dir=os.path.join("logs", "drills"),
                           start_level=float(os.environ.get("FREESTYLE_START_LEVEL", "0.0")))
        if manager_out is not None:
            manager_out.append(mgr)
        play = basics_reward()
        if os.environ.get("FREESTYLE_PLAY_BONUS", "1") == "1":
            play = CombinedReward((play, FreestylePlay(mgr)), (1.0, 1.0))
        reward = DrillReward(mgr, play)
        setter = DrillSetter(mgr)
        terminals = [DrillTerminal(mgr), TimeoutCondition(STEPS_PER_SEC * 60),
                     NoTouchTimeoutCondition(STEPS_PER_SEC * 20)]
    else:
        raise ValueError(f"unknown stage {stage}")
    env = rlgym_sim.make(tick_skip=TICK_SKIP, team_size=1, spawn_opponents=True,
                          terminal_conditions=terminals, reward_fn=reward,
                          obs_builder=PredictiveObs(), action_parser=LookupAction(),
                          state_setter=setter)
    if stage == "mixed":
        _fresh_jump_state(env, mgr)
    return env


def _fresh_jump_state(env, mgr):
    """The simulator keeps most of a car's state from the previous episode: demoed (the car then sits out the next one),
    powerslide, flip and contact flags. Give every episode a clean car, keeping only what the drill placed, with jump and
    flip available, or both used up when the drill asks for it (flip reset)."""
    game = env._game
    original = game.reset

    def reset(state_vals):
        original(state_vals)
        for car in game.cars:
            used = bool(mgr.ctx.get("flip_used")) and int(car.team) == 0
            placed, cs = car.get_state(), rsim.CarState()
            cs.pos, cs.vel, cs.ang_vel = placed.pos, placed.vel, placed.ang_vel
            cs.rot_mat, cs.boost = placed.rot_mat, placed.boost
            cs.is_on_ground = bool(placed.pos.z < 20 or abs(placed.pos.x) > 4070)    # floor, or placed on a side wall
            cs.has_jumped = used
            cs.air_time_since_jump = 3.0 if used else 0.0
            car.set_state(cs)
        return game._build_gamestate()

    game.reset = reset
