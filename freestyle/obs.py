"""Advanced observation + ballistic ball-path prediction (needed for precise setups)."""
import numpy as np
from rlgym_sim.utils import common_values
from rlgym_sim.utils.gamestates import PlayerData, GameState
from rlgym_sim.utils.obs_builders import AdvancedObs

GRAVITY = -650.0
BALL_R = 92.75
X_WALL, Y_WALL, Z_CEIL = 4096.0, 5120.0, 2044.0
BOUNCE = 0.6
HORIZONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)  # seconds
DT = 0.05
_SNAP = {int(round(h / DT)): i for i, h in enumerate(HORIZONS)}
_NSTEPS = int(round(HORIZONS[-1] / DT))
_LIM = np.array([X_WALL - BALL_R, Y_WALL - BALL_R])


def predict_ball(pos, vel):
    """One cheap ballistic pass with floor / wall / ceiling bounces (goal mouths ignored).
    Returns (len(HORIZONS), 3) array of future ball positions. Pure-python floats (faster than tiny numpy ops)."""
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
    lx, ly = float(_LIM[0]), float(_LIM[1])
    zmax = Z_CEIL - BALL_R
    out = np.empty((len(HORIZONS), 3))
    for k in range(1, _NSTEPS + 1):
        vz += GRAVITY * DT
        px += vx * DT
        py += vy * DT
        pz += vz * DT
        if px > lx:
            px, vx = lx, vx * -BOUNCE
        elif px < -lx:
            px, vx = -lx, vx * -BOUNCE
        if py > ly:
            py, vy = ly, vy * -BOUNCE
        elif py < -ly:
            py, vy = -ly, vy * -BOUNCE
        if pz < BALL_R:
            pz, vz = BALL_R, vz * -BOUNCE
        elif pz > zmax:
            pz, vz = zmax, vz * -BOUNCE
        i = _SNAP.get(k)
        if i is not None:
            out[i, 0], out[i, 1], out[i, 2] = px, py, pz
    return out


class PredictiveObs(AdvancedObs):
    def __init__(self):
        super().__init__()
        self._cache_state = None
        self._cache_future = None

    def _future(self, state: GameState):
        if self._cache_state is not state:
            self._cache_future = predict_ball(state.ball.position, state.ball.linear_velocity)
            self._cache_state = state
        return self._cache_future

    def build_obs(self, player: PlayerData, state: GameState, previous_action: np.ndarray):
        base = super().build_obs(player, state, previous_action)
        fut = self._future(state)
        if player.team_num == common_values.ORANGE_TEAM:
            fut = fut * np.array([-1.0, -1.0, 1.0])  # inverted frame for orange
            car = player.inverted_car_data
        else:
            car = player.car_data
        rel = (fut - car.position) / self.POS_STD
        return np.concatenate([base, (fut / self.POS_STD).reshape(-1), rel.reshape(-1)])
