import numpy as np, rlgym_sim
from rlgym_sim.utils.state_setters import StateSetter
from rlgym_sim.utils.terminal_conditions.common_conditions import TimeoutCondition
from freestyle.actions import LookupAction
from freestyle.obs import PredictiveObs
class S(StateSetter):
    cfg=None
    def reset(self, sw):
        pitch,yaw,roll,pos = S.cfg
        c = sw.cars[0]; c.set_pos(*pos); c.set_rot(pitch,yaw,roll); c.set_lin_vel(0,0,0); c.set_ang_vel(0,0,0)
        sw.ball.set_pos(0,0,3000); sw.ball.set_lin_vel(0,0,0)
        sw.cars[1].set_pos(0,4500,17); sw.cars[1].set_rot(0,-1.57,0)
env = rlgym_sim.make(tick_skip=1, team_size=1, spawn_opponents=True, terminal_conditions=[TimeoutCondition(100000)],
    obs_builder=PredictiveObs(), action_parser=LookupAction(), state_setter=S())
def probe(label, cfg):
    S.cfg=cfg; env.reset()
    st = env.step([0,0])[0]  # obs
    gs = env._prev_state
    p = gs.players[0].car_data
    print(label, "fwd", np.round(p.forward(),2), "up", np.round(p.up(),2), "right", np.round(p.right(),2))
probe("flat yaw0", (0,0,0,(0,0,17)))
probe("yaw pi/2", (0,np.pi/2,0,(0,0,17)))
probe("pitch+0.5", (0.5,0,0,(0,0,500)))
probe("roll+pi/2 yaw pi/2 (right wall?)", (0,np.pi/2,np.pi/2,(4000,0,500)))
probe("roll-pi/2 yaw pi/2", (0,np.pi/2,-np.pi/2,(4000,0,500)))
probe("roll pi (ceiling)", (0,np.pi/2,np.pi,(0,0,1990)))
