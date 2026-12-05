import numpy as np, rlgym_sim
from rlgym_sim.utils.state_setters import StateSetter
from rlgym_sim.utils.terminal_conditions.common_conditions import TimeoutCondition
from freestyle.actions import LookupAction
from freestyle.obs import PredictiveObs
class S(StateSetter):
    cfg=None
    def reset(self, sw):
        pos, vel = S.cfg
        sw.ball.set_pos(*pos); sw.ball.set_lin_vel(*vel); sw.ball.set_ang_vel(0,0,0)
        sw.cars[0].set_pos(0,-4000,17); sw.cars[1].set_pos(500,-4000,17)
env = rlgym_sim.make(tick_skip=8, team_size=1, spawn_opponents=True, terminal_conditions=[TimeoutCondition(100000)],
    obs_builder=PredictiveObs(), action_parser=LookupAction(), state_setter=S())
def shoot(label, pos, vel, steps=45):
    S.cfg=(pos,vel); env.reset(); mx=np.array(pos,dtype=float); mn=mx.copy()
    for _ in range(steps):
        env.step([0,0]); b=env._prev_state.ball.position; mx=np.maximum(mx,b); mn=np.minimum(mn,b)
    print(f"{label:28s} min {np.round(mn)} max {np.round(mx)}")
shoot("backboard x=2000 -> +y", (2000,4000,500),(0,3000,0))
shoot("backboard x=-2000 -> +y", (-2000,4000,500),(0,3000,0))
shoot("own backboard x=2000 -> -y", (2000,-4000,500),(0,-3000,0))
shoot("right wall -> +x", (3000,0,500),(3000,0,0))
shoot("left wall -> -x", (-3000,0,500),(-3000,0,0))
shoot("ceiling -> +z", (0,0,1500),(0,0,3000))
shoot("floor -> -z", (0,0,300),(0,0,-3000))
shoot("corner diag", (3000,4000,500),(2500,2500,0))
shoot("goal mouth center", (0,4000,300),(0,3000,0))
print("--- scan back wall (z=500 and z=1500)")
for z in (500,1500):
    row=[]
    for x in range(-3500,3501,500):
        S.cfg=((x,4000,z),(0,3000,0)); env.reset(); mx=0
        for _ in range(30):
            env.step([0,0]); mx=max(mx, env._prev_state.ball.position[1])
        row.append((x, round(mx)))
    print("z",z,row)
print("--- ramp test: ball dropped at x=3980 near side wall (ramp should hold it above z=93)")
for x in (3980, 3800, 2000):
    S.cfg=((x,0,500),(0,0,0)); env.reset()
    for _ in range(60): env.step([0,0])
    print(x, np.round(env._prev_state.ball.position))
print("--- goal back net: ball into goal center at high speed, how deep?")
S.cfg=((0,4000,300),(0,2500,0)); env.reset()
ys=[]
for _ in range(30):
    env.step([0,0]); ys.append(round(float(env._prev_state.ball.position[1])))
print(ys)
