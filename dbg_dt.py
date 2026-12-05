import numpy as np
from freestyle.env import build_env
h=[]; env=build_env("mixed", manager_out=h); m=h[0]; m.force("double_touch", level=0.5)
for ep in range(8):
    env.reset(); done=False; t=0
    while not done:
        obs,r,done,info=env.step([env.action_space.sample() for _ in range(2)]); t+=1
    st=info["state"]
    print("t",t,"ball",np.round(st.ball.position),"scores",st.blue_score,st.orange_score,"ctx",{k:v for k,v in m.ctx.items() if k not in("blue0","orange0")}, "hist", list(m.hist["double_touch"])[-1])
