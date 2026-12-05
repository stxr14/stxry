import time, numpy as np
from freestyle.actions import make_lookup_table
from freestyle.env import build_env
print("actions", len(make_lookup_table()))
env = build_env("basics")
obs = env.reset()
print("obs", np.array(obs).shape, "action space", env.action_space)
t=time.time(); n=0; tot=0
for _ in range(3000):
    acts = [env.action_space.sample() for _ in range(2)]
    obs,r,d,i = env.step(acts); n+=1; tot+=np.sum(r)
    if d: env.reset()
print("steps/s", round(n/(time.time()-t)), "reward sum", round(float(tot),2))
