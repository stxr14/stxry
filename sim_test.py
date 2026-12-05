import rlgym_sim, time
env = rlgym_sim.make(tick_skip=8, team_size=1, spawn_opponents=True)
obs = env.reset()
t=time.time(); n=0
for _ in range(3000):
    a=[env.action_space.sample() for _ in range(2)]
    obs,r,d,i = env.step(a); n+=1
    if d: env.reset()
print("steps/s", n/(time.time()-t))
