import RocketSim as rsim
a = rsim.Arena(rsim.GameMode.SOCCAR)
def drop(pos, vel=(0,0,-50), ticks=360):
    bs = rsim.BallState(); bs.pos = rsim.Vec(*pos); bs.vel = rsim.Vec(*vel); a.ball.set_state(bs)
    for _ in range(ticks): a.step(1)
    p=a.ball.get_state().pos; print(pos, "->", round(p.x), round(p.y), round(p.z))
for x in (0, 2000, 3600, 3800, 3950, 4000):
    drop((x,0,600))
print("corner / goal-floor drops")
drop((3600,4600,600)); drop((0,5500,600)); drop((0,4800,600))
print("ball fired at corner from field")
drop((3300,4300,200),(1500,1500,0),ticks=120)
