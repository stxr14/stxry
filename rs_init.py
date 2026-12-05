import RocketSim as rsim
print(rsim.init.__doc__)
print(rsim.Arena.__doc__)
try:
    rsim.init("collision_meshes")
    print("init ok")
except Exception as e:
    print("init err", e)
a = rsim.Arena(rsim.GameMode.SOCCAR)
def run(pos, vel, ticks=240):
    bs = rsim.BallState(); bs.pos = rsim.Vec(*pos); bs.vel = rsim.Vec(*vel); a.ball.set_state(bs)
    mx=[-1e9]*3; mn=[1e9]*3
    for _ in range(ticks):
        a.step(1)
        p=a.ball.get_state().pos
        for i,v in enumerate((p.x,p.y,p.z)): mx[i]=max(mx[i],v); mn[i]=min(mn[i],v)
    print(pos, vel, "min", [round(v) for v in mn], "max", [round(v) for v in mx])
run((2000,4000,500),(0,3000,0))
run((3000,4000,500),(2500,2500,0))
