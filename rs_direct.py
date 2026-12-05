import RocketSim as rsim
print([n for n in dir(rsim) if not n.startswith('_')])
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
run((3980,0,500),(0,0,0))
run((0,0,500),(0,0,0))
run((3000,4000,500),(2500,2500,0))
