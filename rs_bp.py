import RocketSim as rsim
for cb in (True, False):
    cfg = rsim.ArenaConfig(); cfg.use_custom_broadphase = cb
    print("custom_broadphase", cb, "max_aabb_len", cfg.max_aabb_len, "min", cfg.min_pos, "max", cfg.max_pos)
    a = rsim.Arena(rsim.GameMode.SOCCAR, config=cfg)
    def run(pos, vel, ticks=240):
        bs = rsim.BallState(); bs.pos = rsim.Vec(*pos); bs.vel = rsim.Vec(*vel); a.ball.set_state(bs)
        mx=[-1e9]*3
        for _ in range(ticks):
            a.step(1); p=a.ball.get_state().pos
            for i,v in enumerate((p.x,p.y,p.z)): mx[i]=max(mx[i],v)
        print("  ",pos, vel, "max", [round(v) for v in mx])
    run((2000,4000,500),(0,3000,0)); run((3000,4000,500),(2500,2500,0))
