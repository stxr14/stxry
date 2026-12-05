"""Merge the match network and the freestyle network into ONE network (V1.2).

    .venv\\Scripts\\python.exe merge.py                  # learn both; saved to checkpoints/keep/merged_distill
    .venv\\Scripts\\python.exe merge.py --export         # make the training checkpoint checkpoints/merged/<steps>

--more carries on from the saved student; --more --focus does so on equal thirds of normal play, match takeovers (the
moments a match hands over to freestyling, which are rare) and freestyle drills.

Weights of two networks cannot be added together, so the one network starts as the match network (143 inputs, plus the
freestyle inputs with zero weights: identical play) and is then taught, from both teachers, what each of them does:
 - freestyle inputs zero (normal play): what the match network does
 - freestyle inputs set (the switch in a match, or a freestyle drill): what the freestyle network does
Worker processes play in the simulator; the GPU trains the one network. Sources: checkpoints/keep/merge_sources.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "checkpoints" / "keep" / "merge_sources"
MATCH = SOURCES / "match_3778121503"
FREESTYLE = SOURCES / "freestyle_57001637"
OUT = ROOT / "checkpoints" / "keep" / "merged_distill"
BASE_DIM, N_ACT = 143, 90
OLD_AIR_DIM = 148                       # the freestyle network knows the first five of the extra inputs
DIM = BASE_DIM + 7                      # core.AIR_EXTRA
LAYERS = (1024, 1024, 512, 512)
SHAPES = [(o, i) for i, o in zip((DIM,) + LAYERS, LAYERS + (N_ACT,))]
SIZE = sum(o * i + o for o, i in SHAPES)
CHUNK = 4096


def start_weights(match_policy):
    """The match network with zero weights on the freestyle inputs: same output as before on every state."""
    import torch
    sd = torch.load(match_policy, map_location="cpu")
    old = sd["model.0.weight"]
    sd["model.0.weight"] = torch.cat([old, torch.zeros(old.shape[0], DIM - old.shape[1])], 1)
    return sd


def numpy_layers(policy_file):
    import torch
    sd = torch.load(policy_file, map_location="cpu")
    keys = sorted((k for k in sd if k.endswith("weight")), key=lambda k: int(k.split(".")[1]))
    return [(sd[k].numpy().copy(), sd[k.replace("weight", "bias")].numpy().copy()) for k in keys]


def views(buf):
    """(weight, bias) views of every layer inside the flat shared array."""
    flat = np.ndarray((SIZE,), dtype=np.float32, buffer=buf)
    out, k = [], 0
    for o, i in SHAPES:
        w = flat[k:k + o * i].reshape(o, i)
        k += o * i
        out.append((w, flat[k:k + o]))
        k += o
    return out


def forward(layers, x):
    """x: (cars, inputs) -> logits (cars, N_ACT), numpy."""
    for n, (w, b) in enumerate(layers):
        x = x.dot(w.T)
        x += b
        if n < len(layers) - 1:
            np.maximum(x, 0, out=x)
    return x


def probs(logits):
    p = np.exp(logits - logits.max()).astype(np.float64)
    return p / p.sum()


def pick(p, rng):
    c = np.cumsum(p)
    return min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), N_ACT - 1)


def sim_car(player):
    """A simulator player as the bot's CarInfo (for the match switch)."""
    import core
    c = player.car_data
    body = core.Body(c.position, c.linear_velocity, c.angular_velocity, c.forward(), c.up())
    return core.CarInfo(body, float(player.boost_amount), bool(player.on_ground), bool(player.has_flip),
                        bool(player.is_demoed))


class Feeder:
    """One worker's two simulators. Match games: both cars, with the match switch deciding whose teacher applies.
    Freestyle drills: blue only. play() runs one episode and calls emit(inputs, target_probs, is_freestyle)."""

    def __init__(self, student, student_share, rng, focus=False):
        import torch
        import core
        from freestyle.air import AIR_DRILLS, build_air_env
        from freestyle.env import build_env
        torch.set_num_threads(1)
        self.core = core
        self.student, self.share, self.rng = student, student_share, rng
        self.match_net = numpy_layers(MATCH / "PPO_POLICY.pt")
        self.free_net = numpy_layers(FREESTYLE / "PPO_POLICY.pt")
        os.environ["FREESTYLE_P_PLAY"] = "0.8"          # 80% normal games, 20% drill starts
        holder = []
        self.match_env = build_env("mixed", manager_out=holder)
        self.match_mgr = holder[0]
        self.match_mgr.log_dir = None
        holder = []
        self.air_env = build_air_env(holder, log_dir=None)
        self.air_mgr = holder[0]
        for d in self.air_mgr.drills.values():
            d.touches_first = 0                         # the old freestyle network is copied under its own rules
        self.air_names = [c.name for c in AIR_DRILLS]
        self.steps = {False: 0, True: 0}
        self.focus = focus
        self.emitted = {"normal": 0, "take": 0, "drill": 0}      # focus: keep these level
        self.in_match = False

    def _act(self, x, target, driven):
        if not driven:
            return pick(target, self.rng)
        return pick(probs(forward(self.student, x[None])[0]), self.rng)

    def play(self, emit, stop=None):
        if self.focus:      # takeovers only happen inside matches and are rare there: play matches until drills lag them
            air = self.emitted["drill"] < self.emitted["take"]
        else:
            air = self.steps[True] < self.steps[False]  # keep the two kinds of play level
        self.in_match = not air
        (self._air_episode if air else self._match_episode)(emit, stop)

    def _match_episode(self, emit, stop):
        core = self.core
        for name in self.match_mgr.levels:
            self.match_mgr.levels[name] = float(self.rng.random()) * 0.6
        obs, info = self.match_env.reset(return_info=True)
        state, done = info["state"], False
        switches = [core.FreestyleSwitch(), core.FreestyleSwitch()]
        driven = [self.rng.random() < self.share["match"] for _ in range(2)]
        while not done and not (stop and stop.is_set()):
            ball = core.Body(state.ball.position, state.ball.linear_velocity, state.ball.angular_velocity)
            cars = [sim_car(p) for p in state.players]
            actions = np.empty(2, dtype=np.int64)
            for i in range(2):
                base = np.asarray(obs[i], dtype=np.float32)
                extra = switches[i].step(cars[i], cars[1 - i], ball, i == 1)
                x = np.zeros(DIM, dtype=np.float32)
                x[:BASE_DIM] = base
                if extra is None:
                    target = probs(forward(self.match_net, base[None])[0])
                else:
                    x[BASE_DIM:] = extra
                    target = probs(forward(self.free_net, x[None, :OLD_AIR_DIM])[0])
                actions[i] = self._act(x, target, driven[i])
                kind = "normal" if extra is None else "take"
                # focused: most normal-play states are dropped, or they would swamp the takeovers
                if not (self.focus and kind == "normal" and self.emitted["normal"] > self.emitted["take"] + 500):
                    emit(x, target, extra is not None)
                    self.emitted[kind] += 1
                self.steps[extra is not None] += 1
            obs, _, done, info = self.match_env.step(actions)
            state = info["state"]

    def _air_episode(self, emit, stop):
        for name in self.air_names:
            self.air_mgr.levels[name] = float(self.rng.random()) * 0.8
        obs = self.air_env.reset()
        done = False
        driven = self.rng.random() < self.share["air"]
        while not done and not (stop and stop.is_set()):
            x = np.asarray(obs[0], dtype=np.float32)
            target = probs(forward(self.free_net, x[None, :OLD_AIR_DIM])[0])
            action = self._act(x, target, driven)
            emit(x, target, True)
            self.emitted["drill"] += 1
            self.steps[True] += 1
            obs, _, done, _ = self.air_env.step([action])


def worker(index, shm_name, share_match, share_air, focus, queue, stop):
    os.chdir(ROOT)
    shm = shared_memory.SharedMemory(name=shm_name)
    rng = np.random.default_rng()

    class Share(dict):
        def __getitem__(self, k):
            return (share_match if k == "match" else share_air).value

    feeder = Feeder(views(shm.buf), Share(), rng, focus)
    obs_chunk = np.empty((CHUNK, DIM), dtype=np.float32)
    p_chunk = np.empty((CHUNK, N_ACT), dtype=np.float32)
    kind = np.empty(CHUNK, dtype=bool)
    n = 0

    def emit(x, target, freestyle):
        nonlocal n
        obs_chunk[n], p_chunk[n], kind[n] = x, target, freestyle
        n += 1
        if n == CHUNK:
            queue.put((obs_chunk.copy(), p_chunk.astype(np.float16), kind.copy()))
            n = 0

    while not stop.is_set():
        feeder.play(emit, stop)


def run(a):
    import psutil
    import torch
    from rlgym_ppo.ppo.discrete_policy import DiscreteFF
    from freestyle.air import MatchNet
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    MatchNet.build_cache()                          # the freestyle drills' defender
    torch.manual_seed(0)
    device = "cuda"
    policy = DiscreteFF(DIM, N_ACT, LAYERS, device)
    saved = OUT / "PPO_POLICY.pt"
    policy.load_state_dict(torch.load(saved, map_location=device) if a.more
                           else start_weights(MATCH / "PPO_POLICY.pt"))
    body = policy.model[:-1]                        # everything but the softmax
    linears = [m for m in body if isinstance(m, torch.nn.Linear)]
    opt = torch.optim.Adam(body.parameters(), lr=a.lr)

    shm = shared_memory.SharedMemory(create=True, size=SIZE * 4)
    shared = views(shm.buf)

    def publish():
        for (w, b), layer in zip(shared, linears):
            w[:] = layer.weight.detach().cpu().numpy()
            b[:] = layer.bias.detach().cpu().numpy()

    def save():
        torch.save(policy.state_dict(), OUT / "PPO_POLICY.tmp")
        os.replace(OUT / "PPO_POLICY.tmp", saved)

    publish()
    # it starts as the match network, so it can drive the match games at once; the drills it still has to learn
    share_match, share_air = mp.Value("d", 0.9), mp.Value("d", 0.9 if a.more else 0.0)
    queue, stop = mp.Queue(maxsize=64), mp.Event()
    procs = [mp.Process(target=worker, args=(i, shm.name, share_match, share_air, a.focus, queue, stop), daemon=True)
             for i in range(a.procs)]
    for p in procs:
        p.start()

    obs_buf = torch.empty((a.buffer, DIM), dtype=torch.float32, device=device)
    p_buf = torch.empty((a.buffer, N_ACT), dtype=torch.float16, device=device)
    pos = filled = total = last_total = 0
    credit = 0.0
    stats = {False: [], True: []}                   # (agreement, KL) on data not trained on yet
    started = last_log = last_pub = last_save = last_care = time.time()
    me = psutil.Process()
    try:
        while total < a.samples and time.time() - started < a.hours * 3600:
            obs_np, p_np, kind_np = queue.get(timeout=600)
            o = torch.from_numpy(obs_np).to(device)
            t = torch.from_numpy(p_np).to(device).float()
            kind = torch.from_numpy(kind_np).to(device)
            with torch.no_grad():
                logp = torch.log_softmax(body(o), -1)
                agree = (logp.argmax(-1) == t.argmax(-1)).float()
                kl = (torch.xlogy(t, t) - t * logp).sum(-1)
                for k, mask in ((False, ~kind), (True, kind)):
                    if mask.any():
                        stats[k].append(torch.stack([agree[mask].mean(), kl[mask].mean()]))
            n = len(o)
            idx = (torch.arange(n, device=device) + pos) % a.buffer
            obs_buf[idx], p_buf[idx] = o, t.half()
            pos = (pos + n) % a.buffer
            filled = min(a.buffer, filled + n)
            total += n
            credit += n * a.reuse / a.batch
            while credit >= 1 and filled >= a.batch * 4:
                credit -= 1
                j = torch.randint(filled, (a.batch,), device=device)
                loss = -(p_buf[j].float() * torch.log_softmax(body(obs_buf[j]), -1)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if not a.more:                          # the drills: teacher drives first, then mostly the one network
                share_air.value = 0.9 * min(1.0, max(0.0, (total - a.samples * 0.05) / (a.samples * 0.2)))
            frac = max(total / a.samples, (time.time() - started) / (a.hours * 3600))
            for g in opt.param_groups:
                g["lr"] = a.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, frac))))
            now = time.time()
            if now - last_care > 30:                # stay out of the way while the game is open
                last_care = now
                game = any(p.info["name"] == "RocketLeague.exe" for p in psutil.process_iter(["name"]))
                want = psutil.BELOW_NORMAL_PRIORITY_CLASS if game else psutil.NORMAL_PRIORITY_CLASS
                for proc in [me] + me.children(recursive=True):
                    try:
                        proc.nice(want)
                    except psutil.Error:
                        pass
            if now - last_pub > 20:
                publish()
                last_pub = now
            if now - last_log > 60:
                line = []
                for k, name in ((False, "match"), (True, "freestyle")):
                    if stats[k]:
                        ag, d = torch.stack(stats[k]).mean(0).tolist()
                        line.append("%s same top action %4.1f%% KL %.3f" % (name, 100 * ag, d))
                print("%5.1f min %6.1fM samples %6.0f/s drills driven %2.0f%% | %s" % (
                    (now - started) / 60, total / 1e6, (total - last_total) / (now - last_log),
                    100 * share_air.value, " | ".join(line)), flush=True)
                stats, last_log, last_total = {False: [], True: []}, now, total
            if now - last_save > 300:
                save()
                last_save = now
        save()
        print("done: %.1fM samples in %.0f min -> %s" % (total / 1e6, (time.time() - started) / 60, OUT), flush=True)
    finally:
        stop.set()
        end = time.time() + 30
        while any(p.is_alive() for p in procs) and time.time() < end:
            try:
                queue.get(timeout=0.2)
            except Exception:                       # noqa: BLE001
                pass
        for p in procs:
            if p.is_alive():
                p.terminate()
        shm.close()
        shm.unlink()


def export():
    """checkpoints/merged/<match steps + freestyle steps>, which train.py --stage merged resumes: the one network, a critic
    that starts as the match critic, fresh optimizers and fresh reward statistics."""
    import torch
    from rlgym_ppo.ppo.discrete_policy import DiscreteFF
    from rlgym_ppo.ppo.value_estimator import ValueEstimator
    from rlgym_ppo.util import WelfordRunningStat
    match = json.load(open(MATCH / "BOOK_KEEPING_VARS.json"))
    free = json.load(open(FREESTYLE / "BOOK_KEEPING_VARS.json"))
    steps = match["cumulative_timesteps"] + free["cumulative_timesteps"]
    folder = ROOT / "checkpoints" / "merged" / str(steps)
    folder.mkdir(parents=True)
    policy = DiscreteFF(DIM, N_ACT, LAYERS, "cpu")
    policy.load_state_dict(torch.load(OUT / "PPO_POLICY.pt", map_location="cpu"))
    value = ValueEstimator(DIM, LAYERS, "cpu")
    value.load_state_dict(start_weights(MATCH / "PPO_VALUE_NET.pt"))
    torch.save(policy.state_dict(), folder / "PPO_POLICY.pt")
    torch.save(value.state_dict(), folder / "PPO_VALUE_NET.pt")
    torch.save(torch.optim.Adam(policy.parameters(), lr=2e-5).state_dict(), folder / "PPO_POLICY_OPTIMIZER.pt")
    torch.save(torch.optim.Adam(value.parameters(), lr=2e-4).state_dict(), folder / "PPO_VALUE_NET_OPTIMIZER.pt")
    book = {"cumulative_timesteps": steps, "cumulative_model_updates": 0, "policy_average_reward": 0.0, "epoch": 0,
            "ts_since_last_save": 0, "reward_running_stats": WelfordRunningStat(1).to_json()}
    with open(folder / "BOOK_KEEPING_VARS.json", "w") as f:
        json.dump(book, f, indent=4)
    print(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--samples", type=int, default=120_000_000)
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--buffer", type=int, default=6_000_000)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--reuse", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--more", action="store_true")
    p.add_argument("--focus", action="store_true")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"                      # inherited by the workers
    export() if args.export else run(args)
