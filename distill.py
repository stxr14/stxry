"""Copy Chronos's play into stxry's own network (supervised, before PPO training carries on).

    .venv\\Scripts\\python.exe distill.py                 # copy; student saved to checkpoints/keep/distill
    (add --more to carry on copying from the saved student)
    .venv\\Scripts\\python.exe distill.py --export BASE   # make a training checkpoint from it (BASE = checkpoint folder)

Worker processes play in the simulator and ask Chronos (the teacher) what it would do with both cars. At first Chronos
drives; later stxry's network (the student) mostly drives, so it also learns what to do after its own mistakes. The main
process trains the student on the GPU to give the same action probabilities. Ask Chronos's author before sharing a
bot made this way.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from multiprocessing import shared_memory

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "checkpoints", "keep", "distill")
OBS_DIM, N_ACT = 143, 90
LAYERS = (1024, 1024, 512, 512)
SHAPES = [(o, i) for i, o in zip((OBS_DIM,) + LAYERS, LAYERS + (N_ACT,))]
SIZE = sum(o * i + o for o, i in SHAPES)
CHUNK = 4096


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
    """x: (cars, OBS_DIM) -> logits (cars, N_ACT), numpy."""
    for n, (w, b) in enumerate(layers):
        x = x.dot(w.T)
        x += b
        if n < len(layers) - 1:
            np.maximum(x, 0, out=x)
    return x


def worker(index, shm_name, student_share, queue, stop):
    os.chdir(ROOT)
    import torch
    from freestyle.env import build_env
    from freestyle.chronos_opponent import SimChronos, TABLE
    torch.set_num_threads(1)
    os.environ["FREESTYLE_P_PLAY"] = "0.8"          # 80% normal games, 20% drill starts
    holder = []
    env = build_env("mixed", manager_out=holder)
    mgr = holder[0]
    mgr.log_dir = None                              # keep the training drill statistics clean
    teacher = SimChronos(env._game, deterministic=False)
    shm = shared_memory.SharedMemory(name=shm_name)
    student = views(shm.buf)
    rng = np.random.default_rng()
    obs_chunk = np.empty((CHUNK, OBS_DIM), dtype=np.float32)
    p_chunk = np.empty((CHUNK, N_ACT), dtype=np.float32)
    n = 0
    while not stop.is_set():
        for name in mgr.levels:
            mgr.levels[name] = float(rng.random()) * 0.6
        obs = env.reset()
        teacher.reset()
        driven = [rng.random() < student_share.value for _ in range(2)]      # which cars the student drives
        done = False
        while not done and not stop.is_set():
            x = np.asarray(obs, dtype=np.float32)
            target = [teacher.probs(i) for i in range(2)]
            logits = forward(student, x) if any(driven) else None
            actions = np.empty(2, dtype=np.int64)
            for i in range(2):
                if driven[i]:
                    p = np.exp(logits[i] - logits[i].max()).astype(np.float64)
                else:
                    p = target[i].astype(np.float64)
                c = np.cumsum(p)
                actions[i] = min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), N_ACT - 1)
                teacher.prev[i] = TABLE[actions[i]]
                obs_chunk[n], p_chunk[n] = x[i], target[i]
                n += 1
                if n == CHUNK:
                    queue.put((obs_chunk.copy(), p_chunk.astype(np.float16)))
                    n = 0
            obs, _, done, _ = env.step(actions)


def run(a):
    import torch
    from rlgym_ppo.ppo.discrete_policy import DiscreteFF
    from freestyle.chronos_opponent import SharedNet
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    SharedNet.build_cache()
    torch.manual_seed(0)
    device = "cuda"
    policy = DiscreteFF(OBS_DIM, N_ACT, LAYERS, device)
    body = policy.model[:-1]                       # everything but the softmax
    linears = [m for m in body if isinstance(m, torch.nn.Linear)]
    if a.more:
        policy.load_state_dict(torch.load(os.path.join(OUT, "PPO_POLICY.pt"), map_location=device))
    opt = torch.optim.Adam(body.parameters(), lr=a.lr)

    shm = shared_memory.SharedMemory(create=True, size=SIZE * 4)
    shared = views(shm.buf)

    def publish():
        for (w, b), layer in zip(shared, linears):
            w[:] = layer.weight.detach().cpu().numpy()
            b[:] = layer.bias.detach().cpu().numpy()

    def save():
        torch.save(policy.state_dict(), os.path.join(OUT, "PPO_POLICY.tmp"))
        os.replace(os.path.join(OUT, "PPO_POLICY.tmp"), os.path.join(OUT, "PPO_POLICY.pt"))

    publish()
    student_share = mp.Value("d", 0.9 if a.more else 0.0)
    queue, stop = mp.Queue(maxsize=64), mp.Event()
    procs = [mp.Process(target=worker, args=(i, shm.name, student_share, queue, stop), daemon=True) for i in range(a.procs)]
    for p in procs:
        p.start()

    obs_buf = torch.empty((a.buffer, OBS_DIM), dtype=torch.float32, device=device)
    p_buf = torch.empty((a.buffer, N_ACT), dtype=torch.float16, device=device)
    pos = filled = total = 0
    credit = 0.0
    stats = []                                     # (agreement, KL) on fresh data the student has not trained on
    started = last_log = last_pub = last_save = time.time()
    last_total = 0
    try:
        while total < a.samples and time.time() - started < a.hours * 3600:
            obs_np, p_np = queue.get(timeout=300)
            o = torch.from_numpy(obs_np).to(device)
            t = torch.from_numpy(p_np).to(device).float()
            with torch.no_grad():
                logp = torch.log_softmax(body(o), -1)
                agree = (logp.argmax(-1) == t.argmax(-1)).float().mean()
                kl = (torch.xlogy(t, t) - t * logp).sum(-1).mean()
                stats.append(torch.stack([agree, kl]))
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
            # Chronos drives alone at first; the student's share then rises to 90%
            student_share.value = 0.9 if a.more else 0.9 * min(1.0, max(0.0, (total - a.samples * 0.05) / (a.samples * 0.25)))
            frac = total / a.samples
            frac = max(frac, (time.time() - started) / (a.hours * 3600))
            for g in opt.param_groups:
                g["lr"] = a.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, frac))))
            now = time.time()
            if now - last_pub > 20:
                publish()
                last_pub = now
            if now - last_log > 60:
                agree, kl = torch.stack(stats).mean(0).tolist()
                print("%5.1f min  %6.1fM samples  %6.0f/s  student drives %2.0f%%  same top action %4.1f%%  KL %.3f" % (
                    (now - started) / 60, total / 1e6, (total - last_total) / (now - last_log),
                    100 * student_share.value, 100 * agree, kl), flush=True)
                stats, last_log, last_total = [], now, total
            if now - last_save > 300:
                save()
                last_save = now
        save()
        print("done: %.1fM samples in %.0f min -> %s" % (total / 1e6, (time.time() - started) / 60, OUT), flush=True)
    finally:
        stop.set()
        end = time.time() + 20
        while any(p.is_alive() for p in procs) and time.time() < end:
            try:
                queue.get(timeout=0.2)
            except Exception:
                pass
        for p in procs:
            if p.is_alive():
                p.terminate()
        shm.close()
        shm.unlink()


def export(base):
    """A checkpoint that train.py can resume: the copied policy with a fresh optimizer, value net taken from BASE."""
    import torch
    from rlgym_ppo.ppo.discrete_policy import DiscreteFF
    book = json.load(open(os.path.join(base, "BOOK_KEEPING_VARS.json")))
    step = book["cumulative_timesteps"] + 1
    folder = os.path.join(ROOT, "checkpoints", "mixed", str(step))
    shutil.copytree(base, folder)
    policy = DiscreteFF(OBS_DIM, N_ACT, LAYERS, "cpu")
    policy.load_state_dict(torch.load(os.path.join(OUT, "PPO_POLICY.pt"), map_location="cpu"))
    torch.save(policy.state_dict(), os.path.join(folder, "PPO_POLICY.pt"))
    torch.save(torch.optim.Adam(policy.parameters(), lr=5e-5).state_dict(), os.path.join(folder, "PPO_POLICY_OPTIMIZER.pt"))
    book["cumulative_timesteps"] = step
    json.dump(book, open(os.path.join(folder, "BOOK_KEEPING_VARS.json"), "w"), indent=4)
    print(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--samples", type=int, default=150_000_000)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--buffer", type=int, default=6_000_000)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--reuse", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--more", action="store_true")
    p.add_argument("--export", default=None)
    args = p.parse_args()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"                      # inherited by the workers
    export(args.export) if args.export else run(args)
