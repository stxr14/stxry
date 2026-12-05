"""Teach the bot from recorded human gameplay (behaviour cloning).

    .venv\\Scripts\\python.exe train_bc.py [--epochs 40]

Reads data\\human\\session_*.npz, writes bot\\human_policy.pt (same format as the RL checkpoints, so bot/bot.py can load it).
Marked mechanics (numpad keys while recording) and kickoffs are weighted higher; segments you marked 'ignore' are skipped.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

import bc_lib

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--out", default="bot/human_policy.pt")
a = p.parse_args()

obs, act, w, sess = bc_lib.load_all()
N = len(act)
print("samples: %d (%.1f min of play)   weighted mechanics/kickoff samples: %d" % (N, N / 15 / 60, int((w > 1).sum())))
tab = bc_lib.TABLE
print("how the human plays: boost held %.0f%% | jump presses %.1f%% | handbrake %.0f%% | throttle>0 %.0f%%" % (
    100 * tab[act, 6].mean(), 100 * tab[act, 5].mean(), 100 * tab[act, 7].mean(), 100 * (tab[act, 0] > 0).mean()))

# validation = the last 10% of the recording (time-ordered), so it measures play the net has not seen
cut = int(N * 0.9)
dev = "cuda" if torch.cuda.is_available() else "cpu"
X = torch.tensor(obs, device=dev)
Y = torch.tensor(act, device=dev)
Wt = torch.tensor(w, device=dev)
sizes = (1024, 1024, 512, 512) if N > 300_000 else (512, 512, 512, 512)
layers, prev = [], obs.shape[1]
for s in sizes:
    layers += [nn.Linear(prev, s), nn.ReLU(), nn.Dropout(0.1)]
    prev = s
lin_out = nn.Linear(prev, 90)
net = nn.Sequential(*layers, lin_out).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
steps_per_epoch = max(1, cut // 2048)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.epochs * steps_per_epoch)
ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)

best, best_state = 1e9, None
t0 = time.time()
for ep in range(a.epochs):
    net.train()
    perm = torch.randperm(cut, device=dev)
    for i in range(steps_per_epoch):
        idx = perm[i * 2048:(i + 1) * 2048]
        loss = (ce(net(X[idx]), Y[idx]) * Wt[idx]).sum() / Wt[idx].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        lv = net(X[cut:])
        vloss = float(ce(lv, Y[cut:]).mean())
        top1 = float((lv.argmax(1) == Y[cut:]).float().mean())
        pred, true = tab[lv.argmax(1).cpu().numpy()], tab[act[cut:]]
        jump_acc = float((pred[:, 5] == true[:, 5]).mean())
        boost_acc = float((pred[:, 6] == true[:, 6]).mean())
        steer_acc = float((pred[:, 1] == true[:, 1]).mean())
    if vloss < best:
        best = vloss
        best_state = [(m.weight.detach().cpu().clone(), m.bias.detach().cpu().clone()) for m in net if isinstance(m, nn.Linear)]
    if ep % 5 == 0 or ep == a.epochs - 1:
        print("epoch %2d  val loss %.3f  val top-1 %.3f  (steer %.2f boost %.2f jump %.2f)  %.0fs" % (ep, vloss, top1, steer_acc, boost_acc, jump_acc, time.time() - t0), flush=True)

sd = {}
for k, (wt_, b_) in enumerate(best_state):
    sd[f"model.{2 * k}.weight"], sd[f"model.{2 * k}.bias"] = wt_, b_
torch.save(sd, a.out)
print("saved", a.out, "(best val loss %.3f). Play it with: play.ps1 -Human" % best)
