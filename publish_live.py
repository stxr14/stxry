"""Keeps the download live: every 15 minutes the newest snapshot of the network goes up on GitHub.

    .venv\\Scripts\\python.exe publish_live.py          # runs until logs\\stop_publishing exists
    .venv\\Scripts\\python.exe publish_live.py --once

Only the 8 MB network is uploaded; the released bot fetches it when it starts (bot/live_update.py). Nothing is uploaded
unless training's match protection reports that normal play has not drifted. That is not a match test. Log:
logs\\publish.log. run_training.ps1 starts this too; only one copy runs.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "bot"))
import live_update  # noqa: E402
import make_download  # noqa: E402

EVERY = 15 * 60
KL_LIMIT = 0.005          # measured while match play held: 0.0004 to 0.0006
STOP = ROOT / "logs" / "stop_publishing"
LOG = ROOT / "logs" / "publish.log"


def healthy(trainer_log):
    """True if the last update kept normal play close to how it was (freestyle/anchor.py)."""
    drift = [float(x) for x in re.findall(r"Match Anchor KL: ([0-9.]+)", trainer_log)[-1:]]
    return bool(drift) and drift[0] < KL_LIMIT


def upload(files):
    for f in files:           # the network first: until the manifest follows, bots just keep what they have
        subprocess.run(["gh", "release", "upload", make_download.TAG, str(f), "--repo", make_download.REPO, "--clobber"],
                       check=True, capture_output=True, text=True, timeout=600)


def publish_once(trainer_log, checkpoints=make_download.CHECKPOINTS, work=ROOT / "logs" / "publish", upload=upload):
    """Upload the newest snapshot if it is new and healthy; returns its step, else None."""
    if not healthy(trainer_log):
        return None
    ready = [d for d in Path(checkpoints).iterdir() if d.name.isdigit() and (d / "BOOK_KEEPING_VARS.json").exists()
             and (d / "PPO_POLICY.pt").exists()]
    newest = max(ready, key=lambda d: int(d.name))
    step = int(newest.name)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    network, manifest = work / live_update.NETWORK, work / live_update.MANIFEST
    done = work / "last_step"
    if done.exists() and int(done.read_text()) == step:
        return None
    shutil.copy2(newest / "PPO_POLICY.pt", network)
    live_update.check(network)
    manifest.write_text(json.dumps({"step": step, "sha256": hashlib.sha256(network.read_bytes()).hexdigest()}))
    upload([network, manifest])
    done.write_text(str(step))
    return step


def note(text):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), text))


def one_round():
    try:
        out = ROOT / "logs" / "merged.out.log"
        step = publish_once(out.read_text(encoding="utf-8", errors="ignore")[-20000:])
        if step:
            note("uploaded snapshot %d" % step)
        return step
    except Exception as e:                                           # noqa: BLE001 - try again next round
        note("failed: %s %s" % (type(e).__name__, getattr(e, "stderr", None) or e))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    if a.once:
        print(one_round())
        sys.exit()
    import msvcrt
    LOG.parent.mkdir(exist_ok=True)
    lock = open(ROOT / "logs" / "publish.lock", "w")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit()                                                   # already running
    note("started")
    while not STOP.exists():
        one_round()
        for _ in range(EVERY // 10):
            if STOP.exists():
                break
            time.sleep(10)
    note("stopped")
