"""The released bot takes the newest snapshot of the network from GitHub each time it starts.

publish_live.py uploads the network and a small manifest (training step and checksum). Anything that goes wrong - no
internet, half an upload, a file that is not a V1.2 network - leaves the bot with the network it already has.
"""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import torch

import core

BASE = "https://github.com/stxr14/stxry/releases/download/v1.2-wip/"
NETWORK, MANIFEST = "stxry-v1.2-network.pt", "stxry-v1.2-network.json"
LIMIT = 100_000_000                     # far above the network's size
INPUTS, ACTIONS = 143 + core.AIR_EXTRA, 90


def check(path):
    """Raises unless `path` is a network this bot can play (only tensors are loaded, no code)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    last = [k for k in state if k.endswith("weight")][-1]
    if state["model.0.weight"].shape[1] != INPUTS or state[last].shape[0] != ACTIONS:
        raise ValueError("not a V1.2 network")
    if not all(bool(torch.isfinite(t).all()) for t in state.values()):
        raise ValueError("broken numbers in the network")


def _get(url, timeout):
    with urlopen(url, timeout=timeout) as r:
        data = r.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("file too large")
    return data


def update(path, base=BASE, timeout=10, log=print):
    """Replace the network at `path` with the published one if that is different. True if it did."""
    path = Path(path)
    tmp = path.with_suffix(".download")
    try:
        manifest = json.loads(_get(base + MANIFEST, timeout))
        if hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"]:
            log("already the newest snapshot (%s steps)" % format(manifest["step"], ","))
            return False
        data = _get(base + NETWORK, timeout)
        if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
            raise ValueError("checksum differs")
        tmp.write_bytes(data)
        check(tmp)
        os.replace(tmp, path)
        log("updated to the newest snapshot (%s steps)" % format(manifest["step"], ","))
        return True
    except Exception as e:                                           # noqa: BLE001 - never stop the bot from starting
        log("could not update, playing the snapshot it has (%s)" % e)
        return False
    finally:
        if tmp.exists():
            tmp.unlink()
