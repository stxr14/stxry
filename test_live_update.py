"""The live download: the released bot fetches the newest snapshot, and this PC uploads only healthy ones.

    .venv\\Scripts\\python.exe test_live_update.py
"""
import functools
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "bot"))

import live_update
import publish_live

FAILED = []
OLD = ROOT / "checkpoints" / "keep" / "merged_before_touches" / "PPO_POLICY.pt"       # a 150-input network
NEW = ROOT / "releases" / "stxry-v1.2" / "x86_64-pc-windows-msvc" / "data" / "PPO_POLICY.pt"
SMALL = ROOT / "checkpoints" / "keep" / "merge_sources" / "match_3778121503" / "PPO_POLICY.pt"   # 143 inputs


def check(name, fn):
    try:
        fn()
        print("PASS", name, flush=True)
    except Exception as e:                                           # noqa: BLE001
        FAILED.append(name)
        print("FAIL", name, "->", type(e).__name__, e, flush=True)
        if not isinstance(e, AssertionError):
            traceback.print_exc()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Quiet(SimpleHTTPRequestHandler):
    asked = []

    def log_message(self, fmt, *args):
        Quiet.asked.append(self.path)


def served(network, digest=None):
    """A web folder holding a network and its manifest, and a place for the bot's own copy (the old network)."""
    web, mine = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()) / "PPO_POLICY.pt"
    shutil.copy2(network, web / live_update.NETWORK)
    (web / live_update.MANIFEST).write_text(json.dumps({"step": 5, "sha256": digest or sha(network)}))
    shutil.copy2(OLD, mine)
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(web)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Quiet.asked.clear()
    return "http://127.0.0.1:%d/" % server.server_address[1], mine


def takes_a_newer_network():
    base, mine = served(NEW)
    assert live_update.update(mine, base=base, log=lambda m: None) is True
    assert sha(mine) == sha(NEW)
    assert list(mine.parent.iterdir()) == [mine], "no leftovers"


def does_not_download_what_it_already_has():
    base, mine = served(OLD)
    assert live_update.update(mine, base=base, log=lambda m: None) is False
    assert not any(live_update.NETWORK in a for a in Quiet.asked), Quiet.asked


def keeps_its_own_network_when_the_download_is_wrong():
    for network, digest, why in ((NEW, "0" * 64, "checksum differs"), (SMALL, None, "not a V1.2 network"),
                                 (ROOT / "README.md", None, "not a network at all")):
        base, mine = served(network, digest)
        assert live_update.update(mine, base=base, log=lambda m: None) is False, why
        assert sha(mine) == sha(OLD) and list(mine.parent.iterdir()) == [mine], why


def starts_anyway_without_internet():
    mine = Path(tempfile.mkdtemp()) / "PPO_POLICY.pt"
    shutil.copy2(OLD, mine)
    t = time.time()
    assert live_update.update(mine, base="http://127.0.0.1:9/", timeout=3, log=lambda m: None) is False
    assert time.time() - t < 8 and sha(mine) == sha(OLD)


def only_uploads_while_match_play_is_protected():
    assert publish_live.healthy("x\nMatch Anchor KL: 0.0006\ny\nMatch Anchor KL: 0.0004\n")
    assert not publish_live.healthy("Match Anchor KL: 0.0004\nMatch Anchor KL: 0.0200\n"), "drifted from normal play"
    assert not publish_live.healthy("no anchor lines at all\n"), "protection off"


def uploads_a_new_snapshot_once():
    work, ck = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    for step in ("100", "200"):
        (ck / step).mkdir()
        shutil.copy2(OLD, ck / step / "PPO_POLICY.pt")
        (ck / step / "BOOK_KEEPING_VARS.json").write_text("{}")
    sent = []

    def upload(files):
        manifest = json.loads(files[1].read_text())
        assert files[0].name == live_update.NETWORK and files[1].name == live_update.MANIFEST
        assert manifest["sha256"] == sha(files[0])
        sent.append(manifest["step"])

    log = "Match Anchor KL: 0.0004\n"
    kw = dict(checkpoints=ck, work=work, upload=upload)
    assert publish_live.publish_once(log, **kw) == 200
    assert publish_live.publish_once(log, **kw) is None, "same snapshot again"
    (ck / "300").mkdir()
    (ck / "300" / "PPO_POLICY.pt").write_bytes(b"half written")
    (ck / "300" / "BOOK_KEEPING_VARS.json").write_text("{}")
    try:
        publish_live.publish_once(log, **kw)
    except Exception:                                                # noqa: BLE001
        pass
    assert sent == [200], sent


for fn in (takes_a_newer_network, does_not_download_what_it_already_has, keeps_its_own_network_when_the_download_is_wrong,
           starts_anyway_without_internet, only_uploads_while_match_play_is_protected, uploads_a_new_snapshot_once):
    check(fn.__name__, fn)
print("%d failed" % len(FAILED) if FAILED else "ALL PASS", flush=True)
os._exit(1 if FAILED else 0)
