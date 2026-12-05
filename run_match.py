"""Start RLBot v5 + Rocket League and a match with the freestyle bot.

    .venv-bot\\Scripts\\python.exe run_match.py [psyonix|human] [--no-game]

Game path comes from tools/collision_dumper/assets.path's install (Documents/Apps/rocketleague).
The match runs until you stop it (Ctrl+C here, or close the game). When it ends, the file named in
FREESTYLE_DELETE_SNAPSHOT is deleted.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

from rlbot import flat
from rlbot.managers import MatchManager

ROOT = Path(__file__).parent.resolve()
GAME = Path.home() / "Documents" / "Apps" / "rocketleague" / "Binaries" / "Win64" / "RocketLeague.exe"


def delete_snapshot():
    snap = os.environ.get("FREESTYLE_DELETE_SNAPSHOT")
    if snap and os.path.isfile(snap):
        os.remove(snap)
        print("match over - deleted", snap, flush=True)


def game_running():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq RocketLeague.exe", "/NH"], capture_output=True, text=True)
    return "RocketLeague.exe" in out.stdout


def watch_match(mm, running=game_running, wait=2.0):
    """Delete the snapshot when the match ends; return when the game has been closed."""
    missing = 0
    while missing < 3:
        time.sleep(wait)
        if mm.packet is not None and mm.packet.match_info.match_phase == flat.MatchPhase.Ended:
            delete_snapshot()      # the bot already holds the network in memory
        missing = 0 if running() else missing + 1
    delete_snapshot()


def main():
    mode = next((a for a in sys.argv[1:] if not a.startswith("--")), "psyonix")
    cfg = ROOT / "bot" / f"vs_{mode}.toml"

    mm = MatchManager(ROOT / "tools" / "rlbot" / "RLBotServer.exe")
    mm.ensure_server_started()
    print("RLBotServer up on port", mm.rlbot_server_port, flush=True)

    if "--no-game" not in sys.argv:
        cmd = [str(GAME), "-rlbot", f"RLBot_ControllerURL=127.0.0.1:{mm.rlbot_server_port - 1}", "RLBot_PacketSendRate=240", "-nomovie"]
        print("launching", cmd, flush=True)
        subprocess.Popen(cmd, cwd=str(GAME.parent))

    print("starting match", cfg, flush=True)
    mm.start_match(cfg, wait_for_start=False)
    print("match requested; waiting for game packets...", flush=True)
    try:
        mm.wait_for_first_packet()
        print("first packet received - match is running", flush=True)
        watch_match(mm)
    except KeyboardInterrupt:
        mm.stop_match()
    try:
        mm.disconnect()
    except Exception:      # the server may already be gone with the game
        pass


if __name__ == "__main__":
    main()
