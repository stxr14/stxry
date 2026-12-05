"""The V1.2 download: a standalone RLBot bot holding the newest snapshot of the network.

    .venv-bot\\Scripts\\python.exe make_download.py --build    # compile the program (needs PyInstaller); only after code changes
    .venv\\Scripts\\python.exe make_download.py               # put the newest snapshot in it and make the zip
    .venv\\Scripts\\python.exe make_download.py --publish     # the same, then replace the download on GitHub

The link stays the same: https://github.com/stxr14/stxry/releases/latest/download/stxry-v1.2.zip
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "releases" / "stxry-v1.2"          # exactly what gets imported into RLBot
ZIP = ROOT / "releases" / "stxry-v1.2.zip"
EXE_DIR = OUT / "x86_64-pc-windows-msvc"
CHECKPOINTS = ROOT / "checkpoints" / "merged"
REPO, TAG, TITLE = "stxr14/stxry", "v1.2-wip", "stxry V1.2 (WIP)"
LINK = "https://github.com/%s/releases/latest/download/%s" % (REPO, ZIP.name)

BOT_TOML = """[settings]
agent_id = "stxry/v1.2"
name = "stxry V1.2 (WIP)"
run_command = 'x86_64-pc-windows-msvc\\stxry.exe'

[details]
description = "stxry V1.2, work in progress: a 1v1 bot. Offline matches only."
developer = "stxry"
language = "python"
tags = ["1v1"]
"""

NOTES = """Work in progress; it is still learning. **The bot fetches the newest snapshot each time it starts**, so you
only need to download it once.

**Download:** [{zip}]({link})

1. Install RLBot v5 from https://rlbot.org (Windows, with Rocket League).
2. Extract the zip.
3. In RLBot, add the `stxry-v1.2` folder as a bot folder, put **stxry V1.2 (WIP)** on a team and start the match.

Offline matches only, never online. Windows may warn about `stxry.exe` because it is not signed.
"""


def newest_checkpoint():
    complete = [d for d in CHECKPOINTS.iterdir() if d.name.isdigit() and (d / "BOOK_KEEPING_VARS.json").exists()
                and (d / "PPO_POLICY.pt").exists()]
    return max(complete, key=lambda d: int(d.name))


def build():
    work = Path(tempfile.mkdtemp(prefix="stxry_build_"))
    src = work / "src"        # built from a copy: next to bot\__init__.py, "import bot" would find the package, not bot.py
    src.mkdir()
    for name in ("release_main.py", "bot.py", "core.py", "scripts.py", "live_update.py"):
        shutil.copy2(ROOT / "bot" / name, src / name)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--console", "--name", "stxry",
                    "--paths", str(src), "--collect-all", "rlbot", "--collect-all", "rlbot_flatbuffers",
                    "--exclude-module", "matplotlib", "--exclude-module", "IPython", "--exclude-module", "tkinter",
                    "--distpath", str(work / "dist"), "--workpath", str(work / "work"), "--specpath", str(work),
                    str(src / "release_main.py")], check=True, cwd=work)
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(work / "dist" / "stxry", EXE_DIR)
    (EXE_DIR / "data").mkdir()
    shutil.copy2(ROOT / "bot" / "sim_pads.json", EXE_DIR / "data" / "sim_pads.json")
    (OUT / "bot.toml").write_text(BOT_TOML)
    shutil.rmtree(work, ignore_errors=True)


def selftest(command, data=None):
    env = dict(os.environ, **({"STXRY_DATA": str(data)} if data else {}))
    out = subprocess.run(command + ["--selftest"], env=env, capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise SystemExit("self-test failed:\n" + out.stderr[-2000:])
    return out.stdout.strip().splitlines()[-1]


def pack():
    ck = newest_checkpoint()
    shutil.copy2(ck / "PPO_POLICY.pt", EXE_DIR / "data" / "PPO_POLICY.pt")
    line = selftest([str(EXE_DIR / "stxry.exe")])
    print("snapshot %s: %s" % (ck.name, line))
    tmp = ZIP.with_suffix(".new")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, "stxry-v1.2/" + p.relative_to(OUT).as_posix())
    os.replace(tmp, ZIP)
    print("%s, %d MB" % (ZIP, ZIP.stat().st_size / 1e6))


def publish():
    notes = NOTES.format(zip=ZIP.name, link=LINK)
    gh = ["gh", "release"]
    if subprocess.run(gh + ["view", TAG, "--repo", REPO], capture_output=True).returncode:
        subprocess.run(gh + ["create", TAG, str(ZIP), "--repo", REPO, "--title", TITLE, "--notes", notes, "--latest"],
                       check=True)
    else:
        subprocess.run(gh + ["upload", TAG, str(ZIP), "--repo", REPO, "--clobber"], check=True)
        subprocess.run(gh + ["edit", TAG, "--repo", REPO, "--notes", notes], check=True)
    print("download:", LINK)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--publish", action="store_true")
    a = p.parse_args()
    if a.build:
        build()
    if not (EXE_DIR / "stxry.exe").exists():
        raise SystemExit("not built yet: run it with --build first")
    pack()
    if a.publish:
        publish()
