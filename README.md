# stxry - freestyle RL bot - how to run it

**V1.2, work in progress.** A 1v1 Rocket League bot. Offline matches only, never online.
`bot\PPO_POLICY.pt` is a snapshot of the network while it is still training.

## Just want to play it?
**[Download the latest V1.2 snapshot](https://github.com/stxr14/stxry/releases/latest/download/stxry-v1.2.zip)**
(Windows, 175 MB). Install [RLBot v5](https://rlbot.org), extract the zip, add the `stxry-v1.2` folder as a bot folder
in RLBot, and start a match against it. Windows may warn about `stxry.exe` because it is not signed.
Download it once: the bot fetches the newest snapshot of the network each time it starts.
(`make_download.py` builds the download; `publish_live.py` uploads new snapshots while training runs.)

Not in this repository: the training checkpoints, the Python environments, the arena collision meshes (they come from the
game's own files, so dump your own) and Chronos's files (training against Chronos or copying it needs your own
install of it). The training notes below assume the author's local folder.

Everything lives in this folder (Python 3.11 in `python\`, training env `.venv\`, bot env `.venv-bot\`).
Design: see DESIGN.md.

## Check training
- Live log: `logs\mixed.out.log` (look for "Policy Reward", "Overall Steps per Second", "Cumulative Timesteps")
- Drill progress: `.venv\Scripts\python.exe drill_status.py`
- Checkpoints: `checkpoints\mixed\<timestamp>\<timesteps>\` (saved every 5M steps)

## Stop / resume
- Stop: `Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'stxry' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }`
  (the workers must be killed too, otherwise they stay alive and eat RAM)
- Resume: run the same command again (`--resume latest` is the default; it loads the newest folder in `checkpoints\mixed`). Drill difficulty levels restart from 0 after a restart (they are not saved).
  `.venv\Scripts\python.exe train.py --stage mixed --procs 16`

## Important: collision meshes
`collision_meshes\` (used by RocketSim) was dumped from the game with a patched umodel and then scaled by 0.02
(this RocketSim build expects Bullet units). The unscaled originals are in `collision_meshes_uu\`.
If the arena has no back wall / corners, the meshes are wrong. `wall_test.py` checks this.

## Files
- `freestyle/` actions (90-action lookup), obs (ball prediction), rewards, drills (+ reverse curriculum), env
- `test_drills.py` smoke test for every drill, `check_env.py` speed test, `wall_test.py` arena collision test
- `tools/` umodel patch (UEViewer), collision dumper, RLBot v5 server + GUI (not launched yet)

## Play the bot in Rocket League (one command)
`powershell -ExecutionPolicy Bypass -File ".\play.ps1"`
Snapshots the newest checkpoint (training keeps running), starts RLBot + the game, you are orange. `-Opponent psyonix` to just watch, `-Sample` for varied play. The match is unlimited; the snapshot is deleted when you close the game or press Ctrl+C. It plays the one merged network and freestyles when it is safe to; `-NoFreestyle` turns that off, `-Pair` plays the saved two-network pair.

## Play the bot in Rocket League (RLBot v5, manual steps)
- Bot code: `bot\` (`core.py` = observation + policy, matches training exactly: `test_bot_obs.py` checks it; `bot.py` = RLBot glue;
  `PPO_POLICY.pt` = the checkpoint it plays; copy a newer `checkpoints\mixed\<steps>\PPO_POLICY.pt` over it to update).
- Start RLBotServer by hand first (the Python launcher breaks on a space in the user folder path), then the match (this launches the game):
  `Start-Process tools\rlbot\RLBotServer.exe -ArgumentList 23234 -WorkingDirectory tools\rlbot -WindowStyle Hidden`
  `.venv-bot\Scripts\python.exe run_match.py psyonix_epic --no-game`   (bot vs All-Star Psyonix bot)
  For a match against yourself make `bot\vs_human_epic.toml` (copy of `vs_human.toml` with `launcher = "epic"`) and use `human_epic`.
  The `nolaunch` configs do NOT work: the game must be launched by RLBotServer through the Epic launcher.
- `observe_match.py <seconds>` (run with `-u`) prints what the bot does in a running match.
- Running the game slows training (CPU-bound): stop it when you are done (kill RocketLeague + RLBotServer + python bot.py).

## Not done yet
- Ballchasing replay pretraining (needs the BALLCHASING_TOKEN environment variable)
- Evaluation tests per mechanic
