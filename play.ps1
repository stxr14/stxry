# Play against the freestyle bot (you = orange, bot = blue). One command:
#   powershell -ExecutionPolicy Bypass -File ".\play.ps1"
# Options:  -Opponent psyonix   (bot vs an All-Star Psyonix bot, you just watch)
#           -Human              (play the bot cloned from your recorded gameplay: bot\human_policy.pt, made by train_bc.py)
#           -Saved              (play the end-of-Phase-1 version (step 1.98B) in checkpoints\keep\phase1 instead of the newest one)
#           -Sample             (bot samples actions instead of always taking the best one - more varied, a bit weaker)
#           -NoFreestyle        (play straight: no freestyling)
#           -Pair               (the two-network pair you rated on 2026-12-05: resets ~95%, scoring ~80%)
#           -DryRun             (only show what would be loaded)
# stxry is one network (checkpoints\merged) and freestyles when it is safe to. -Freestyle is accepted but not needed.
# What it does: snapshots the newest training checkpoint (saved every 1M steps; training keeps running), closes any old
# game/RLBot, starts RLBotServer, launches Rocket League through RLBot and starts an unlimited match. That snapshot copy is
# deleted when you close the game or press Ctrl+C. Training's own checkpoints are not touched.
param([string]$Opponent = "human", [switch]$Sample, [switch]$Human, [switch]$Saved, [switch]$Freestyle,
      [switch]$NoFreestyle, [switch]$Pair, [switch]$DryRun)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# 1) temp snapshot of the newest checkpoint (or the human-cloned policy)
$temp = $null      # snapshot to delete after the match (only the newest-checkpoint copy)
if ($Human) {
    if (-not (Test-Path bot\human_policy.pt)) { throw "bot\human_policy.pt not found - record with record_play.ps1, then run train_bc.py" }
    New-Item -ItemType Directory -Force bot\snapshots | Out-Null
    Get-ChildItem bot\snapshots -Filter *.pt -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    $snap = Join-Path $root "bot\snapshots\human_snapshot.pt"
    Copy-Item bot\human_policy.pt $snap -Force
    $env:FREESTYLE_SCRIPT_KICKOFF = "0"      # your own kickoffs are in the recording
    Write-Host "Using the policy cloned from your gameplay -> $snap" -ForegroundColor Cyan
}
elseif ($Saved) {
    New-Item -ItemType Directory -Force bot\snapshots | Out-Null
    $snap = Join-Path $root "checkpoints\keep\phase1\snapshot_1980061082.pt"
    if (-not (Test-Path $snap)) { throw "saved version not found: $snap" }
    Write-Host "Using the saved version -> $snap" -ForegroundColor Cyan
}
elseif ($Pair) {
    $snap = Join-Path $root "checkpoints\keep\liked_pair_2026-12-05\snapshot_3778121503.pt"
    if (-not (Test-Path $snap)) { throw "saved pair not found: $snap" }
    Write-Host "Using the saved two-network pair" -ForegroundColor Cyan
}
else {
$ck = Get-ChildItem checkpoints\merged -Directory | Where-Object { Test-Path (Join-Path $_.FullName "BOOK_KEEPING_VARS.json") } |
      Sort-Object { [int64]$_.Name } | Select-Object -Last 1
if (-not $ck) { throw "No checkpoint with PPO_POLICY.pt found in checkpoints\merged" }
New-Item -ItemType Directory -Force bot\snapshots | Out-Null
Get-ChildItem bot\snapshots -Filter *.pt -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
$snap = Join-Path $root ("bot\snapshots\snapshot_{0}.pt" -f $ck.Name)
Copy-Item (Join-Path $ck.FullName "PPO_POLICY.pt") $snap -Force
$temp = $snap
Write-Host ("Snapshot of training step {0:N0} -> {1}" -f [int64]$ck.Name, $snap) -ForegroundColor Cyan
}

Remove-Item Env:\FREESTYLE_AIR_POLICY, Env:\FREESTYLE_TOUCHES -ErrorAction SilentlyContinue
$env:FREESTYLE_SWITCH = if ($NoFreestyle) { "0" } else { "1" }
if ($Pair) { $env:FREESTYLE_AIR_POLICY = Join-Path $root "checkpoints\keep\liked_pair_2026-12-05\air_62001802.pt" }
# the touch rule (a reset counts only after 3 air touches) is used only once a test has shown the network does the
# touches: touch_rule_from.txt then holds the first step it applies to. No file = off.
elseif ($ck -and (Test-Path touch_rule_from.txt) -and [int64]$ck.Name -ge [int64](Get-Content touch_rule_from.txt -Raw)) {
    $env:FREESTYLE_TOUCHES = "1"
}
if ($DryRun) {
    Write-Host "policy: $snap"
    Write-Host "second network (pair only): $env:FREESTYLE_AIR_POLICY"
    Write-Host "freestyling: $env:FREESTYLE_SWITCH | touch rule: $(if ($env:FREESTYLE_TOUCHES) { 'on' } else { 'off' })"
    if ($temp -and (Test-Path $temp)) { Remove-Item $temp -Force }
    return
}

function Stop-Match {
    Get-Process RocketLeague, RLBotServer -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    # only the bot / match runner, never the training processes
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'bot\\bot\.py|bot\.py|run_match\.py' -and $_.CommandLine -notmatch 'train\.py' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

# 2) clean slate (old game / server / bot from a previous match)
Stop-Match
Start-Sleep 3

# 3) the bot process inherits these from RLBotServer
$env:FREESTYLE_POLICY = $snap
$env:FREESTYLE_DELETE_SNAPSHOT = "$temp"      # run_match.py deletes it as soon as the match ends
if ($Sample) { $env:FREESTYLE_SAMPLE = "1" } else { Remove-Item Env:\FREESTYLE_SAMPLE -ErrorAction SilentlyContinue }
$env:PYTHONUNBUFFERED = "1"

try {
    # RLBotServer has to be started by hand (RLBot's own launcher breaks on the space in the user folder name)
    Start-Process -FilePath (Join-Path $root "tools\rlbot\RLBotServer.exe") -ArgumentList "23234" -WorkingDirectory (Join-Path $root "tools\rlbot") `
        -RedirectStandardOutput (Join-Path $root "logs\server.out.log") -RedirectStandardError (Join-Path $root "logs\server.err.log") -WindowStyle Hidden | Out-Null
    Start-Sleep 5
    $cfg = if ($Opponent -eq "psyonix") { "psyonix_epic" } else { "human_epic" }
    Write-Host "Starting Rocket League + match ($cfg). The game window opens in ~20-60 s. Ctrl+C here to stop." -ForegroundColor Green
    & (Join-Path $root ".venv-bot\Scripts\python.exe") -u run_match.py $cfg --no-game
}
finally {
    Write-Host "Stopping game, RLBot and bot..." -ForegroundColor Yellow
    Stop-Match
    if ($temp -and (Test-Path $temp)) { Remove-Item $temp -Force; Write-Host "Deleted the match snapshot." -ForegroundColor Yellow }
}
