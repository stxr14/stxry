# Play 1v1 vs a Psyonix All-Star bot through RLBot while the recorder saves your gameplay (for teaching the bot).
#   powershell -ExecutionPolicy Bypass -File ".\record_play.ps1"
# This CLOSES any open Rocket League window and starts a fresh match (you = blue, "Rex" = orange All-Star). Ctrl+C here stops everything.
# Recordings: data\human\session_*.npz (saved every 10 s).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
New-Item -ItemType Directory -Force data\human | Out-Null

function Stop-All {
    Get-Process RocketLeague, RLBotServer -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'bot\.py|run_match\.py|record_gameplay\.py' -and $_.CommandLine -notmatch 'train\.py' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
Stop-All
Start-Sleep 3
$env:PYTHONUNBUFFERED = "1"
try {
    Start-Process -FilePath (Join-Path $root "tools\rlbot\RLBotServer.exe") -ArgumentList "23234" -WorkingDirectory (Join-Path $root "tools\rlbot") `
        -RedirectStandardOutput (Join-Path $root "logs\server.out.log") -RedirectStandardError (Join-Path $root "logs\server.err.log") -WindowStyle Hidden | Out-Null
    Start-Sleep 5
    Start-Process -FilePath (Join-Path $root ".venv-bot\Scripts\python.exe") -ArgumentList "-u", "record_gameplay.py" -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $root "logs\record.out.log") -RedirectStandardError (Join-Path $root "logs\record.err.log") -WindowStyle Hidden | Out-Null
    Write-Host "Recording is on. The game opens in ~20-60 s: you are blue, Rex is orange. Ctrl+C here when you are done." -ForegroundColor Green
    & (Join-Path $root ".venv-bot\Scripts\python.exe") -u run_match.py record_human_epic --no-game
}
finally {
    Write-Host "Stopping..." -ForegroundColor Yellow
    Start-Sleep 1
    Stop-All
}
