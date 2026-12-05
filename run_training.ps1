# Keeps stxry training until 50 billion steps, unattended. Which training: the stage named in training_stage.txt
# ("merged" = the one network, "mixed" = match play only, "freestyle_air" = freestyle drills only; "mixed" if missing).
#   Start:  powershell -ExecutionPolicy Bypass -File run_training.ps1
#   Stop:   create the file logs\stop_training   (or: powershell -File run_training.ps1 -Stop)
#           A stop stays in force across reboots until you run the start command again.
# Restarts the trainer if it dies or hangs, keeps a copy of the bot every 250M steps in checkpoints\keep\milestones
# (the trainer itself only keeps the 5 newest), runs at High priority, and drops to BelowNormal while Rocket League is open.
# "stxry training.lnk" in the Windows Startup folder runs it with -AtStartup when you sign in; delete that to turn it off.
param([switch]$Stop, [switch]$AtStartup, [int]$Procs = 24, [double]$MinInference = 0.4)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$stopFile = Join-Path $root "logs\stop_training"
if ($Stop) { New-Item -ItemType File -Force $stopFile | Out-Null; Write-Host "Stop requested."; return }

# only one keeper at a time: a second one would kill the first one's trainer
$mutex = New-Object System.Threading.Mutex($false, "Local\stxry_keeper")
try { $mine = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $mine = $true }
if (-not $mine) { Write-Host "Training is already running."; return }
# after a reboot, stay stopped if the stop command was used
if ($AtStartup -and (Test-Path $stopFile)) { return }

$goal = 50000000000
$stage = "mixed"
if (Test-Path training_stage.txt) { $stage = (Get-Content training_stage.txt -Raw).Trim() }
$ckRoot = "checkpoints\$stage"
$milestones = if ($stage -eq "mixed") { "checkpoints\keep\milestones" } else { "checkpoints\keep\milestones_$stage" }
$outLog = "logs\$stage.out.log"; $errLog = "logs\$stage.err.log"
$milestone = 250000000
New-Item -ItemType Directory -Force logs\history, $milestones | Out-Null
Remove-Item $stopFile -ErrorAction SilentlyContinue
$PID | Set-Content logs\keeper.pid
# keeps the public download live (publish_live.py; stop it with the file logs\stop_publishing). Only one copy runs.
Start-Process -FilePath (Join-Path $root ".venv\Scripts\python.exe") -ArgumentList "publish_live.py" -WorkingDirectory $root -WindowStyle Hidden
# 24 workers: 32 were a bit faster but left only 1 GB of memory headroom on this 32 GB PC
# one thread per worker process: numpy must not spread itself over all cores in each of them
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"

function Write-Note($text) { "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $text | Add-Content logs\keeper.log }

function Get-Checkpoints {
    # newest first, complete ones only
    Get-ChildItem $ckRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { (Get-ChildItem $_.FullName -Filter *.pt).Count -ge 4 -and (Test-Path (Join-Path $_.FullName "BOOK_KEEPING_VARS.json")) } |
        Sort-Object { [long]$_.Name } -Descending
}

function Get-Trainers {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like '*stxry*' -and ($_.CommandLine -match 'train\.py' -or $_.CommandLine -match 'multiprocessing') }
}

function Stop-Trainers { Get-Trainers | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }

$fastFails = 0
while (-not (Test-Path $stopFile)) {
    $cks = @(Get-Checkpoints)
    if ($cks.Count -eq 0) { Write-Note "no complete checkpoint found - giving up"; break }
    # if the newest one keeps failing right away it may be damaged: try the one before it
    $ck = $cks[[Math]::Min([Math]::Max(0, $fastFails - 2), $cks.Count - 1)]
    if ([long]$ck.Name -ge $goal) { Write-Note "reached the goal at $($ck.Name) steps"; break }
    Stop-Trainers
    if (Test-Path $outLog) { Copy-Item $outLog ("logs\history\$stage.{0}.out.log" -f (Get-Date -Format "yyyyMMdd-HHmmss")) -Force }
    if (Test-Path $errLog) { Copy-Item $errLog logs\history\last.err.log -Force }
    $started = Get-Date
    $trainer = Start-Process -FilePath (Join-Path $root ".venv\Scripts\python.exe") -ArgumentList "-u", "train.py", "--stage", $stage,
        "--procs", "$Procs", "--min-inference", "$MinInference", "--timesteps", "$goal", "--resume", "`"$($ck.FullName)`"" `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog -WindowStyle Hidden -PassThru
    $trainer.Id | Set-Content logs\train.pid
    Write-Note "started $stage trainer from $($ck.Name)"
    $nextCare = Get-Date
    while (-not $trainer.HasExited -and -not (Test-Path $stopFile)) {
        Start-Sleep 20
        if ((Get-Date) -lt $nextCare) { continue }
        $nextCare = (Get-Date).AddSeconds(60)
        $want = if (Get-Process RocketLeague -ErrorAction SilentlyContinue) { "BelowNormal" } else { "High" }
        Get-Trainers | ForEach-Object {
            try { $p = Get-Process -Id $_.ProcessId -ErrorAction Stop; if ($p.PriorityClass -ne $want) { $p.PriorityClass = $want } } catch {}
        }
        $newest = @(Get-Checkpoints) | Select-Object -First 1
        if ($newest) {
            $have = Get-ChildItem $milestones -Directory | ForEach-Object { [long]$_.Name } | Sort-Object | Select-Object -Last 1
            if (-not $have -or ([long]$newest.Name - $have) -ge $milestone) {
                Copy-Item $newest.FullName "$milestones\" -Recurse -Force
                Write-Note "milestone saved: $($newest.Name)"
            }
        }
        $quiet = ((Get-Date) - (Get-Item $outLog).LastWriteTime).TotalMinutes
        if ($quiet -gt 15 -and ((Get-Date) - $started).TotalMinutes -gt 15) { Write-Note "no output for 15 minutes - restarting"; break }
    }
    if (Test-Path $stopFile) { break }
    $fastFails = if (((Get-Date) - $started).TotalMinutes -lt 5) { $fastFails + 1 } else { 0 }
    $tail = (Get-Content $errLog -Tail 3 -ErrorAction SilentlyContinue) -join " | "
    Write-Note "trainer stopped; $tail"
    Stop-Trainers
    Start-Sleep $(if ($fastFails -ge 5) { 600 } else { 30 })
}
Stop-Trainers
Write-Note "keeper stopped"
