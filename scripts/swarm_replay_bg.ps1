# Start a swarm replay as its own detached process (it survives the tool's background time limit) and return.
#   powershell -File scripts/swarm_replay_bg.ps1 -Round 9 [-Slices 7]
# Output: out/swarm/replay<Round>.log (last line starts with "replayed" when complete). Rerunning resumes.
param([int]$Round, [int]$Slices = 6, [int]$Workers = 3)
$root = Split-Path -Parent $PSScriptRoot
$log = Join-Path $root "out/swarm/replay$Round.log"
$env:PYTHONIOENCODING = "utf-8"
$p = Start-Process -FilePath "python" -ArgumentList "scripts/swarm_replay.py --round $Round --workers $Workers --slices $Slices" `
    -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden -PassThru
"started replay round $Round as process $($p.Id); log $log"
