# The big-model bot check (the 4B bot may be swapped for the 14B one day): the real callers - the honest test - are
# replayed with the big local model as the bot (same agent, lessons, decision tree and KB; no LoRA: it fits the 4B
# only) into out/swarm/round_<Round>, Round = 1000 + the main round. The autopilot then judges that round like any
# other, so the scoreboard row "<Round> real callers" sits next to the 4B's "<main round> real callers".
#   powershell -File scripts/bot14b_phase.ps1 -Round 1018
# Model: out/autopilot/judge_model.txt (a GGUF path), default models/Qwen3-14B-Q4_K_M.gguf.
param([int]$Round)
$root = Split-Path -Parent $PSScriptRoot
$py = "C:\Users\yash.chaudhary\AppData\Local\Programs\Python\Python312\python.exe"
$dir = Join-Path $root "out\autopilot"
$log = Join-Path $dir "autopilot.log"
$env:PYTHONIOENCODING = "utf-8"
function Log([string]$m) { Add-Content -Path $log -Value ("{0} 14B bot check: {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }
function Up([string]$u) { try { (Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } catch { $false } }

New-Item -ItemType File -Force (Join-Path $dir "JUDGING") | Out-Null   # holds the machine: the autopilot leaves the servers alone
try {
    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
    Start-Sleep -Seconds 3
    $cfg = Join-Path $dir "judge_model.txt"
    $model = if (Test-Path $cfg) { (Get-Content $cfg -Raw).Trim() } else { Join-Path $root "models\Qwen3-14B-Q4_K_M.gguf" }
    # --alias bot14b marks it, so the autopilot can stop a leftover one; --reasoning-budget 0: no thinking (Qwen3)
    Start-Process -FilePath (Join-Path $root "bin\llama-server.exe") -WindowStyle Hidden -WorkingDirectory $root `
        -ArgumentList "-m `"$model`" --alias bot14b --host 127.0.0.1 --port 8080 -c 8192 -ngl 99 --jinja --cache-reuse 256 -np 1 -t 12 --temp 0 --cache-ram 0 --reasoning-budget 0" `
        -RedirectStandardOutput (Join-Path $root "out\bot14b_server.log") -RedirectStandardError (Join-Path $root "out\bot14b_server.err")
    $up = $false
    for ($i = 0; $i -lt 120 -and -not $up; $i++) { Start-Sleep -Seconds 5; $up = Up "http://127.0.0.1:8080/health" }
    if (-not $up) { Log "round ${Round}: the big model did not start ($model)"; return }
    for ($i = 0; $i -lt 60 -and -not (Up "http://127.0.0.1:8102/"); $i++) {
        if ($i -eq 30) {                                   # the agent is not coming up by itself: start it
            Start-Process -FilePath $py -ArgumentList "scripts/agent_demo.py" -WorkingDirectory $root -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $root "out\agent_autopilot.log") -RedirectStandardError (Join-Path $root "out\agent_autopilot.err")
            Set-Content (Join-Path $dir "agent_started") (Get-Date)
        }
        Start-Sleep -Seconds 10
    }
    Log "round ${Round}: real callers replayed with $(Split-Path $model -Leaf) as the bot"
    $rl = Join-Path $root "out\swarm\replay$Round.log"
    $p = Start-Process -FilePath $py -WorkingDirectory $root -WindowStyle Hidden -PassThru -Wait `
        -ArgumentList "scripts/swarm_replay.py --round $Round --workers 2 --slices 4 --only-extra" -RedirectStandardOutput $rl -RedirectStandardError "$rl.err"
    Log "round ${Round}: $((Get-Content $rl -Tail 1) -replace '\s+', ' ')"
} finally {
    Get-CimInstance Win32_Process -Filter "name='llama-server.exe'" | Where-Object { $_.CommandLine -match 'alias bot14b' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
    Remove-Item (Join-Path $dir "JUDGING") -ErrorAction SilentlyContinue
    Log "round ${Round}: done, the 4B bot comes back on the next autopilot pass"
}
