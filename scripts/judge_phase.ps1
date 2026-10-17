# One local-judge phase for round N (started by the autopilot when out/autopilot/LOCAL_JUDGE exists):
# exports the KB lines (bot still up), frees the RAM (bot down: the judge model and the bot do not fit together),
# grades every pending slice with the local judge model, then hands the machine back (judge down, flag removed).
# The autopilot then restarts the bot, ingests the round and replays the next one.
#   powershell -File scripts/judge_phase.ps1 -Round 16
# Judge model: out/autopilot/judge_model.txt (a GGUF path); default models/Qwen3-14B-Q4_K_M.gguf.
param([int]$Round)
$root = Split-Path -Parent $PSScriptRoot
$py = "C:\Users\yash.chaudhary\AppData\Local\Programs\Python\Python312\python.exe"
$dir = Join-Path $root "out\autopilot"
$log = Join-Path $dir "autopilot.log"
$env:PYTHONIOENCODING = "utf-8"
function Log([string]$m) { Add-Content -Path $log -Value ("{0} judge phase: {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }

New-Item -ItemType File -Force (Join-Path $dir "JUDGING") | Out-Null
try {
    & $py (Join-Path $root "scripts\export_kb_lines.py") 2>&1 | ForEach-Object { Log "$_" }
    Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'agent_demo' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
    Start-Sleep -Seconds 3
    $cfg = Join-Path $dir "judge_model.txt"
    $model = if (Test-Path $cfg) { (Get-Content $cfg -Raw).Trim() } else { Join-Path $root "models\Qwen3-14B-Q4_K_M.gguf" }
    Start-Process -FilePath (Join-Path $root "bin\llama-server.exe") -WindowStyle Hidden -WorkingDirectory $root `
        -ArgumentList "-m `"$model`" --host 127.0.0.1 --port 8090 -c 8192 -ngl 99 --jinja -np 1 -t 12 --cache-ram 0" `
        -RedirectStandardOutput (Join-Path $root "out\judge_server.log") -RedirectStandardError (Join-Path $root "out\judge_server.err")
    $up = $false
    for ($i = 0; $i -lt 120 -and -not $up; $i++) {
        Start-Sleep -Seconds 5
        try { $up = (Invoke-WebRequest "http://127.0.0.1:8090/health" -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } catch {}
    }
    if (-not $up) { Log "round ${Round}: judge model did not start ($model)"; return }
    Log "round ${Round}: judging with $(Split-Path $model -Leaf)"
    & $py (Join-Path $root "scripts\local_judge.py") --round $Round --model (Split-Path $model -Leaf) 2>&1 | ForEach-Object { Log "$_" }
} finally {
    Get-CimInstance Win32_Process -Filter "name='llama-server.exe'" | Where-Object { $_.CommandLine -match '--port 8090' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
    Remove-Item (Join-Path $dir "JUDGING") -ErrorAction SilentlyContinue
    Log "round ${Round}: done, machine handed back to the bot"
}
