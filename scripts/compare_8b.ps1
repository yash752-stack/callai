# Run the 120-call re-segregation on the 8B model, then restore the 4B server and run the final 4B pass.
Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"

function Wait-Health {
    foreach ($i in 1..80) {
        Start-Sleep 3
        try { $r = Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3; if ($r.status -eq "ok") { return $true } } catch {}
    }
    return $false
}

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 3
$env:CALLAI_LLM_MODEL = (Resolve-Path "models\Qwen3-8B-Q4_K_M.gguf").Path
Start-Process -FilePath "scripts\llm_server.cmd" -ArgumentList "--reasoning-budget", "0" -WindowStyle Hidden
if (-not (Wait-Health)) { "8B server did not come up" | Out-File out\compare_8b.log; exit 1 }
"8B up $(Get-Date -Format HH:mm)" | Out-File out\compare_8b.log
python scripts/resegregate.py data/transcripts/connectview.jsonl --product connectview --mode reason --out out/local14_8b_reason --gold data/labels/connectview_gold.csv > out/local14_8b_reason.log 2>&1

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 3
Remove-Item Env:CALLAI_LLM_MODEL -ErrorAction SilentlyContinue
Start-Process -FilePath "scripts\llm_server.cmd" -WindowStyle Hidden
if (-not (Wait-Health)) { "4B server did not come back" | Out-File out\compare_8b.log -Append; exit 1 }
"4B restored $(Get-Date -Format HH:mm)" | Out-File out\compare_8b.log -Append
python scripts/resegregate.py data/transcripts/connectview.jsonl --product connectview --mode reason --out out/local15_reason_final --gold data/labels/connectview_gold.csv > out/local15_reason_final.log 2>&1
"done $(Get-Date -Format HH:mm)" | Out-File out\compare_8b.log -Append
