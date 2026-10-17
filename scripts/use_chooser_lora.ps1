# After a Kaggle chooser run (kaggle/build_chooser_notebook.py): download its outputs into models/chooser_lora/incoming,
# keep the adapter that scored best on the held-out turns ONLY if it beats the base model AND gains over the base at
# least as much as the adapter in use (minus 2 points), restart llama-server with it loaded but switched off, check the
# server answers with it, and point models/chooser_lora/active.txt at a dated copy of it (the agent switches it on for
# the calls in tags.txt; restart the agent afterwards). Exit 0 = adopted, 1 = not adopted (the adapter in use stays).
#   powershell -File scripts/use_chooser_lora.ps1 [-Kernel yash752/callai-chooser-ft] [-Force]
# Undo by hand: delete models/chooser_lora/tags.txt and active.txt, restart llama-server (scripts\llm_server.cmd).
param([string]$Kernel = "yash752/callai-chooser-ft", [switch]$Force)
$root = Split-Path -Parent $PSScriptRoot
$kaggle = "C:\Users\yash.chaudhary\AppData\Local\Programs\Python\Python312\Scripts\kaggle.exe"
$dst = Join-Path $root "models\chooser_lora"
$inc = Join-Path $dst "incoming"                     # never over the files of the adapter in use
Remove-Item $inc -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $inc | Out-Null
Push-Location $inc
& $kaggle kernels output $Kernel -p . 2>&1 | Select-Object -Last 2
Pop-Location
$mf = Join-Path $inc "metrics.json"
if (-not (Test-Path $mf)) { "no metrics.json in the kernel output: not used"; exit 1 }
$m = Get-Content $mf -Raw | ConvertFrom-Json
$dpo = if ($m.sft_dpo) { "{0:N3}" -f $m.sft_dpo.pick } else { "n/a" }
"held-out line choice exact match: base {0:N3} | SFT {1:N3} | SFT+DPO {2}" -f $m.base.pick, $m.sft.pick, $dpo
$best = "sft"; $score = [double]$m.sft.pick
if ($m.sft_dpo -and [double]$m.sft_dpo.pick -ge $score) { $best = "dpo"; $score = [double]$m.sft_dpo.pick }
$gain = $score - [double]$m.base.pick
if ($gain -le 0 -and -not $Force) { "the tuned adapter does not beat the base model: not used"; exit 1 }
$activeFile = Join-Path $dst "active.txt"
$oldActive = if (Test-Path $activeFile) { (Get-Content $activeFile -Raw).Trim() } else { "" }
$om = Join-Path $dst "metrics.json"
if ($oldActive -and (Test-Path $om) -and -not $Force) {
    $o = Get-Content $om -Raw | ConvertFrom-Json
    $oldBest = [double]$o.sft.pick
    if ($o.sft_dpo -and [double]$o.sft_dpo.pick -gt $oldBest) { $oldBest = [double]$o.sft_dpo.pick }
    $oldGain = $oldBest - [double]$o.base.pick
    if ($gain -lt $oldGain - 0.02) { "gain over the base {0:N3} is below the adapter in use ({1:N3}): not used" -f $gain, $oldGain; exit 1 }
}
$src = Join-Path $inc "chooser-$best-lora-f16.gguf"
if (-not (Test-Path $src)) { "missing $src"; exit 1 }
$gguf = Join-Path $dst ("chooser-$best-lora-{0}.gguf" -f (Get-Date -Format "yyyyMMdd-HHmm"))
Copy-Item $src $gguf -Force

function Restart-Llm([string[]]$extra) {
    Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
    Start-Sleep -Seconds 3
    $cmd = Join-Path $root "scripts\llm_server.cmd"
    if ($extra.Count) { Start-Process -FilePath $cmd -ArgumentList $extra -WindowStyle Hidden }
    else { Start-Process -FilePath $cmd -WindowStyle Hidden }
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 5
        try { if ((Invoke-WebRequest "http://127.0.0.1:8080/health" -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200) { return $true } } catch {}
    }
    return $false
}

$ok = Restart-Llm @("--lora", "`"$gguf`"", "--lora-init-without-apply")
if ($ok) {
    try {
        $body = '{"model":"local","messages":[{"role":"user","content":"Reply with the word ok."}],"max_tokens":5,"lora":[{"id":0,"scale":1.0}]}'
        $r = Invoke-RestMethod "http://127.0.0.1:8080/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 120
        $ok = [bool]$r.choices[0].message.content
    } catch { $ok = $false }
}
if (-not $ok) {
    "llama-server did not work with the new adapter: back to the one in use"
    Remove-Item $gguf -ErrorAction SilentlyContinue
    if ($oldActive -and (Test-Path $oldActive)) { Restart-Llm @("--lora", "`"$oldActive`"", "--lora-init-without-apply") | Out-Null }
    else { Restart-Llm @() | Out-Null }
    exit 1
}
Copy-Item $mf $om -Force
Set-Content -Path $activeFile -Value $gguf -Encoding ascii
$tf = Join-Path $dst "tags.txt"
if (-not (Test-Path $tf)) { Set-Content -Path $tf -Value "pick,pick_retry" -Encoding ascii }   # the calls it is switched on for stay as they are
"using the $best adapter ($gguf, gain {0:N3} over the base); restart the agent so it reads tags.txt" -f $gain
exit 0
