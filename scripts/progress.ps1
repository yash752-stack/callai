# Live progress dashboard for the OTR transcription work. Refreshes every $Every seconds; Ctrl+C to stop.
#   powershell -ExecutionPolicy Bypass -File C:\Users\yash.chaudhary\Desktop\callai\scripts\progress.ps1
param([int]$Every = 20)
$root = 'C:\Users\yash.chaudhary\Desktop\callai'
$kernels = [ordered]@{
    'callai-otr-whisper-ft'    = 'Whisper fine-tune toward Gemini'
    'callai-otr-whisper-infer' = 'All calls with the fine-tuned model'
    'callai-otr-asr-half2'     = '2nd half of recordings (Qwen)'
}
$kg = @{}
foreach ($k in $kernels.Keys) { $kg[$k] = 'checking...' }
$i = 0
while ($true) {
    Clear-Host
    Write-Host ("callai progress   " + (Get-Date -Format 'ddd dd MMM HH:mm:ss') + "   (refresh every $Every s, Ctrl+C to stop)") -ForegroundColor Cyan

    Write-Host ""
    Write-Host "== Steps done (latest at the bottom) ==" -ForegroundColor Yellow
    if (Test-Path "$root\out\progress.log") { Get-Content "$root\out\progress.log" -Tail 16 -Encoding UTF8 }

    Write-Host ""
    Write-Host "== Kaggle (yash752) ==" -ForegroundColor Yellow
    if ($i % 6 -eq 0) {
        foreach ($k in $kernels.Keys) {
            try {
                $s = (& kaggle kernels status "yash752/$k" 2>&1 | Select-Object -Last 1) -as [string]
                if ($s -match 'KernelWorkerStatus\.(\w+)') { $s = $Matches[1] }
                elseif ($s -match '404|not found|Not Found|denied|Cannot access') { $s = 'not started' }
                $kg[$k] = $s
            }
            catch { $kg[$k] = 'kaggle CLI not available in this window' }
        }
    }
    foreach ($k in $kernels.Keys) { Write-Host ("  {0,-38} {1}" -f $kernels[$k], $kg[$k]) }

    Write-Host ""
    Write-Host "== Results files ==" -ForegroundColor Yellow
    foreach ($f in @('whisper_ft_eval.txt', 'bench_ft_cpu.txt', 'chunktest_eval.txt', 'cost_estimate.txt')) {
        $p = "$root\out\$f"
        if (Test-Path $p) { Write-Host ("  out\$f  (" + (Get-Item $p).LastWriteTime.ToString('HH:mm') + ")") }
    }

    Write-Host ""
    Write-Host "== Laptop health ==" -ForegroundColor Yellow
    if (Test-Path "$root\out\health.log") { Get-Content "$root\out\health.log" -Tail 1 }

    Write-Host ""
    Write-Host "== Local LLM runner (other session) ==" -ForegroundColor Yellow
    if (Test-Path "$root\out\experiments.log") { Get-Content "$root\out\experiments.log" -Tail 2 }

    $i++
    Start-Sleep -Seconds $Every
}
