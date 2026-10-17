Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
while (Get-Process python -ErrorAction SilentlyContinue | Where-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine -match 'experiments.py asr' }) { Start-Sleep 180 }
python scripts/run_batch.py data/otr/recordings_test --product otr --out out/otr_asr_test --asr-only > out/otr_asr_test.log 2>&1
