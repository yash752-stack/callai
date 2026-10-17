Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
while (Get-Process python -ErrorAction SilentlyContinue | Where-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine -match 'experiments.py' }) { Start-Sleep 180 }
python scripts/run_batch.py data/recordings_pool --product connectview --out out/pool --asr-only > out/pool.log 2>&1
