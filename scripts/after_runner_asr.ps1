Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
while (Get-Process python -ErrorAction SilentlyContinue | Where-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine -match 'experiments.py' }) { Start-Sleep 120 }
python scripts/experiments.py asr >> out/experiments.out 2>> out/experiments.err
