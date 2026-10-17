Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
$n0 = (Get-Content out\experiments.csv).Count
while ((Get-Content out\experiments.csv).Count -le $n0) { Start-Sleep 60 }
Get-Process python -ErrorAction SilentlyContinue | Where-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine -match 'experiments.py llm|resegregate' } | Stop-Process -Force
Start-Sleep 5
python scripts/experiments.py llm >> out/experiments.out 2>> out/experiments.err
