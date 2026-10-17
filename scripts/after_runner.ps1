# wait for the current experiments runner to exit, then run the LLM phase again (picks up new configs)
Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
while (Get-Process python -ErrorAction SilentlyContinue | Where-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine -match 'experiments.py' }) { Start-Sleep 120 }
python scripts/experiments.py llm >> out/experiments.out 2>> out/experiments.err
