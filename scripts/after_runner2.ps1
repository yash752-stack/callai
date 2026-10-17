# second sweep: after the follow-up runner (after_runner.ps1) has finished, run the LLM phase once more
# so any config that failed once (server hang, sleep) is retried. Skips configs that already have results.
Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
function Busy { Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'experiments.py' -or ($_.CommandLine -match 'after_runner.ps1' -and $_.CommandLine -notmatch 'after_runner2') } }
Start-Sleep 300
while (Busy) { Start-Sleep 120 }
python scripts/experiments.py llm >> out/experiments.out 2>> out/experiments.err
