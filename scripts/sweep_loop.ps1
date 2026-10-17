# run the LLM experiment phase repeatedly: each sweep skips configs that already have results.csv,
# so later sweeps pick up new configs (e.g. the fine-tuned GGUF) and retry ones that failed
Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
for ($i = 1; $i -le 6; $i++) {
    python scripts/experiments.py llm >> out/experiments.out 2>> out/experiments.err
    Start-Sleep 300
}
