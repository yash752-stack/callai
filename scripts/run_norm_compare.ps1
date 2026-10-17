Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
python scripts/resegregate.py data/transcripts/connectview.jsonl --product connectview --out out/local16_norm --gold data/labels/connectview_gold.csv > out/local16_norm.log 2>&1
python scripts/resegregate.py out/heldout/transcripts.jsonl --product connectview --out out/heldout17_norm --gold data/labels/connectview_heldout_gold.csv > out/heldout17_norm.log 2>&1
"done $(Get-Date -Format HH:mm)" | Out-File out\norm_compare.done
