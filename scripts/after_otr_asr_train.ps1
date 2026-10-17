Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"
while (Get-Process python -ErrorAction SilentlyContinue | Where-Object { (Get-CimInstance Win32_Process -Filter "ProcessId=$($_.Id)").CommandLine -match 'run_batch.py data/otr' }) { Start-Sleep 120 }
python scripts/train_clf.py --train data/otr/pool_transcripts.jsonl,data/otr/pool_labels.csv --test data/otr/test_transcripts.jsonl,data/otr/test_labels.csv --out models/otr_clf_e5base --epochs 6 --batch 8 > out/train_clf_otr2.log 2>&1
