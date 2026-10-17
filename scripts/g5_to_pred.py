"""Turn the rented-GPU run's output into the per-window CSV that scripts/score_whisper_ft.py expects.

The g5 runner writes one JSON object per call ({file, set, windows: [[start, end, text], ...], dialogue});
the scorer wants one row per window (file, win, text), which is also what the Kaggle kernel produced.

    python scripts/g5_to_pred.py C:\\Users\\yash.chaudhary\\Desktop\\ft_so_far.jsonl
    python scripts/score_whisper_ft.py --pred out/g5_pred.csv
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/otr/asr_all_whisperft_tx.jsonl")
out = ROOT / "out/g5_pred.csv"

rows, calls, empty, errs = [], 0, 0, 0
for line in src.read_text(encoding="utf-8").split(chr(10)):
    if not line.strip():
        continue
    r = json.loads(line)
    f = str(r["file"]).replace(".wav", "")
    calls += 1
    if r.get("error"):
        errs += 1
    wins = r.get("windows") or []
    if not any((w[2] or "").strip() for w in wins):
        empty += 1
    for i, w in enumerate(wins):
        rows.append((f, i, w[2]))

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8", newline="") as fh:
    wtr = csv.writer(fh)
    wtr.writerow(["file", "win", "text"])
    wtr.writerows(rows)
print(f"{calls} calls -> {len(rows)} windows  ({empty} calls with no text, {errs} errors)")
print(f"wrote {out}")
print("now:  python scripts/score_whisper_ft.py --pred out/g5_pred.csv")
