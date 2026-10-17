"""Follow-up to scripts/after_ft_push.py: once its decision is in out/progress.log, and only if the all-calls
inference kernel was pushed, wait for it to finish, download its output, store it STANDALONE as
data/otr/asr_all_whisperft_tx.jsonl (never merged into the Qwen-side asr_*_tx.jsonl files), and build the
Gemini-style transcripts from it (scripts/export_whisper_ft.py -> data/otr/hinglish_transcripts_whisperft.jsonl).

    python scripts/after_infer_fetch.py      (background watcher)
"""
from __future__ import annotations

import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "out/progress.log"
SLUG = "yash752/callai-otr-whisper-infer"


def log(msg: str) -> None:
    with PROG.open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + msg + chr(10))
    print(msg, flush=True)


while True:
    t = PROG.read_text(encoding="utf-8")
    if "pushed all-calls inference" in t:
        break
    if "all-calls inference NOT pushed" in t or "inference push failed" in t:
        print("inference not pushed; nothing to fetch", flush=True)
        raise SystemExit(0)
    time.sleep(300)
while True:
    r = subprocess.run(["kaggle", "kernels", "status", SLUG], capture_output=True, text=True)
    s = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
    if any(k in s[0] for k in ("COMPLETE", "ERROR", "CANCEL")):
        break
    time.sleep(300)
out = ROOT / "out/kaggle_whisper_infer"
out.mkdir(parents=True, exist_ok=True)
subprocess.run(["kaggle", "kernels", "output", SLUG, "-p", str(out)], capture_output=True, text=True)
src = out / "ft_transcripts.jsonl"
if not src.exists() or src.stat().st_size == 0:
    parts = sorted((out / "ft_infer").glob("w*.jsonl")) if (out / "ft_infer").exists() else []
    if parts:  # the run was cut short before the merge cell: merge the per-worker files
        rows = {}
        for p in parts:
            for line in p.read_text(encoding="utf-8").split(chr(10)):
                if line.strip():
                    rows[line.split('"file": "', 1)[1].split('"', 1)[0]] = line
        src.write_text(chr(10).join(rows.values()) + chr(10), encoding="utf-8")
if not src.exists() or src.stat().st_size == 0:
    log(f"All-calls inference ended ({s[0].strip()}) without transcripts; see out/kaggle_whisper_infer.")
    raise SystemExit(1)
dst = ROOT / "data/otr/asr_all_whisperft_tx.jsonl"
shutil.copyfile(src, dst)
n = sum(1 for line in dst.read_text(encoding="utf-8").split(chr(10)) if line.strip())
log(f"All-calls inference downloaded: {n} calls -> {dst.relative_to(ROOT)} (standalone; Qwen files untouched). Exporting turns...")
subprocess.run(["python", str(ROOT / "scripts/export_whisper_ft.py")], cwd=str(ROOT))
