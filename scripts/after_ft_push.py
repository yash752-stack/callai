"""After the Whisper fine-tune is scored (out/whisper_ft_eval.txt), push the all-calls inference kernel
(kaggle/asr_infer, yash752/callai-otr-whisper-infer) if its held-out literal WER vs the portal's Gemini text beats
the current transcripts. The user defines Gemini's transcription as correct (29 Sep), so closeness to it is the
only gate; the independent referee ASR's recall is reported next to it as information, never as a veto.
Retries the push while both GPU sessions are busy. Logs the decision to out/progress.log either way.
The inference writes NEW files only (ft_transcripts.jsonl on Kaggle); data/otr/asr_*_tx.jsonl are never touched.

    python scripts/after_ft_push.py        (run by a background watcher once the eval file exists)
"""
from __future__ import annotations

import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def log(msg: str) -> None:
    with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + msg + chr(10))
    print(msg, flush=True)


t = (ROOT / "out/whisper_ft_eval.txt").read_text(encoding="utf-8")
sec_a, _, sec_b = t.partition("(b)")
cur = re.search(r"current: Qwen3-ASR \+ romanizer\s+([\d.]+)%", sec_a)
ft = re.search(r"Whisper-turbo fine-tuned\s+([\d.]+)%", sec_a)
rc = re.search(r"current: Qwen3-ASR \+ romanizer\s+([\d.]+)\s+([\d.]+)", sec_b)
rf = re.search(r"Whisper-turbo fine-tuned\s+([\d.]+)\s+([\d.]+)", sec_b)
if not (cur and ft):
    log("Fine-tune eval file has no WER lines; all-calls inference NOT pushed, needs a look.")
    raise SystemExit(1)
cur, ft = float(cur.group(1)), float(ft.group(1))
ref_note = (f"; referee recall {float(rf.group(1)):.3f} vs {float(rc.group(1)):.3f} (information only)"
            if rc and rf else "")
if ft >= cur:
    log(f"Fine-tune not better than current transcripts ({ft:.1f}% vs {cur:.1f}% words differ from Gemini{ref_note}); "
        "all-calls inference NOT pushed.")
    raise SystemExit(0)
subprocess.run(["python", str(ROOT / "kaggle/build_asr_infer_notebook.py")], check=True, cwd=str(ROOT))
for attempt in range(60):
    r = subprocess.run(["kaggle", "kernels", "push", "-p", "."], cwd=str(ROOT / "kaggle/asr_infer"),
                       capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    last = out[-1] if out else ""
    if "successfully pushed" in last:
        log(f"Fine-tune beats current transcripts ({ft:.1f}% vs {cur:.1f}% words differ from Gemini{ref_note}): pushed "
            "all-calls inference yash752/callai-otr-whisper-infer (8,118 recordings, 2 x T4).")
        break
    print(f"push attempt {attempt + 1}: {last}", flush=True)
    time.sleep(300)
else:
    log("All-calls inference push failed for 5 h (GPU sessions busy or quota); see the watcher output.")
