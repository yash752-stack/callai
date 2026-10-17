"""Repair decoder repetition loops in the fine-tuned Whisper's output by re-decoding ONLY the looped windows on CPU.

A window is looped when collapsing back-to-back repeats (callai/loops.py) removes >= 5 tokens (about 1.3% of
windows). Those windows are re-decoded with the CTranslate2 int8 copy of the model using beam 5 and no repeated
4-grams, which recovers speech the loop pushed past the token cap. On the 26 held-out calls with loops this took
words-differing-from-Gemini from 35.7% to 30.3% (out/loop_fallback_eval.txt). Everything else is left as it was.

The source file is never modified; the repaired copy is a new file (raw window text of repaired windows is kept
under "raw_windows").

    python scripts/repair_loops.py [--src data/otr/asr_all_whisperft_tx.jsonl] [--out ...repaired...] [--threads 12]
Resumable (calls already in --out are skipped). Log: out/repair_loops.log; summary line in out/progress.log.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.loops import collapse_loops  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "data/otr/asr_all_whisperft_tx.jsonl"))
ap.add_argument("--out", default=str(ROOT / "data/otr/asr_all_whisperft_repaired_tx.jsonl"))
ap.add_argument("--model", default=str(ROOT / "models/whisper-otr-ft-ct2-int8"))
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--min-removed", type=int, default=5)
ap.add_argument("--no-progress-log", action="store_true")
a = ap.parse_args()

AUDIO_DIRS = [ROOT / "data/otr/recordings_test", ROOT / "data/otr/recordings_pool", ROOT / "data/otr/recordings_other"]
LOG = ROOT / "out/repair_loops.log"


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%H:%M:%S ") + msg + chr(10))
    print(msg, flush=True)


def looped(text: str) -> bool:
    n = len(str(text).split())
    return n - len(collapse_loops(str(text)).split()) >= a.min_removed


def load_audio(f: str):
    for d in AUDIO_DIRS:
        p = d / f"{f}.wav"
        if p.exists():
            x, sr = sf.read(str(p), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr == 8000:
                return resample_poly(x, 2, 1).astype("float32")
            if sr != 16000:
                return resample_poly(x, 16000, sr).astype("float32")
            return x
    return None


src_rows = [json.loads(l) for l in Path(a.src).read_text(encoding="utf-8").split(chr(10)) if l.strip()]
out_path = Path(a.out)
done = set()
if out_path.exists():
    done = {json.loads(l)["file"] for l in out_path.read_text(encoding="utf-8").split(chr(10)) if l.strip()}
todo_windows = sum(1 for r in src_rows if r["file"] not in done for w in (r.get("windows") or []) if len(w) > 2 and looped(w[2]))
log(f"{len(src_rows)} calls in {a.src}; {len(done)} already repaired; looped windows to re-decode: {todo_windows}")
from faster_whisper import WhisperModel  # noqa: E402

m = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=a.threads)
t0, n_fixed, n_missing = time.time(), 0, 0
with out_path.open("a", encoding="utf-8") as fh:
    for r in src_rows:
        if r["file"] in done:
            continue
        wins = r.get("windows") or []
        bad = [i for i, w in enumerate(wins) if len(w) > 2 and looped(w[2])]
        if bad:
            x = load_audio(r["file"])
            if x is None:
                n_missing += 1
            else:
                raw = {}
                for i in bad:
                    s0, e0, text = wins[i][0], wins[i][1], wins[i][2]
                    segs, _ = m.transcribe(x[int(float(s0) * 16000):int(float(e0) * 16000)], language="hi", task="transcribe",
                                           beam_size=5, temperature=0.0, no_repeat_ngram_size=4, without_timestamps=True,
                                           condition_on_previous_text=False, vad_filter=False)
                    raw[str(i)] = text
                    wins[i] = [s0, e0, " ".join(s.text.strip() for s in segs)]
                    n_fixed += 1
                r["windows"] = wins
                r["raw_windows"] = raw
                r["dialogue"] = " ".join(w[2] for w in wins if len(w) > 2 and str(w[2]).strip())
                if n_fixed and n_fixed % 5 == 0:
                    el = (time.time() - t0) / 60
                    log(f"re-decoded {n_fixed}/{todo_windows} looped windows, {el:.0f} min")
        fh.write(json.dumps(r, ensure_ascii=False) + chr(10))
        fh.flush()
summary = (f"Loop repair: re-decoded {n_fixed} looped windows (beam 5, no repeated 4-grams) in {(time.time() - t0) / 60:.0f} min; "
           f"{n_missing} calls skipped for missing audio -> {out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path}")
log(summary)
if not a.no_progress_log:
    with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + summary + chr(10))
