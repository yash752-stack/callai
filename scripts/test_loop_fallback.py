"""Can decode-time settings recover speech that a repetition loop pushed past the token cap?

Takes the held-out windows where the fine-tuned Whisper looped (loop collapse removes >= 5 tokens), re-decodes
only those windows with the CTranslate2 int8 copy of the model under several settings, splices the new text into
the call (other windows unchanged), collapses loops everywhere, and scores the affected calls against Gemini.

    python scripts/test_loop_fallback.py [--threads 8]
Writes out/loop_fallback_eval.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.loops import collapse_loops  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()

from faster_whisper import WhisperModel  # noqa: E402

portal = {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in (ROOT / "data/otr/test_transcripts.jsonl").read_text(encoding="utf-8").split(chr(10)) if l.strip()}
pred = pd.read_csv(ROOT / "out/kaggle_whisper_ft/test_predictions.csv", dtype={"file": str}).fillna("")
wins = pd.read_csv(ROOT / "kaggle/asr_ft_data/test_windows.csv", dtype={"file": str})
pred["n"] = pred.text.str.split().str.len()
pred["nc"] = pred.text.map(lambda t: len(collapse_loops(t).split()))
loop = pred[pred.n - pred.nc >= 5].merge(wins[["file", "win", "start", "end"]], on=["file", "win"])
files = sorted(loop.file.unique())
print(f"{len(loop)} looped windows in {len(files)} calls", flush=True)
m = WhisperModel(str(ROOT / "models/whisper-otr-ft-ct2-int8"), device="cpu", compute_type="int8", cpu_threads=a.threads)
audio = {}


def window_audio(f, s0, e0):
    if f not in audio:
        x, sr = sf.read(str(ROOT / "data/otr/recordings_test" / f"{f}.wav"), dtype="float32", always_2d=True)
        x = x.mean(1)
        audio[f] = resample_poly(x, 2, 1).astype("float32") if sr == 8000 else x
    return audio[f][int(s0 * 16000):int(e0 * 16000)]


VARIANTS = {
    "greedy (as trained)": dict(beam_size=1, temperature=0.0),
    "greedy, no repeated 4-grams": dict(beam_size=1, temperature=0.0, no_repeat_ngram_size=4),
    "temperature fallback on repetitive output": dict(beam_size=1, temperature=[0.0, 0.2, 0.4, 0.6],
                                                      compression_ratio_threshold=2.4),
    "beam 5, no repeated 4-grams": dict(beam_size=5, temperature=0.0, no_repeat_ngram_size=4),
}
new_text = {}
for name, kw in VARIANTS.items():
    t0 = time.time()
    out = {}
    for r in loop.itertuples():
        segs, _ = m.transcribe(window_audio(r.file, r.start, r.end), language="hi", task="transcribe",
                               without_timestamps=True, condition_on_previous_text=False, vad_filter=False, **kw)
        out[(r.file, r.win)] = " ".join(s.text.strip() for s in segs)
    new_text[name] = out
    print(f"{name}: {time.time() - t0:.0f} s", flush=True)


def call_text(f, replace=None):
    g = pred[pred.file == f].sort_values("win")
    parts = []
    for r in g.itertuples():
        t = replace.get((f, r.win), r.text) if replace else r.text
        parts.append(collapse_loops(str(t)))
    return " ".join(parts)


def score(replace=None):
    w, S, D, I, N = [], 0, 0, 0, 0
    for f in files:
        ref = ac.norm(portal[f])
        o = jiwer.process_words(ref, ac.norm(call_text(f, replace)) or "x")
        w.append(o.wer)
        S, D, I, N = S + o.substitutions, D + o.deletions, I + o.insertions, N + len(ref.split())
    return np.mean(w), S / N, D / N, I / N


lines = [f"Decode-time loop handling: {len(loop)} looped held-out windows in {len(files)} calls; WER vs Gemini on those "
         f"calls, loops collapsed afterwards in every row", f"  {'decoding of the looped windows':44s} {'WER':>6s} {'subst':>6s} {'missed':>7s} {'extra':>6s}"]
for name, rep in [("original Kaggle output (HF fp16 greedy)", None)] + [(k + " (CT2 int8)", v) for k, v in new_text.items()]:
    mm, s, d, i = score(rep)
    lines.append(f"  {name:44s} {mm:6.1%} {s:6.1%} {d:7.1%} {i:6.1%}")
txt = chr(10).join(lines)
(ROOT / "out/loop_fallback_eval.txt").write_text(txt + chr(10), encoding="utf-8")
print(txt)
