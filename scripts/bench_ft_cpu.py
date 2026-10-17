"""CPU check of the fine-tuned Whisper for cheap deployment (EC2 t3.medium sizing): convert to CTranslate2 int8,
then on held-out calls measure speed and quality with the same windows the Kaggle inference uses.

  speed    --threads 2 on a few typical calls: minutes of compute per minute of audio (t3.medium has 2 vCPUs);
  quality  literal WER vs Gemini and recall of the independent referee ASR's words (out/asr_referee.csv), for the
           int8 CPU model next to the current transcripts, so any loss from int8 quantisation shows up.

    python scripts/bench_ft_cpu.py --model out/kaggle_whisper_ft/whisper_otr_ft [--threads 2] [--calls referee|speed]
Writes out/bench_ft_cpu.txt (appends) and a progress line.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
from datetime import datetime
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.audio import load, speech_chunks  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ROOT / "out/kaggle_whisper_ft/whisper_otr_ft"))
ap.add_argument("--ct2", default=str(ROOT / "models/whisper-otr-ft-ct2-int8"))
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--calls", default="speed", choices=["speed", "referee"])
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--tag", default="")
a = ap.parse_args()

MAX_WIN, MIN_CUT_GAP, PAD = 28.0, 0.8, 0.3
SEG = re.compile("text=" + chr(39) + "([^" + chr(39) + "]*)" + chr(39))
DEVA = re.compile("[" + chr(0x0900) + "-" + chr(0x097F) + "]")


def windows_for(segs):  # identical to the Kaggle inference worker / build_asr_ft_data.py
    wins, cur = [], []
    for i, s in enumerate(segs):
        if cur:
            w_start = segs[cur[0]]["start"]
            gap = s["start"] - segs[cur[-1]]["end"]
            if s["end"] - w_start > MAX_WIN or (gap >= MIN_CUT_GAP and s["end"] - w_start > 12.0):
                wins.append(cur)
                cur = []
        cur.append(i)
    if cur:
        wins.append(cur)
    out = []
    for k, idx in enumerate(wins):
        s0, e0 = segs[idx[0]]["start"], segs[idx[-1]]["end"]
        prev_end = segs[wins[k - 1][-1]]["end"] if k else 0.0
        next_start = segs[wins[k + 1][0]]["start"] if k + 1 < len(wins) else e0 + PAD
        s0 = max(0.0, max(prev_end, s0 - PAD) if k else s0 - PAD)
        e0 = min(next_start, e0 + PAD) if k + 1 < len(wins) else e0 + PAD
        if e0 - s0 > 30.0:
            e0 = s0 + 30.0
        out.append((s0, e0))
    return out


def recall(rw, hw):
    h = {}
    for w in hw:
        h[w] = h.get(w, 0) + 1
    hit = 0
    for w in rw:
        if h.get(w, 0) > 0:
            h[w] -= 1
            hit += 1
    return hit / max(len(rw), 1)


ct2 = Path(a.ct2)
if not (ct2 / "model.bin").exists():
    print("converting to CTranslate2 int8...", flush=True)
    subprocess.run(["ct2-transformers-converter", "--model", a.model, "--output_dir", str(ct2), "--quantization", "int8",
                    "--copy_files", "tokenizer.json", "preprocessor_config.json", "--force"], check=True)
from faster_whisper import WhisperModel  # noqa: E402

m = WhisperModel(str(ct2), device="cpu", compute_type="int8", cpu_threads=a.threads, num_workers=1)
R = Romanizer.load()
rd = lambda p: {json.loads(l)["file"].replace(".wav", ""): json.loads(l) for l in (ROOT / p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}
portal = {k: v["dialogue"] for k, v in rd("data/otr/test_transcripts.jsonl").items()}
ours = {k: R.text(v.get("dialogue", "")) for k, v in rd("data/otr/asr_test_tx.jsonl").items()}
refdf = pd.read_csv(ROOT / "out/asr_referee.csv", dtype=str).fillna("")
if a.calls == "referee":
    files = [f for f in refdf.file if f in portal and f in ours][: a.n or None]
else:
    cands = sorted((ROOT / "data/otr/recordings_test").glob("*.wav"))[:60]
    files = [p.stem for p, d in sorted(((p, sf.info(str(p)).duration) for p in cands), key=lambda x: abs(x[1] - 137))[: a.n]]
rows, audio_s, compute_s = [], 0.0, 0.0
for f in files:
    path = ROOT / "data/otr/recordings_test" / f"{f}.wav"
    t0 = time.time()
    aud = load(path)
    x = aud.channels[0] if len(aud.channels) == 1 else (aud.channels[0] + aud.channels[1]) / 2
    wins = windows_for([{"start": float(s), "end": float(e)} for s, e in speech_chunks(x, aud.sr)])
    raw, sr = sf.read(str(path), dtype="float32", always_2d=True)
    raw = raw.mean(1)
    raw = resample_poly(raw, 2, 1).astype("float32") if sr == 8000 else raw
    texts = []
    for s0, e0 in wins:
        segs, _ = m.transcribe(raw[int(s0 * 16000):int(e0 * 16000)], language="hi", task="transcribe", beam_size=1,
                               without_timestamps=True, condition_on_previous_text=False, vad_filter=False)
        texts.append(" ".join(s.text.strip() for s in segs))
    compute_s += time.time() - t0
    audio_s += len(raw) / 16000
    hyp = " ".join(texts)
    hyp = R.text(hyp) if DEVA.search(hyp) else hyp
    rows.append((f, hyp))
    print(f"{f}: {len(wins)} windows, {time.time() - t0:.0f} s | {hyp[:120]}", flush=True)
lines = [f"{datetime.now():%d %b %H:%M} fine-tuned Whisper, CTranslate2 int8, {a.threads} CPU threads, {len(rows)} calls "
         f"({a.calls}{' ' + a.tag if a.tag else ''}): {compute_s / audio_s:.2f} min of compute per audio minute"]
w_ft = [jiwer.wer(ac.norm(portal[f]), ac.norm(h) or "x") for f, h in rows if ac.norm(portal[f]).split()]
w_cur = [jiwer.wer(ac.norm(portal[f]), ac.norm(ours[f]) or "x") for f, _ in rows if ac.norm(portal[f]).split()]
lines.append(f"  WER vs Gemini: int8 fine-tune {st.mean(w_ft):.1%} | current transcripts {st.mean(w_cur):.1%} (same calls)")
rec = {k: [] for k in ("ft", "cur", "gem")}
for f, h in rows:
    r = refdf[refdf.file == f]
    if not len(r):
        continue
    rw = ac.norm(" ".join(SEG.findall(r.referee_text.iloc[0])), True).split()
    if len(rw) < 15:
        continue
    rec["ft"].append(recall(rw, ac.norm(h, True).split()))
    rec["cur"].append(recall(rw, ac.norm(ours[f], True).split()))
    rec["gem"].append(recall(rw, ac.norm(portal[f], True).split()))
if rec["ft"]:
    lines.append(f"  referee word recall ({len(rec['ft'])} calls): int8 fine-tune {st.mean(rec['ft']):.3f} | current "
                 f"{st.mean(rec['cur']):.3f} | Gemini {st.mean(rec['gem']):.3f}")
txt = chr(10).join(lines)
print(txt)
with (ROOT / "out/bench_ft_cpu.txt").open("a", encoding="utf-8") as fh:
    fh.write(txt + chr(10))
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + "  CPU check: " + lines[0].split(" ", 3)[-1] + "; " + lines[1].strip() + chr(10))
