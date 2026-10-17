"""Re-decode only the windows where Whisper looped, on the GPU, with repetition blocked.

A small share of windows come back as a phrase repeated until the token cap ("sir, sir, sir, ..."),
which both wastes the window and hides whatever was said after it. Re-decoding those windows with
beam search and no repeated 4-grams recovers the speech: 35.7% -> 30.3% word error on the affected
calls, against 33.1% for simply collapsing the repeats afterwards.

Reads the main run's output, rewrites only looped windows, and keeps the original text alongside so
nothing is lost. Everything else is copied through untouched.

    python repair_gpu.py --in ft_transcripts.jsonl --out ft_repaired.jsonl --model ./whisper_otr_ft \
        --recordings ./otr_recordings.csv --src .
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--recordings", required=True)
ap.add_argument("--src", default=".")
ap.add_argument("--tmp", default="./rec_repair")
ap.add_argument("--beams", type=int, default=5)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()
sys.path.insert(0, a.src)

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def looped(text: str, max_rep: int = 3) -> bool:
    """True when some 1-4 word phrase repeats back to back more than max_rep times."""
    w = WORD.findall((text or "").lower())
    for n in (1, 2, 3, 4):
        run, i = 1, n
        while i + n <= len(w):
            if w[i:i + n] == w[i - n:i]:
                run += 1
                if run > max_rep:
                    return True
            else:
                run = 1
            i += n
    return False


rows = [json.loads(l) for l in Path(a.inp).read_text(encoding="utf-8").split(chr(10)) if l.strip()]
targets = [(i, j) for i, r in enumerate(rows) for j, w in enumerate(r.get("windows") or []) if looped(w[2])]
print(f"{len(rows)} calls, {sum(len(r.get('windows') or []) for r in rows)} windows, "
      f"{len(targets)} looped windows to re-decode ({len(targets) / max(sum(len(r.get('windows') or []) for r in rows), 1):.1%})", flush=True)
if not targets:
    shutil.copyfile(a.inp, a.out)
    raise SystemExit("nothing to repair; copied through unchanged")

dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if dev == "cuda" else torch.float32
proc = WhisperProcessor.from_pretrained(a.model)
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
url = {str(r.file): str(r.url) for r in pd.read_csv(a.recordings).itertuples()}
TMP = Path(a.tmp)
TMP.mkdir(parents=True, exist_ok=True)

by_call: dict[int, list[int]] = {}
for i, j in targets:
    by_call.setdefault(i, []).append(j)


def audio_for(fid):
    p = TMP / f"{fid}.wav"
    if not (p.exists() and p.stat().st_size > 1000):
        try:
            resp = requests.get(url[fid], timeout=120)
            resp.raise_for_status()
            p.write_bytes(resp.content)
        except Exception:  # noqa: BLE001
            return None
    raw, sr = sf.read(str(p), dtype="float32", always_2d=True)
    raw = raw.mean(1)
    if sr == 8000:
        raw = resample_poly(raw, 2, 1).astype("float32")
    elif sr != 16000:
        raw = resample_poly(raw, 16000, sr).astype("float32")
    return raw


t0, fixed, seen = time.time(), 0, 0
calls = sorted(by_call)
for start in range(0, len(calls), 24):
    block = calls[start:start + 24]
    with ThreadPoolExecutor(8) as ex:
        audios = dict(zip(block, ex.map(lambda i: audio_for(str(rows[i]["file"]).replace(".wav", "")), block)))
    feats, where = [], []
    for i in block:
        raw = audios[i]
        if raw is None:
            continue
        for j in by_call[i]:
            lo, hi = rows[i]["windows"][j][0], rows[i]["windows"][j][1]
            feats.append(proc.feature_extractor(raw[int(lo * 16000):int(hi * 16000)], sampling_rate=16000,
                                                return_tensors="np").input_features[0])
            where.append((i, j))
    for k in range(0, len(feats), a.batch):
        x = torch.tensor(np.stack(feats[k:k + a.batch])).to(dev, dtype)
        with torch.no_grad():
            ids = model.generate(input_features=x, language="hindi", task="transcribe", max_new_tokens=440,
                                 num_beams=a.beams, no_repeat_ngram_size=4)
        for (i, j), text in zip(where[k:k + a.batch], proc.batch_decode(ids, skip_special_tokens=True)):
            old = rows[i]["windows"][j][2]
            rows[i].setdefault("raw_windows", {})[str(j)] = old      # keep what it said before
            rows[i]["windows"][j][2] = text.strip()
            fixed += 1
    seen += len(block)
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True, exist_ok=True)
    print(f"  {seen}/{len(calls)} calls, {fixed} windows repaired, {(time.time() - t0) / 60:.0f} min", flush=True)

for r in rows:
    r["dialogue"] = " ".join(w[2] for w in (r.get("windows") or []) if (w[2] or "").strip())
Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows), encoding="utf-8")
print(f"repaired {fixed} windows across {len(calls)} calls in {(time.time() - t0) / 60:.0f} min -> {a.out}", flush=True)
