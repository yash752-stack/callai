"""Transcribe every OTR recording with the Gemini-tuned Whisper, on one rented GPU.

Self-contained: downloads audio in rounds from the portal URLs, finds speech with the pipeline's own
Silero chunking, groups chunks into the same windows the model was trained on, decodes greedily in
fp16, appends each call as it finishes, and deletes the round's audio before the next. Resumable and
interruption-safe: rerun the same command and it skips what is already in the output file, so a spot
reclaim costs at most one round.

    python run_asr.py --model ./whisper_otr_ft --recordings ./otr_recordings.csv --out ./ft_transcripts.jsonl
    python run_asr.py ... --sets other --limit 500        # a subset, for a timing check first

Output rows: {file, set, windows: [[start, end, text], ...], dialogue, error}
"""
from __future__ import annotations

import argparse
import json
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
ap.add_argument("--model", required=True, help="the fine-tuned model directory")
ap.add_argument("--recordings", required=True, help="otr_recordings.csv: file,url,duration_s,set")
ap.add_argument("--out", default="ft_transcripts.jsonl")
ap.add_argument("--src", default=".", help="directory holding the callai package")
ap.add_argument("--tmp", default="./rec", help="scratch directory for downloaded audio")
ap.add_argument("--sets", default="test,pool_human,other")
ap.add_argument("--limit", type=int, default=0, help="stop after this many calls (0 = all)")
ap.add_argument("--round", type=int, default=300, help="calls downloaded and transcribed per round")
ap.add_argument("--batch", type=int, default=16, help="windows per decode batch")
ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly after this long (0 = no limit)")
ap.add_argument("--overlap", type=float, default=0.0,
                help="seconds of overlap between decode windows; 0 keeps the abutting windows the "
                     "model was trained on. Use it only when training windows were cut the same way.")
a = ap.parse_args()

sys.path.insert(0, a.src)
from callai.audio import load, speech_chunks  # noqa: E402
from callai.windows import stitch  # noqa: E402
from callai.windows import windows_for as overlapped  # noqa: E402

MAX_WIN, MIN_CUT_GAP, PAD = 28.0, 0.8, 0.3      # identical to the training window rules
OUT = Path(a.out)
TMP = Path(a.tmp)
TMP.mkdir(parents=True, exist_ok=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if dev == "cuda" else torch.float32
if dev == "cpu":
    print("WARNING: no GPU visible; this will be far too slow for the full corpus", flush=True)
print(f"device {dev}; loading {a.model}", flush=True)
proc = WhisperProcessor.from_pretrained(a.model)
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()

rec = pd.read_csv(a.recordings)
sel = rec[rec["set"].isin(a.sets.split(","))].copy()
sel["rank"] = (sel["set"] != "test").astype(int)          # held-out calls first, so they can be scored early
sel = sel.sort_values(["rank", "file"]).reset_index(drop=True)
done = set()
if OUT.exists():
    done = {json.loads(l)["file"] for l in OUT.read_text(encoding="utf-8").split(chr(10)) if l.strip()}
todo = [r for r in sel.itertuples() if r.file not in done]
if a.limit:
    todo = todo[: a.limit]
print(f"{len(todo)} calls to do, {len(done)} already in {OUT}, "
      f"{sum(getattr(r, 'duration_s', 0) or 0 for r in todo) / 3600:.0f} audio hours", flush=True)


def fetch(row):
    p = TMP / f"{row.file}.wav"
    if p.exists() and p.stat().st_size > 1000:
        return row, p
    for attempt in range(3):
        try:
            resp = requests.get(row.url, timeout=120)
            resp.raise_for_status()
            p.write_bytes(resp.content)
            return row, p
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return row, None


def windows_for(segs):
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
        s0, s1 = segs[idx[0]]["start"], segs[idx[-1]]["end"]
        prev_end = segs[wins[k - 1][-1]]["end"] if k else 0.0
        next_start = segs[wins[k + 1][0]]["start"] if k + 1 < len(wins) else s1 + PAD
        lo = max(0.0, max(prev_end, s0 - PAD) if k else s0 - PAD)
        hi = min(next_start, s1 + PAD) if k + 1 < len(wins) else s1 + PAD
        out.append((round(lo, 2), round(min(hi, lo + 30.0), 2)))
    return out


def prepare(item):
    row, path = item
    if path is None:
        return row, [], [], "download failed"
    try:
        aud = load(path)
        x = aud.channels[0] if len(aud.channels) == 1 else (aud.channels[0] + aud.channels[1]) / 2
        segs = [{"start": float(s), "end": float(e)} for s, e in speech_chunks(x, aud.sr)]
        wins = (overlapped(segs, a.overlap) if a.overlap else windows_for(segs)) if segs else []
        raw, sr = sf.read(str(path), dtype="float32", always_2d=True)
        raw = raw.mean(1)
        if sr == 8000:
            raw = resample_poly(raw, 2, 1).astype("float32")
        elif sr != 16000:
            raw = resample_poly(raw, 16000, sr).astype("float32")
        feats = [proc.feature_extractor(raw[int(lo * 16000):int(hi * 16000)], sampling_rate=16000,
                                        return_tensors="np").input_features[0] for lo, hi in wins]
        return row, wins, feats, None
    except Exception as e:  # noqa: BLE001
        return row, [], [], repr(e)


def generate(feats):
    texts = []
    for i in range(0, len(feats), a.batch):
        x = torch.tensor(np.stack(feats[i:i + a.batch])).to(dev, dtype)
        with torch.no_grad():
            ids = model.generate(input_features=x, language="hindi", task="transcribe",
                                 max_new_tokens=440, num_beams=1)
        texts += [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
    return texts


t0, n_done, n_win = time.time(), 0, 0
rounds = [todo[i:i + a.round] for i in range(0, len(todo), a.round)]
with OUT.open("a", encoding="utf-8") as fh:
    for ri, chunk in enumerate(rounds):
        if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
            print("time budget reached, stopping cleanly", flush=True)
            break
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(fetch, chunk))
        prepared = [prepare(g) for g in got]
        feats = [f for _, _, fs, _ in prepared for f in fs]
        texts = generate(feats) if feats else []
        k = 0
        for row, wins, fs, err in prepared:
            tx = texts[k:k + len(fs)]
            k += len(fs)
            fh.write(json.dumps({"file": row.file, "set": row.set,
                                 "windows": [[lo, hi, t] for (lo, hi), t in zip(wins, tx)],
                                 "dialogue": (stitch(tx) if a.overlap else " ".join(t for t in tx if t)), "error": err},
                                ensure_ascii=False) + chr(10))
        fh.flush()
        n_done += len(prepared)
        n_win += len(feats)
        shutil.rmtree(TMP, ignore_errors=True)       # the next round re-creates it; keeps the disk flat
        TMP.mkdir(parents=True, exist_ok=True)
        el = (time.time() - t0) / 60
        rate = n_done / max(el, 1e-6)
        left = (len(todo) - n_done) / max(rate, 1e-6)
        print(f"round {ri + 1}/{len(rounds)}: {n_done}/{len(todo)} calls, {n_win} windows, "
              f"{el:.0f} min elapsed, {rate:.1f} calls/min, ~{left:.0f} min left", flush=True)
print(f"finished {n_done} calls in {(time.time() - t0) / 60:.0f} min -> {OUT}", flush=True)
