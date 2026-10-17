"""Stage 'whisper': transcribe the recordings with our fine-tuned Whisper on the GPU - the same pipeline as the Kaggle
inference kernel (kaggle/build_asr_infer_notebook.py): Silero speech chunks -> windows <= 28 s cut at pauses,
8k -> 16k, greedy fp16 batch decoding, repetition loops collapsed per window (callai.loops.collapse_loops).
Faster than v1 on a 4-core box (v1 was CPU-bound at 72x real time, GPU 24-42% busy): each file is read and
resampled once (v1 did it twice), the log-mel features are computed on the GPU in batches (v1: CPU, per window),
4 preparing threads and 48 calls per GPU round. Same maths, same output format; resumable (done calls skipped).
    python box\\transcribe.py --calls C:\\otr\\calls.csv --rec C:\\otr\\rec --model C:\\otr\\models\\whisper_otr_ft
                              --work C:\\otr\\work [--limit N] [--allow-cpu]
Writes <work>\\whisper.jsonl (one line per call) and <work>\\whisper.done at the end.
"""
import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import callai.audio as A  # noqa: E402
from callai.audio import speech_chunks  # noqa: E402
from callai.loops import collapse_loops  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--calls", required=True)
ap.add_argument("--rec", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=48, help="windows per GPU generate call")
ap.add_argument("--block", type=int, default=48, help="calls prepared per GPU round")
ap.add_argument("--threads", type=int, default=4, help="CPU threads preparing audio (read, resample, VAD)")
ap.add_argument("--allow-cpu", action="store_true", help="smoke tests only")
a = ap.parse_args()

MAX_WIN, MIN_CUT_GAP, PAD = 28.0, 0.8, 0.3
if not torch.cuda.is_available() and not a.allow_cpu:
    sys.exit("no CUDA GPU visible to torch: stop (check nvidia-smi and the torch install)")
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if dev == "cuda" else torch.float32
torch.set_num_threads(1)

# Silero keeps its recurrent state inside the model object: one model per preparing thread (sharing one between
# threads mixes their states). Failing here beats silently falling back to the energy VAD.
_tl = threading.local()


def _silero_per_thread():
    v = getattr(_tl, "v", None)
    if v is None:
        from silero_vad import get_speech_timestamps, load_silero_vad
        v = _tl.v = (load_silero_vad(), get_speech_timestamps)
    return v


A._silero = _silero_per_thread
_silero_per_thread()

proc = WhisperProcessor.from_pretrained(a.model)
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
rec, work = Path(a.rec), Path(a.work)
work.mkdir(parents=True, exist_ok=True)
OUT = work / "whisper.jsonl"
calls = list(csv.DictReader(Path(a.calls).open(encoding="utf-8")))
if a.limit:
    calls = calls[:a.limit]
done = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        try:
            done.add(json.loads(line)["file"])
        except Exception:  # noqa: BLE001 - a half-written last line: that call is simply done again
            pass
print(f"[{dev}] {len(calls)} calls, {len(done)} already transcribed", flush=True)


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
        a_, b = segs[idx[0]]["start"], segs[idx[-1]]["end"]
        prev_end = segs[wins[k - 1][-1]]["end"] if k else 0.0
        next_start = segs[wins[k + 1][0]]["start"] if k + 1 < len(wins) else b + PAD
        a_ = max(0.0, max(prev_end, a_ - PAD) if k else a_ - PAD)
        b = min(next_start, b + PAD) if k + 1 < len(wins) else b + PAD
        if b - a_ > 30.0:
            b = a_ + 30.0
        out.append((round(a_, 2), round(b, 2)))
    return out


def prepare(c):
    """One read + one resample: the raw 16 kHz signal feeds Whisper, its RMS-normalised copy feeds the VAD
    (what callai.audio.load gave v1 for these mono recordings)."""
    path = rec / f"{c['file']}.wav"
    try:
        raw, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = raw.mean(1)
        dur = len(x) / sr
        if sr == 8000:
            x16 = resample_poly(x, 2, 1).astype("float32")
        elif sr != 16000:
            x16 = resample_poly(x, 16000, sr).astype("float32")
        else:
            x16 = x
        segs = [{"start": float(s), "end": float(e)} for s, e in speech_chunks(A.normalise(x16), 16000)]
        wins = windows_for(segs) if segs else []
        return c, wins, [x16[int(s * 16000):int(e * 16000)] for s, e in wins], dur, None
    except Exception as e:  # noqa: BLE001 - recorded per call, the run goes on
        return c, [], [], 0.0, repr(e)


def generate(audio):
    texts = []
    for i in range(0, len(audio), a.batch):
        fe = proc.feature_extractor(audio[i:i + a.batch], sampling_rate=16000, return_tensors="pt", device=dev)
        x = fe.input_features.to(dev, dtype)                  # log-mel computed on the GPU, batched
        with torch.no_grad():
            ids = model.generate(input_features=x, language="hindi", task="transcribe", max_new_tokens=440, num_beams=1)
        texts += [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
    return texts


t0, n_done, n_win, audio_s = time.time(), 0, 0, 0.0
with ThreadPoolExecutor(a.threads) as ex, OUT.open("a", encoding="utf-8") as fh:
    while True:
        dl_finished = (work / "download.done").exists()
        ready = [c for c in calls if c["file"] not in done and (rec / f"{c['file']}.wav").exists()]
        if not ready:
            if dl_finished:
                break
            time.sleep(10)
            continue
        blocks = [ready[i:i + a.block] for i in range(0, len(ready), a.block)]
        nxt = [ex.submit(prepare, c) for c in blocks[0]]
        for bi in range(len(blocks)):
            cur = [f.result() for f in nxt]                       # prepare the next block while the GPU works
            nxt = [ex.submit(prepare, c) for c in blocks[bi + 1]] if bi + 1 < len(blocks) else []
            audio = [w for _, _, ws, _, _ in cur for w in ws]
            texts = generate(audio) if audio else []
            k = 0
            for c, wins, ws, dur, err in cur:
                tx = texts[k:k + len(ws)]
                k += len(ws)
                fh.write(json.dumps({
                    "file": c["file"], "duration_s": round(dur, 1),
                    "windows": [[s, e, t] for (s, e), t in zip(wins, tx)],
                    "dialogue_raw": " ".join(t for t in tx if t),
                    "dialogue": " ".join(collapse_loops(t) for t in tx if t.strip()),   # loops collapsed per window
                    "error": err}, ensure_ascii=False) + "\n")
                done.add(c["file"])
                audio_s += dur
            fh.flush()
            n_done += len(cur)
            n_win += len(audio)
            el = (time.time() - t0) / 60
            print(f"[{dev}] {len(done)}/{len(calls)} calls, {n_win} windows, {el:.1f} min, "
                  f"{n_done / max(el, 1e-6):.1f} calls/min, {audio_s / 60 / max(el, 1e-6):.0f}x real time", flush=True)
(work / "whisper.done").write_text(f"{len(done)} calls", encoding="utf-8")
print(f"[whisper] done: {len(done)} calls in {(time.time() - t0) / 60:.1f} min", flush=True)
