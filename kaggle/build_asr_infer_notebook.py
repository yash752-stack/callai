"""Kaggle kernel: transcribe every OTR recording with the fine-tuned Whisper (output of yash752/callai-otr-whisper-ft).

Production path, no dependence on earlier transcripts: speech found with the pipeline's own Silero chunking
(callai.audio.speech_chunks, default mode), chunks grouped into windows exactly as for training (<= 28 s, cut only
at pauses >= 0.8 s once a window is 12 s long, 0.3 s padding), window audio read raw and resampled 8k -> 16k as in
training, greedy fp16 decoding. One worker per T4; held-out test calls first so they can be scored early; each
call is written as soon as it is done (a timeout loses nothing).

    python kaggle/build_asr_infer_notebook.py [--n 0]
    cd kaggle/asr_infer && kaggle kernels push -p .
Output: /kaggle/working/ft_transcripts.jsonl  {file, set, windows: [[start, end, text], ...], dialogue, error}
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--slug", default="yash752/callai-otr-whisper-infer")
ap.add_argument("--dataset", default="yash752/callai-asr-input-chunk")
ap.add_argument("--model-kernel", default="yash752/callai-otr-whisper-ft")
ap.add_argument("--n", type=int, default=0, help="limit number of calls (0 = all)")
a = ap.parse_args()

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


WORKER = r'''
import sys, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
sys.path.insert(0, sys.argv[1])
from callai.audio import load, speech_chunks
from transformers import WhisperProcessor, WhisperForConditionalGeneration

MODEL, CALLS, OUT = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
BATCH, BLOCK = 16, 24
MAX_WIN, MIN_CUT_GAP, PAD = 28.0, 0.8, 0.3
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if dev == "cuda" else torch.float32
torch.set_num_threads(2)
proc = WhisperProcessor.from_pretrained(MODEL)
model = WhisperForConditionalGeneration.from_pretrained(MODEL, torch_dtype=dtype).to(dev).eval()
calls = json.loads(CALLS.read_text())
done = set()
if OUT.exists():
    done = {json.loads(l)["file"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [c for c in calls if c["file"] not in done]
print(f"[{dev}] {len(todo)} calls to do ({len(done)} already done)", flush=True)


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
        a, b = segs[idx[0]]["start"], segs[idx[-1]]["end"]
        prev_end = segs[wins[k - 1][-1]]["end"] if k else 0.0
        next_start = segs[wins[k + 1][0]]["start"] if k + 1 < len(wins) else b + PAD
        a = max(0.0, max(prev_end, a - PAD) if k else a - PAD)
        b = min(next_start, b + PAD) if k + 1 < len(wins) else b + PAD
        if b - a > 30.0:
            b = a + 30.0
        out.append((round(a, 2), round(b, 2)))
    return out


def prepare(c):
    try:
        aud = load(c["path"])
        x = aud.channels[0] if len(aud.channels) == 1 else (aud.channels[0] + aud.channels[1]) / 2
        segs = [{"start": float(s), "end": float(e)} for s, e in speech_chunks(x, aud.sr)]
        wins = windows_for(segs) if segs else []
        raw, sr = sf.read(c["path"], dtype="float32", always_2d=True)
        raw = raw.mean(1)
        if sr == 8000:
            raw = resample_poly(raw, 2, 1).astype("float32")
        elif sr != 16000:
            raw = resample_poly(raw, 16000, sr).astype("float32")
        feats = [proc.feature_extractor(raw[int(a * 16000):int(b * 16000)], sampling_rate=16000,
                                        return_tensors="np").input_features[0] for a, b in wins]
        return c, wins, feats, None
    except Exception as e:
        return c, [], [], repr(e)


def generate(feats):
    texts = []
    for i in range(0, len(feats), BATCH):
        x = torch.tensor(np.stack(feats[i:i + BATCH])).to(dev, dtype)
        with torch.no_grad():
            ids = model.generate(input_features=x, language="hindi", task="transcribe", max_new_tokens=440, num_beams=1)
        texts += [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
    return texts


t0, n_done, n_win = time.time(), 0, 0
blocks = [todo[i:i + BLOCK] for i in range(0, len(todo), BLOCK)]
with ThreadPoolExecutor(2) as ex, OUT.open("a", encoding="utf-8") as fh:
    nxt = [ex.submit(prepare, c) for c in blocks[0]] if blocks else []
    for bi in range(len(blocks)):
        cur = [f.result() for f in nxt]
        nxt = [ex.submit(prepare, c) for c in blocks[bi + 1]] if bi + 1 < len(blocks) else []
        feats = [x for _, _, fs, _ in cur for x in fs]
        texts = generate(feats) if feats else []
        k = 0
        for c, wins, fs, err in cur:
            tx = texts[k:k + len(fs)]
            k += len(fs)
            fh.write(json.dumps({"file": c["file"], "set": c.get("set", ""), "windows": [[a, b, t] for (a, b), t in zip(wins, tx)],
                                 "dialogue": " ".join(t for t in tx if t), "error": err}, ensure_ascii=False) + chr(10))
        fh.flush()
        n_done += len(cur)
        n_win += len(feats)
        if bi % 5 == 0 or bi == len(blocks) - 1:
            el = (time.time() - t0) / 60
            print(f"[{dev}] {n_done}/{len(todo)} calls, {n_win} windows, {el:.1f} min, {n_done / max(el, 1e-6):.1f} calls/min", flush=True)
print("[worker] done", flush=True)
'''

md("# callai: transcribe every OTR call with the Whisper fine-tuned toward Gemini (one worker per T4)")
code(f"N = {a.n}   # 0 = all recordings")
code(r"""
import subprocess, sys, os, json, time, shutil
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout)
T0 = time.time()
""")
code(r"""
%%capture --no-stderr
!pip install -q "transformers==4.57.6" silero-vad soundfile scipy
""")
code(r"""
WORK = Path('/kaggle/working/callai_src'); shutil.rmtree(WORK, ignore_errors=True)
shutil.unpack_archive(str(next(Path('/kaggle/input').rglob('callai-src*.zip'))), str(WORK))
MODEL_DIR = next(Path('/kaggle/input').rglob('whisper_otr_ft/config.json')).parent
print('model:', MODEL_DIR, sorted(p.name for p in MODEL_DIR.iterdir()))
""")
code(r"""
import pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
rec = pd.read_csv(next(Path('/kaggle/input').rglob('otr_recordings.csv')))
rec['order'] = (rec['set'] != 'test').astype(int)
rec = rec.sort_values(['order', 'file']).reset_index(drop=True)
if N:
    rec = rec.head(N)
print(len(rec), 'recordings |', rec['set'].value_counts().to_dict(), '| audio hours', round(rec.duration_s.sum() / 3600, 1))
TMP = Path('/kaggle/tmp/rec'); TMP.mkdir(parents=True, exist_ok=True)
def fetch(row):
    p = TMP / f"{row.file}.wav"
    if p.exists() and p.stat().st_size > 1000: return str(p)
    for _ in range(3):
        try:
            r = requests.get(row.url, timeout=120); r.raise_for_status(); p.write_bytes(r.content); return str(p)
        except Exception:
            time.sleep(2)
    return None
with ThreadPoolExecutor(16) as ex:
    paths = list(ex.map(fetch, rec.itertuples()))
rec['path'] = paths
rec = rec[rec.path.notna()]
print(len(rec), 'downloaded in', round((time.time() - T0) / 60, 1), 'min')
""")
code("WORKER_SRC = " + repr(WORKER))
code(r"""
OUTD = Path('/kaggle/working/ft_infer'); OUTD.mkdir(parents=True, exist_ok=True)
(WORK / 'infer_worker.py').write_text(WORKER_SRC)
calls = rec[['file', 'set', 'path']].to_dict('records')
n_gpu = max(1, len([l for l in subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.splitlines() if l.strip()]))
procs = []
for gi in range(n_gpu):
    part = calls[gi::n_gpu]
    cj = OUTD / f'calls_w{gi}.json'; cj.write_text(json.dumps(part))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gi), PYTHONUNBUFFERED='1')
    procs.append(subprocess.Popen([sys.executable, str(WORK / 'infer_worker.py'), str(WORK), str(MODEL_DIR), str(cj), str(OUTD / f'w{gi}.jsonl')],
                                  env=env, stdout=open(OUTD / f'worker_{gi}.log', 'w'), stderr=subprocess.STDOUT))
for p in procs: p.wait()
print('return codes', [p.returncode for p in procs], f'{(time.time() - T0) / 60:.0f} min')
rows = {}
for f in sorted(OUTD.glob('w*.jsonl')):
    for l in f.read_text(encoding='utf-8').splitlines():
        if l.strip():
            r = json.loads(l); rows[r['file']] = r
with open('/kaggle/working/ft_transcripts.jsonl', 'w', encoding='utf-8') as fh:
    for r in rows.values():
        fh.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(rows), 'calls written | errors', sum(1 for r in rows.values() if r.get('error')))
for gi in range(n_gpu):
    print(open(OUTD / f'worker_{gi}.log').read()[-600:])
shutil.rmtree('/kaggle/tmp/rec', ignore_errors=True)
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "asr_infer"
out.mkdir(exist_ok=True)
(out / "callai_whisper_infer.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": a.slug, "title": a.slug.split("/")[1], "code_file": "callai_whisper_infer.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
    "enable_internet": "true", "dataset_sources": [a.dataset], "competition_sources": [],
    "kernel_sources": [a.model_kernel], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_whisper_infer.ipynb", len(CELLS), "cells")
