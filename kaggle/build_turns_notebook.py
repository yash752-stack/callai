"""Kaggle kernel: training data for a better AGENT / CANDIDATE labeller. Each call is split into speech segments
(the package's own Silero chunking) and every segment is decoded with our fine-tuned Whisper (as the portal package
does) and described by voice features (20 MFCC means + stds, log energy, spectral centroid) - the agent's headset
and the caller's phone sound different. Laptop side: scripts/build_turns_v2.py aligns the segments to the portal's
Gemini turns and trains the labeller.
    python kaggle/build_turns_notebook.py && cd kaggle/turns_infer && kaggle kernels push -p .
Inputs: dataset yash752/callai-turns-input (callai-src.zip + calls.csv), model from kernel yash752/callai-otr-whisper-ft.
Output: /kaggle/working/turn_segments.jsonl  {file, set, duration_s, segments: [{start, end, text, feat}], error}
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


WORKER = r'''
import sys, json, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf, torch, librosa
from scipy.signal import resample_poly
sys.path.insert(0, sys.argv[1])
import callai.audio as A
from callai.audio import speech_chunks
from callai.loops import collapse_loops
from transformers import WhisperProcessor, WhisperForConditionalGeneration
MODEL, CALLS, OUT = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
dev = "cuda"; dtype = torch.float16; torch.set_num_threads(1)
_tl = threading.local()
def _silero():
    v = getattr(_tl, "v", None)
    if v is None:
        from silero_vad import get_speech_timestamps, load_silero_vad
        v = _tl.v = (load_silero_vad(), get_speech_timestamps)
    return v
A._silero = _silero; _silero()
proc = WhisperProcessor.from_pretrained(MODEL)
model = WhisperForConditionalGeneration.from_pretrained(MODEL, torch_dtype=dtype).to(dev).eval()
calls = json.loads(CALLS.read_text())
done = set()
if OUT.exists():
    done = {json.loads(l)["file"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [c for c in calls if c["file"] not in done]
def feats(y):
    if len(y) < 1600: y = np.pad(y, (0, 1600 - len(y)))
    m = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20)
    e = float(np.log(np.mean(y ** 2) + 1e-9)); c = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=16000)))
    return [round(float(v), 3) for v in list(m.mean(1)) + list(m.std(1))] + [round(e, 3), round(c / 1000, 3)]
def prepare(c):
    try:
        raw, sr = sf.read(c["path"], dtype="float32", always_2d=True); x = raw.mean(1); dur = len(x) / sr
        x16 = resample_poly(x, 2, 1).astype("float32") if sr == 8000 else (resample_poly(x, 16000, sr).astype("float32") if sr != 16000 else x)
        segs = speech_chunks(A.normalise(x16), 16000)
        audio = [x16[int(s * 16000):int(e * 16000)] for s, e in segs]
        return c, segs, audio, [feats(y) for y in audio], dur, None
    except Exception as e:
        return c, [], [], [], 0.0, repr(e)
def decode(audio):
    out = []
    for i in range(0, len(audio), 32):
        fe = proc.feature_extractor(audio[i:i + 32], sampling_rate=16000, return_tensors="pt", device=dev)
        with torch.no_grad():
            ids = model.generate(input_features=fe.input_features.to(dev, dtype), language="hindi", task="transcribe", max_new_tokens=220, num_beams=1)
        out += [collapse_loops(t.strip()) for t in proc.batch_decode(ids, skip_special_tokens=True)]
    return out
t0 = time.time(); n = 0
blocks = [todo[i:i + 24] for i in range(0, len(todo), 24)]
with ThreadPoolExecutor(3) as ex, OUT.open("a", encoding="utf-8") as fh:
    nxt = [ex.submit(prepare, c) for c in blocks[0]] if blocks else []
    for bi in range(len(blocks)):
        cur = [f.result() for f in nxt]
        nxt = [ex.submit(prepare, c) for c in blocks[bi + 1]] if bi + 1 < len(blocks) else []
        audio = [y for _, _, au, _, _, _ in cur for y in au]
        texts = decode(audio) if audio else []
        k = 0
        for c, segs, au, fs, dur, err in cur:
            tx = texts[k:k + len(au)]; k += len(au)
            fh.write(json.dumps({"file": c["file"], "set": c["set"], "duration_s": round(dur, 1), "error": err,
                                 "segments": [{"start": round(s, 2), "end": round(e, 2), "text": t, "feat": f}
                                              for (s, e), t, f in zip(segs, tx, fs)]}, ensure_ascii=False) + "\n")
        fh.flush(); n += len(cur)
        if bi % 10 == 0:
            print(f"{n}/{len(todo)} calls, {(time.time() - t0) / 60:.1f} min", flush=True)
print("[worker] done", flush=True)
'''

md("# callai: per-segment Whisper text + voice features for the AGENT/CANDIDATE labeller")
code(r"""
import subprocess, sys, os, json, time, shutil
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout)
T0 = time.time()
""")
code(r"""
%%capture --no-stderr
!pip install -q "transformers==4.57.6" silero-vad soundfile scipy librosa
""")
code(r"""
WORK = Path('/kaggle/working/callai_src'); shutil.rmtree(WORK, ignore_errors=True)
shutil.copytree(next(q for q in Path('/kaggle/input').rglob('callai/audio.py') if 'turns-input' in str(q)).parent, WORK / 'callai')
MODEL_DIR = next(Path('/kaggle/input').rglob('whisper_otr_ft/config.json')).parent
print('model:', MODEL_DIR)
""")
code(r"""
import pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
rec = pd.read_csv(next(q for q in Path('/kaggle/input').rglob('calls.csv') if 'turns-input' in str(q)))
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
    rec['path'] = list(ex.map(fetch, rec.itertuples()))
rec = rec[rec.path.notna()]
print(len(rec), 'downloaded in', round((time.time() - T0) / 60, 1), 'min', rec['set'].value_counts().to_dict())
""")
code("WORKER_SRC = " + repr(WORKER))
code(r"""
OUTD = Path('/kaggle/working/turns'); OUTD.mkdir(parents=True, exist_ok=True)
(WORK / 'turns_worker.py').write_text(WORKER_SRC)
calls = rec[['file', 'set', 'path']].to_dict('records')
n_gpu = max(1, len([l for l in subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.splitlines() if l.strip()]))
procs = []
for gi in range(n_gpu):
    cj = OUTD / f'calls_w{gi}.json'; cj.write_text(json.dumps(calls[gi::n_gpu]))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gi), PYTHONUNBUFFERED='1')
    procs.append(subprocess.Popen([sys.executable, str(WORK / 'turns_worker.py'), str(WORK), str(MODEL_DIR), str(cj), str(OUTD / f'w{gi}.jsonl')],
                                  env=env, stdout=open(OUTD / f'worker_{gi}.log', 'w'), stderr=subprocess.STDOUT))
for p in procs: p.wait()
print('return codes', [p.returncode for p in procs], f'{(time.time() - T0) / 60:.0f} min')
n = 0
with open('/kaggle/working/turn_segments.jsonl', 'w', encoding='utf-8') as fh:
    for f in sorted(OUTD.glob('w*.jsonl')):
        for l in f.read_text(encoding='utf-8').splitlines():
            if l.strip(): fh.write(l + '\n'); n += 1
print(n, 'calls written')
for gi in range(n_gpu): print(open(OUTD / f'worker_{gi}.log').read()[-500:])
shutil.rmtree('/kaggle/tmp/rec', ignore_errors=True)
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "turns_infer"
out.mkdir(exist_ok=True)
(out / "callai_turns_infer.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "yash752/callai-turns-infer", "title": "callai-turns-infer", "code_file": "callai_turns_infer.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
    "enable_internet": "true", "dataset_sources": ["yash752/callai-turns-input"], "competition_sources": [],
    "kernel_sources": ["yash752/callai-otr-whisper-ft"], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_turns_infer.ipynb", len(CELLS), "cells")
