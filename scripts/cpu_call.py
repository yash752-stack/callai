"""Label a call on the CPU alone: no GPU, no llama-server, no network.

Uses the model scripts/cpu_train.py saved. On the 300 held-out calls this path reaches 0.769 group
accuracy against Gemini's 0.679, and it is calibrated: at confidence >= 0.70 it covers 40% of calls
at 0.965 accuracy, which is the auto-answer gate.

    python scripts/cpu_call.py --last                  # the newest recording in data/live
    python scripts/cpu_call.py --wav data/live/x.wav
    python scripts/cpu_call.py --text "form submit nahi ho raha"    # skip speech recognition

Speech recognition on the CPU runs at roughly real time, so a two-minute call takes about two
minutes. Classification itself is milliseconds.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")       # everything needed is cached; never wait on the network
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix, hstack  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

MODEL = ROOT / "models/otr_cpu_group.joblib"

ap = argparse.ArgumentParser()
ap.add_argument("--wav")
ap.add_argument("--last", action="store_true", help="use the newest recording in data/live")
ap.add_argument("--text", help="classify this transcript directly, no speech recognition")
ap.add_argument("--top", type=int, default=3)
a = ap.parse_args()

if not MODEL.exists():
    raise SystemExit(f"{MODEL} not found - run:  python scripts/cpu_train.py")
M = joblib.load(MODEL)

text = a.text
if text is None:
    path = Path(a.wav) if a.wav else None
    if a.last or path is None:
        wavs = sorted((ROOT / "data/live").glob("*.wav"), key=lambda f: f.stat().st_mtime)
        if not wavs:
            raise SystemExit("no recordings in data/live - record one with scripts/record_call.py")
        path = wavs[-1]
    print(f"transcribing {path.name} on the CPU (about real time)...", flush=True)
    from callai import audio as A
    from callai.asr import make_asr

    res = make_asr("qwen").transcribe(A.load(path))
    text = " ".join(s.text for s in res.segments) if hasattr(res, "segments") else str(res)
    print(f"\nTRANSCRIPT\n{'-' * 78}\n{text}\n", flush=True)

from callai.retrieve import ExamplePool  # noqa: E402

vec = np.asarray(ExamplePool([text], ["x"], [""]).emb, dtype=np.float32)
X = hstack([csr_matrix(vec * M["emb_scale"]), M["vc"].transform([text]), M["vw"].transform([text])]).tocsr()
classes = np.array(M["classes"])
ci = {c: i for i, c in enumerate(classes)}

P = M["clf"].predict_proba(X)[0]
K = np.zeros(len(classes), dtype=np.float32)       # neighbour votes, rank-weighted, same as training
sims = M["knn_emb"] @ vec[0]
for j, i in enumerate(np.argsort(-sims)[:10]):
    g = M["knn_labels"][i]
    if g in ci:
        K[ci[g]] += 1.0 / (1 + j)
K = K / K.sum() if K.sum() else K
w_lr, _, w_knn = M["weights"]
mix = w_lr * P + w_knn * K
mix = mix / mix.sum()

order = np.argsort(-mix)[: a.top]
best = classes[order[0]]
conf = float(mix[order[0]])
print(f"{'-' * 78}\nRESULT (CPU only)\n{'-' * 78}")
print(f"group        : {M['names'].get(best, best)}  ({best})")
print(f"confidence   : {conf:.2f}   {'auto-answer' if conf >= 0.70 else 'send to a person'}")
print(f"nearest calls: {', '.join(M['knn_labels'][i] for i in np.argsort(-sims)[:3])}")
print("alternatives :")
for i in order[1:]:
    print(f"   {mix[i]:.2f}  {M['names'].get(classes[i], classes[i])}")
print("-" * 78)
