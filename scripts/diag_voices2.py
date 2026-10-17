"""Voice fingerprints (WeSpeaker ResNet34 speaker embeddings, ONNX on CPU) for our ASR segments: do the two
speakers of a call separate cleanly, and does "cluster by voice, name the clusters by text" beat the text
classifier alone? Held-out test calls, scored as word role agreement against the portal's Gemini roles.

    python scripts/diag_voices2.py
Also caches embeddings per call in out/voice_emb/<file>.npy for reuse.
"""
from __future__ import annotations

import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from sklearn.cluster import AgglomerativeClustering, KMeans

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from turn_data import label_units, load_calls, units_of  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import TurnLabeller  # noqa: E402

ONNX = hf_hub_download("Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx")
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
IN = sess.get_inputs()[0].name
CACHE = ROOT / "out/voice_emb"
CACHE.mkdir(parents=True, exist_ok=True)
AUDIO = [ROOT / "data/otr/recordings_test", ROOT / "data/otr/recordings_pool"]


def embed_segments(wav: Path, segs: list[dict]) -> np.ndarray:
    y, _ = librosa.load(str(wav), sr=16000, mono=True)
    out = []
    for s in segs:
        a, b = int(float(s["start"]) * 16000), int(float(s["end"]) * 16000)
        if b - a < 16000:                           # under 1 s: widen to 1 s around the segment
            mid = (a + b) // 2
            a, b = max(0, mid - 8000), min(len(y), mid + 8000)
        x = torch.tensor(y[a:b] * 32768.0, dtype=torch.float32).unsqueeze(0)
        if x.shape[1] < 4000:
            x = torch.nn.functional.pad(x, (0, 4000 - x.shape[1]))
        fb = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                                               sample_frequency=16000, window_type="hamming")
        fb = fb - fb.mean(0, keepdim=True)
        e = sess.run(None, {IN: fb.unsqueeze(0).numpy()})[0][0]
        out.append(e / (np.linalg.norm(e) + 1e-9))
    return np.array(out)


R = Romanizer.load()
TL = TurnLabeller.load(romanizer=R)
portal, ours, test_ids = load_calls()
res = Counter()
tot = 0
n = 0
for f in sorted(test_ids):
    wav = next((d / f"{f}.wav" for d in AUDIO if (d / f"{f}.wav").exists()), None)
    if wav is None or f not in ours or f not in portal:
        continue
    segs = [s for s in (ours[f].get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
    if len(segs) < 4:
        continue
    units = units_of(segs, R, False)
    _, pairs = label_units(units, portal[f])
    if not pairs:
        continue
    cp = CACHE / f"{f}.npy"
    E = np.load(cp) if cp.exists() else embed_segments(wav, segs)
    np.save(cp, E)
    texts = [u["text"] for u in units]
    X = TL.vec.transform(__import__("callai.turns", fromlist=["features"]).features(segs, texts))
    P = TL.clf.predict_proba(X)
    ci, ai = TL.classes.index("CANDIDATE"), TL.classes.index("AGENT")
    clf_roles = TL.roles(segs, texts)
    labels = {}
    labels["kmeans"] = KMeans(2, n_init=10, random_state=0).fit_predict(E)
    labels["agglo"] = AgglomerativeClustering(2, metric="cosine", linkage="average").fit_predict(E)
    for name, c in labels.items():
        # oracle naming (upper bound for this clustering)
        best = 0
        for flip in (0, 1):
            m = {0: "CANDIDATE" if flip == 0 else "AGENT", 1: "AGENT" if flip == 0 else "CANDIDATE"}
            best = max(best, sum(1 for i, r in pairs if m[c[i]] == r))
        res[name + " (oracle naming)"] += best
        # realistic: name each cluster by the summed text-classifier log-odds of its segments
        lo = np.log(P[:, ci] + 1e-6) - np.log(P[:, ai] + 1e-6)
        s0, s1 = lo[c == 0].sum(), lo[c == 1].sum()
        m = {0: "CANDIDATE", 1: "AGENT"} if s0 >= s1 else {0: "AGENT", 1: "CANDIDATE"}
        voice_roles = [m[k] for k in c]
        res[name + " + text naming"] += sum(1 for i, r in pairs if voice_roles[i] == r)
        # hybrid: keep the text classifier where it is very sure, else follow the voice cluster
        conf = P.max(1)
        hyb = [clf_roles[i] if conf[i] >= 0.9 else voice_roles[i] for i in range(len(segs))]
        res[name + " hybrid"] += sum(1 for i, r in pairs if hyb[i] == r)
    res["text classifier"] += sum(1 for i, r in pairs if clf_roles[i] == r)
    tot += len(pairs)
    n += 1
    if n % 25 == 0:
        print(f"{n} calls  " + "  ".join(f"{k} {v / tot:.3f}" for k, v in sorted(res.items())), flush=True)
lines = [f"voice fingerprints on {n} held-out calls (word role agreement vs Gemini):"]
lines += [f"  {k:<28s} {v / max(1, tot):.3f}" for k, v in sorted(res.items(), key=lambda kv: -kv[1])]
print(chr(10).join(lines))
(ROOT / "out/voices_eval.txt").write_text(chr(10).join(lines), encoding="utf-8")
best = max((k for k in res if "oracle" not in k), key=lambda k: res[k])
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + f"  Voice fingerprints (CPU), {n} held-out calls: best '{best}' "
             f"{res[best] / max(1, tot):.1%} of words get Gemini's speaker vs text classifier "
             f"{res['text classifier'] / max(1, tot):.1%}." + chr(10))
