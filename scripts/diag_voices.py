"""Diagnostic: can simple voice features tell the two speakers apart, and does cutting segments at sentence
punctuation raise the ceiling? Runs on the held-out test calls (audio in data/otr/recordings_test).

    python scripts/diag_voices.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from turn_data import label_units, load_calls, units_of  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402

R = Romanizer.load()
portal, ours, test_ids = load_calls()
AUDIO = ROOT / "data/otr/recordings_test"


def purity(labels, pairs):
    if not pairs:
        return 0, 0
    best = {}
    for u in set(i for i, _ in pairs):
        c = Counter(r for i, r in pairs if i == u)
        best[u] = c.most_common(1)[0][0]
    ok = sum(1 for i, r in pairs if best[i] == r)
    return ok, len(pairs)


def seg_feats(y, sr, segs):
    F = []
    for s in segs:
        a, b = int(float(s["start"]) * sr), int(float(s["end"]) * sr)
        x = y[a:b] if b - a > sr // 10 else y[max(0, a - sr // 10): b + sr // 10]
        if len(x) < 256:
            x = np.pad(x, (0, 256 - len(x)))
        m = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=20, n_fft=256, hop_length=80, n_mels=40, fmax=sr / 2)
        c = librosa.feature.spectral_centroid(y=x, sr=sr, n_fft=256, hop_length=80)
        F.append(np.concatenate([m.mean(1), m.std(1), c.mean(1), [np.log(np.mean(x ** 2) + 1e-9)]]))
    return np.array(F)


tot = {k: [0, 0] for k in ("segment purity", "sentence purity", "kmeans", "gmm")}
n_calls = 0
for f in sorted(test_ids):
    if f not in ours or f not in portal or not (AUDIO / f"{f}.wav").exists():
        continue
    segs = [s for s in (ours[f].get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
    if len(segs) < 4:
        continue
    su = units_of(segs, R, False)
    lab, pairs = label_units(su, portal[f])
    ok, n = purity(lab, pairs)
    tot["segment purity"][0] += ok
    tot["segment purity"][1] += n
    tu = units_of(segs, R, True)
    _, tpairs = label_units(tu, portal[f])
    ok, n = purity(None, tpairs)
    tot["sentence purity"][0] += ok
    tot["sentence purity"][1] += n
    y, sr = librosa.load(str(AUDIO / f"{f}.wav"), sr=8000, mono=True)
    X = StandardScaler().fit_transform(seg_feats(y, sr, segs))
    for name, cl in (("kmeans", KMeans(2, n_init=10, random_state=0)),
                     ("gmm", GaussianMixture(2, covariance_type="diag", random_state=0))):
        try:
            c = cl.fit_predict(X)
        except Exception:  # noqa: BLE001
            continue
        # best mapping of the 2 clusters onto the 2 main roles, scored on aligned words
        best = 0
        for m0 in ("CANDIDATE", "AGENT"):
            m = {0: m0, 1: "AGENT" if m0 == "CANDIDATE" else "CANDIDATE"}
            best = max(best, sum(1 for i, r in pairs if m[c[i]] == r))
        tot[name][0] += best
        tot[name][1] += len(pairs)
    n_calls += 1
print(f"test calls {n_calls}")
for k, (ok, n) in tot.items():
    print(f"  {k:<16s} {ok / max(1, n):.3f} of aligned words")
print("reference: text classifier v1 word role agreement 0.752 (segment purity ceiling 0.892)")
