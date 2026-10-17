"""Speaker roles from words + voice, combined, scored on the held-out test calls.

Signals per ASR segment:
  text   log-odds CANDIDATE vs AGENT from the word/position classifier (callai/turns.py features);
  voice  log-odds from a classifier on the voice fingerprint alone, trained ACROSS calls (the helpline agents are
         a small recurring set of people on call-centre headsets, so "agent-sounding" can be learned globally);
  call   within-call 2-way clustering of the fingerprints, each cluster named by the summed text+voice evidence.
Weights for combining are chosen on a validation slice of the pool calls (never on the test calls): the text and
voice classifiers used there are retrained without that slice so its scores are out-of-sample. The test calls are
scored once at the end. Saves models/turns_voice.pkl and appends the result to out/progress.log.

    python scripts/voice_role_model.py
"""
from __future__ import annotations

import json
import pickle
import random
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from turn_data import jl, label_units, load_calls, units_of  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import features  # noqa: E402
from callai.voices import CACHE  # noqa: E402

R = Romanizer.load()
portal, ours, test_ids = load_calls()
pool_ids = set(jl("data/otr/pool_transcripts.jsonl")) - test_ids


def segs_of(f):
    return [s for s in (ours[f].get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]


def prep(f, need_emb):
    segs = segs_of(f)
    if len(segs) < 2 or f not in portal:
        return None
    E = None
    if need_emb:
        cp = CACHE / f"{f}.npy"
        if not cp.exists():
            return None
        E = np.load(cp)
        if len(E) != len(segs):
            return None
    units = units_of(segs, R, False)
    lab, pairs = label_units(units, portal[f])
    return {"f": f, "segs": segs, "texts": [u["text"] for u in units], "lab": lab, "pairs": pairs, "E": E}


print("preparing calls...", flush=True)
emb_pool = sorted(f for f in pool_ids if f in ours and (CACHE / f"{f}.npy").exists())
random.Random(7).shuffle(emb_pool)
val_ids = set(emb_pool[:300])
vtrain_ids = set(emb_pool[300:])
text_train = [f for f in ours if f in portal and f not in test_ids and f not in val_ids]
C = {f: prep(f, False) for f in text_train}
V = {f: prep(f, True) for f in vtrain_ids | val_ids}
T = {f: prep(f, True) for f in sorted(test_ids) if f in ours}
C = {k: v for k, v in C.items() if v}
V = {k: v for k, v in V.items() if v}
T = {k: v for k, v in T.items() if v}
print(f"text-train calls {len(C)} | voice-train {sum(1 for f in V if f in vtrain_ids)} | val {sum(1 for f in V if f in val_ids)} | test {len(T)}", flush=True)


def train_text(calls):
    Xd, y = [], []
    for c in calls:
        for x, l in zip(features(c["segs"], c["texts"]), c["lab"]):
            if l in ("CANDIDATE", "AGENT"):
                Xd.append(x)
                y.append(l)
    vec = DictVectorizer()
    clf = LogisticRegression(C=2.0, max_iter=2000, n_jobs=-1).fit(vec.fit_transform(Xd), y)
    return vec, clf


def train_voice(calls):
    X, y = [], []
    for c in calls:
        for e, l in zip(c["E"], c["lab"]):
            if l in ("CANDIDATE", "AGENT"):
                X.append(e)
                y.append(l)
    return LogisticRegression(C=1.0, max_iter=3000, n_jobs=-1).fit(np.array(X), y)


def logodds(model_classes, P):
    ci, ai = list(model_classes).index("CANDIDATE"), list(model_classes).index("AGENT")
    return np.log(P[:, ci] + 1e-6) - np.log(P[:, ai] + 1e-6)


def scores(c, tvec, tclf, vclf):
    lt = logodds(tclf.classes_, tclf.predict_proba(tvec.transform(features(c["segs"], c["texts"]))))
    lv = logodds(vclf.classes_, vclf.predict_proba(c["E"])) if c["E"] is not None else np.zeros(len(lt))
    return lt, lv


def decide(c, lt, lv, wv, wc):
    s = lt + wv * lv
    if wc and len(c["segs"]) >= 4:
        k = KMeans(2, n_init=5, random_state=0).fit_predict(c["E"])
        side = np.where(k == 0, 1.0, -1.0) * (1.0 if s[k == 0].sum() >= s[k == 1].sum() else -1.0)
        s = s + wc * side
    return ["CANDIDATE" if v >= 0 else "AGENT" for v in s]


def agreement(calls, roles_of):
    ok = n = 0
    for c in calls:
        r = roles_of(c)
        for i, role in c["pairs"]:
            n += 1
            ok += r[i] == role
    return ok / max(1, n)


# 1) choose weights on the validation slice, with classifiers that never saw it
tvec, tclf = train_text(list(C.values()))
vclf = train_voice([V[f] for f in V if f in vtrain_ids])
val = [V[f] for f in V if f in val_ids]
vs = {c["f"]: scores(c, tvec, tclf, vclf) for c in val}
grid = {}
for wv, wc in product([0, 0.5, 1, 1.5, 2, 3], [0, 0.5, 1, 2, 4]):
    grid[(wv, wc)] = agreement(val, lambda c: decide(c, *vs[c["f"]], wv, wc))
best = max(grid, key=grid.get)
print("validation (word role agreement):", {f"text+{k[0]}voice+{k[1]}cluster": round(v, 3) for k, v in
                                            sorted(grid.items(), key=lambda kv: -kv[1])[:6]})
print(f"best on validation: voice weight {best[0]}, cluster weight {best[1]} -> {grid[best]:.3f} "
      f"(text only {grid[(0, 0)]:.3f})", flush=True)

# 2) final models on everything except the test calls, scored once on the test calls
tvec2, tclf2 = train_text(list(C.values()) + val)
vclf2 = train_voice(list(V.values()))
ts = {c["f"]: scores(c, tvec2, tclf2, vclf2) for c in T.values()}
test = list(T.values())
text_only = agreement(test, lambda c: decide(c, *ts[c["f"]], 0, 0))
voice_only = agreement(test, lambda c: ["CANDIDATE" if v >= 0 else "AGENT" for v in ts[c["f"]][1]])
combined = agreement(test, lambda c: decide(c, *ts[c["f"]], *best))
ceiling = 0
nn = 0
for c in test:
    for u in set(i for i, _ in c["pairs"]):
        roles = [r for i, r in c["pairs"] if i == u]
        ceiling += max(roles.count("CANDIDATE"), roles.count("AGENT"), roles.count("SYSTEM"))
    nn += len(c["pairs"])
lines = [f"test calls {len(test)} (held out; weights picked on {len(val)} validation pool calls)",
         f"  words only            {text_only:.3f}",
         f"  voice only (global)   {voice_only:.3f}",
         f"  words + voice + call  {combined:.3f}   (voice weight {best[0]}, cluster weight {best[1]})",
         f"  ceiling (segment purity) {ceiling / max(1, nn):.3f}"]
print(chr(10).join(lines))
(ROOT / "out/voice_role_eval.txt").write_text(chr(10).join(lines), encoding="utf-8")
(ROOT / "models/turns_voice.pkl").write_bytes(pickle.dumps({"tvec": tvec2, "tclf": tclf2, "vclf": vclf2,
                                                            "wv": best[0], "wc": best[1]}))
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + f"  Speaker turns with voice: {combined:.1%} of words get Gemini's "
             f"speaker on {len(test)} held-out calls (words only {text_only:.1%}, voice only {voice_only:.1%}, "
             f"ceiling {ceiling / max(1, nn):.1%})." + chr(10))
