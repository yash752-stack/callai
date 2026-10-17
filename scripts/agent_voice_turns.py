"""Do the agents' own voice prints (agent names from the new callers file) improve CANDIDATE/AGENT labels?

Same setup and splits as scripts/voice_role_model.py (text classifier + global voice classifier + within-call
2-way clustering; weights picked on 300 validation pool calls; scored once on the held-out test calls), plus two
voice-print features per segment, added to the voice classifier's input:
  a_any    highest cosine similarity to any of the 14 agents' voice prints;
  a_known  similarity to the print of the agent who took this call (from data/otr/callers_linked.csv), or
           a_any when the agent is unknown.
Voice prints = mean fingerprint of the segments Gemini attributes to AGENT, averaged per agent over their linked
calls. Test calls never contribute to a print; any other call's own segments are left out of the print it is
compared with (leave-one-call-out), so the features are never scored on data they were built from.

    python scripts/agent_voice_turns.py
Writes out/agent_voice_eval.txt and appends a line to out/progress.log.
"""
from __future__ import annotations

import random
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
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
lk = pd.read_csv(ROOT / "data/otr/callers_linked.csv", dtype=str).fillna("")
lk = lk[(lk.which == "latest") & (lk.status == "Received") & (lk.file != "") & (~lk.agent.isin(["", "Admin"]))]
agent_of = dict(zip(lk.file, lk.agent))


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
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    units = units_of(segs, R, False)
    lab, pairs = label_units(units, portal[f])
    return {"f": f, "segs": segs, "texts": [u["text"] for u in units], "lab": lab, "pairs": pairs, "E": E}


print("preparing calls...", flush=True)
emb_pool = sorted(f for f in pool_ids if f in ours and (CACHE / f"{f}.npy").exists())
random.Random(7).shuffle(emb_pool)
val_ids = set(emb_pool[:300])
vtrain_ids = set(emb_pool[300:])
text_train = [f for f in ours if f in portal and f not in test_ids and f not in val_ids]
enrol_ids = {f for f in agent_of if f in ours and f not in test_ids and (CACHE / f"{f}.npy").exists()}
C = {f: prep(f, False) for f in text_train}
V = {f: prep(f, True) for f in vtrain_ids | val_ids | enrol_ids}
T = {f: prep(f, True) for f in sorted(test_ids) if f in ours}
C = {k: v for k, v in C.items() if v}
V = {k: v for k, v in V.items() if v}
T = {k: v for k, v in T.items() if v}

# agent voice prints: per call, mean of AGENT-labelled segment fingerprints; per agent, sum over calls
call_vec = {}
for f in enrol_ids:
    c = V.get(f)
    if not c:
        continue
    idx = [i for i, l in enumerate(c["lab"]) if l == "AGENT"]
    if len(idx) >= 2:
        v = c["E"][idx].mean(0)
        call_vec[f] = v / (np.linalg.norm(v) + 1e-9)
agents = sorted({agent_of[f] for f in call_vec})
A = {a: i for i, a in enumerate(agents)}
S = np.zeros((len(agents), call_vec[next(iter(call_vec))].shape[0]))
N = np.zeros(len(agents))
for f, v in call_vec.items():
    S[A[agent_of[f]]] += v
    N[A[agent_of[f]]] += 1
print(f"text-train {len(C)} | voice calls {len(V)} | test {len(T)} | voice prints: {len(agents)} agents from "
      f"{len(call_vec)} calls (calls per agent {int(N.min())}-{int(N.max())})", flush=True)


def agent_feats(c):
    Ssum, Nn = S.copy(), N.copy()
    f = c["f"]
    if f in call_vec:                      # leave this call out of its own agent's print
        Ssum[A[agent_of[f]]] -= call_vec[f]
        Nn[A[agent_of[f]]] -= 1
    cent = Ssum / np.maximum(Nn, 1)[:, None]
    cent = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9)
    sims = c["E"] @ cent.T
    a_any = sims.max(1)
    a_known = sims[:, A[agent_of[f]]] if f in agent_of and agent_of[f] in A else a_any
    return np.stack([a_any, a_known], 1)


def vin(c, use_agent):
    return np.hstack([c["E"], agent_feats(c)]) if use_agent else c["E"]


def train_text(calls):
    Xd, y = [], []
    for c in calls:
        for x, l in zip(features(c["segs"], c["texts"]), c["lab"]):
            if l in ("CANDIDATE", "AGENT"):
                Xd.append(x)
                y.append(l)
    vec = DictVectorizer()
    return vec, LogisticRegression(C=2.0, max_iter=2000, n_jobs=-1).fit(vec.fit_transform(Xd), y)


def train_voice(calls, use_agent):
    X, y = [], []
    for c in calls:
        for e, l in zip(vin(c, use_agent), c["lab"]):
            if l in ("CANDIDATE", "AGENT"):
                X.append(e)
                y.append(l)
    return LogisticRegression(C=1.0, max_iter=3000, n_jobs=-1).fit(np.array(X), y)


def logodds(classes, P):
    ci, ai = list(classes).index("CANDIDATE"), list(classes).index("AGENT")
    return np.log(P[:, ci] + 1e-6) - np.log(P[:, ai] + 1e-6)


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


tvec, tclf = train_text(list(C.values()))
val = [V[f] for f in V if f in val_ids]
vtrain = [V[f] for f in V if f not in val_ids]
tvec2, tclf2 = train_text(list(C.values()) + val)
test = list(T.values())
known = [c for c in test if c["f"] in agent_of]
lines = [f"Agent voice prints for speaker turns: {len(agents)} agents, prints from {len(call_vec)} linked calls "
         f"(new callers file); {len(test)} held-out test calls, {len(known)} with a known agent.", ""]
res = {}
for use_agent in (False, True):
    name = "text + voice + call, with agent prints" if use_agent else "text + voice + call (current)"
    vclf = train_voice(vtrain, use_agent)
    lt_v = {c["f"]: logodds(tclf.classes_, tclf.predict_proba(tvec.transform(features(c["segs"], c["texts"])))) for c in val}
    lv_v = {c["f"]: logodds(vclf.classes_, vclf.predict_proba(vin(c, use_agent))) for c in val}
    grid = {(wv, wc): agreement(val, lambda c: decide(c, lt_v[c["f"]], lv_v[c["f"]], wv, wc))
            for wv, wc in product([0.5, 1, 1.5, 2, 3, 4], [0, 0.5, 1, 2, 4])}
    best = max(grid, key=grid.get)
    vclf2 = train_voice(vtrain + val, use_agent)
    lt_t = {c["f"]: logodds(tclf2.classes_, tclf2.predict_proba(tvec2.transform(features(c["segs"], c["texts"])))) for c in test}
    lv_t = {c["f"]: logodds(vclf2.classes_, vclf2.predict_proba(vin(c, use_agent))) for c in test}
    comb = agreement(test, lambda c: decide(c, lt_t[c["f"]], lv_t[c["f"]], *best))
    comb_k = agreement(known, lambda c: decide(c, lt_t[c["f"]], lv_t[c["f"]], *best))
    comb_u = agreement([c for c in test if c["f"] not in agent_of], lambda c: decide(c, lt_t[c["f"]], lv_t[c["f"]], *best))
    vo = agreement(test, lambda c: ["CANDIDATE" if v >= 0 else "AGENT" for v in lv_t[c["f"]]])
    res[name] = comb
    lines.append(f"{name:42s} test {comb:.3f} | known-agent calls {comb_k:.3f} | unknown {comb_u:.3f} | "
                 f"voice alone {vo:.3f} | validation {grid[best]:.3f} (voice w {best[0]}, cluster w {best[1]})")
txt = chr(10).join(lines)
(ROOT / "out/agent_voice_eval.txt").write_text(txt + chr(10), encoding="utf-8")
print(txt)
base, new = res["text + voice + call (current)"], res["text + voice + call, with agent prints"]
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + f"  Speaker turns with agent voice prints (new callers file): {new:.1%} "
             f"vs {base:.1%} without, on {len(test)} held-out calls." + chr(10))
