"""Did our transcript carry the same context as Gemini's? Three checks on the 300 held-out calls.

Each check runs the SAME tool on our transcript and on Gemini's transcript of that call, and counts agreement:

    1. issue group  - the CPU classifier (models/otr_cpu_group.joblib) gives the same resolution group;
    2. KB case      - the reply bot's KB lookup (models/kb_bot_index.npz) picks the same case from the opening
                      of the call, which is what decides what the bot would say;
    3. meaning      - our transcript's embedding is closest to Gemini's transcript of the SAME call out of all 300
                      (top-1), with the mean same-call similarity against a random-pair baseline as the anchor.

Speaker tags are removed from Gemini's text so both sides are plain transcripts.

    python scripts/context_agreement.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.loops import collapse_loops  # noqa: E402
from callai.retrieve import ExamplePool  # noqa: E402
from callai.windows import stitch  # noqa: E402

TAG = re.compile(r"(?m)^\s*[A-Z][A-Za-z ]{0,15}:\s*")


def jl(p):
    return {json.loads(x)["file"].replace(".wav", ""): json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()}


def from_windows(p):
    d = pd.read_csv(p, dtype={"file": str}).fillna("")
    return {f: stitch([collapse_loops(str(x)) for x in g.sort_values("win").text]) for f, g in d.groupby("file")}


gem = {f: " ".join(TAG.sub(" ", r["dialogue"]).split()) for f, r in jl(ROOT / "data/otr/test_transcripts.jsonl").items()}
systems = {"v3 (new)": from_windows(ROOT / "aws/v3_test_predictions.csv"),
           "v1 (current)": from_windows(ROOT / "out/kaggle_whisper_ft/test_predictions.csv")}
files = sorted(set(gem).intersection(*systems.values()))
files = [f for f in files if len(gem[f].split()) >= 20]
print(f"{len(files)} held-out calls with Gemini, v3 and v1 transcripts", flush=True)


def emb(texts):
    return np.asarray(ExamplePool(texts, ["x"] * len(texts), [""] * len(texts)).emb, dtype=np.float32)


M = joblib.load(ROOT / "models/otr_cpu_group.joblib")
classes = np.array(M["classes"])
ci = {c: i for i, c in enumerate(classes)}


def group(texts, vecs):
    X = hstack([csr_matrix(vecs * M["emb_scale"]), M["vc"].transform(texts), M["vw"].transform(texts)]).tocsr()
    P = M["clf"].predict_proba(X)
    out = []
    for k in range(len(texts)):
        K = np.zeros(len(classes), dtype=np.float32)
        for j, i in enumerate(np.argsort(-(M["knn_emb"] @ vecs[k]))[:10]):
            g = M["knn_labels"][i]
            if g in ci:
                K[ci[g]] += 1.0 / (1 + j)
        K = K / K.sum() if K.sum() else K
        w_lr, _, w_knn = M["weights"]
        out.append(classes[int(np.argmax(w_lr * P[k] + w_knn * K))])
    return out


kb_emb = np.load(ROOT / "models/kb_bot_index.npz")["emb"]
kb_items = json.loads((ROOT / "models/kb_bot_rows.json").read_text(encoding="utf-8"))


def kb_case(vecs):
    out = []
    for v in vecs:
        top = np.argsort(-(kb_emb @ v))[:8]
        vote = Counter()
        for j in top:
            vote[kb_items[int(j)]["case"]] += float(kb_emb[int(j)] @ v)
        out.append(vote.most_common(1)[0][0])
    return out


def opening(t):
    return " ".join(t.split()[:60])


G_full = emb([gem[f] for f in files])
G_open = emb([opening(gem[f]) for f in files])
g_group, g_case = group([gem[f] for f in files], G_full), kb_case(G_open)
rng = np.random.default_rng(0)
lines = [f"Same context as Gemini, {len(files)} held-out calls (higher is better)", ""]
lines.append(f"  {'system':14s} {'issue group':>12s} {'KB case':>9s} {'meaning top-1':>14s} {'similarity':>11s} {'random pair':>12s}")
for name, tx in systems.items():
    S_full = emb([tx[f] for f in files])
    S_open = emb([opening(tx[f]) for f in files])
    grp = np.mean([a == b for a, b in zip(group([tx[f] for f in files], S_full), g_group)])
    case = np.mean([a == b for a, b in zip(kb_case(S_open), g_case)])
    sim = S_full @ G_full.T
    top1 = np.mean(np.argmax(sim, axis=1) == np.arange(len(files)))
    same = float(np.mean(np.diag(sim)))
    perm = rng.permutation(len(files))
    rand = float(np.mean(sim[np.arange(len(files)), perm]))
    lines.append(f"  {name:14s} {grp:12.1%} {case:9.1%} {top1:14.1%} {same:11.3f} {rand:12.3f}")
txt = "\n".join(lines)
print(txt)
(ROOT / "out/context_agreement.txt").write_text(txt + "\n", encoding="utf-8")
