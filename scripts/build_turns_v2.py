"""AGENT / CANDIDATE / SYSTEM labeller v2: words + voice, trained on the Kaggle per-segment run
(kaggle/build_turns_notebook.py -> out/turns_kaggle/turn_segments.jsonl: our fine-tuned Whisper's text and voice
features for each VAD segment, exactly what the portal package produces).

    python scripts/build_turns_v2.py

Labels: each segment's majority portal (Gemini) role after phonetic word alignment (as scripts/build_turns.py).
Model, per segment:
  1. text model    - the v1 feature set (words, neighbours, position, timing), logistic regression; its out-of-fold
                     probabilities feed step 2 so the booster never sees over-confident train-set scores
  2. voice + stack - gradient boosting on: text log-probs (own and neighbours'), voice features z-scored within the
                     call, voice distance to the previous / next segment, a 2-way within-call voice clustering named
                     by the text evidence of each cluster, segment position / length / gap
  3. Viterbi       - learned role-to-role transitions
Evaluation on the 300 test calls: word role agreement vs portal, against v1 (text only, models/turns_model.pkl).
Writes models/turns_v2.pkl and out/turns_v2_eval.txt.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import Counter
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import TurnLabeller, features, seg_words  # noqa: E402
from callai.turns2 import TurnLabeller2, dense_features  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

SEGS = ROOT / "out/turns_kaggle/turn_segments.jsonl"
PORTAL = ["data/otr/test_transcripts.jsonl", "data/otr/pool_transcripts.jsonl",
          "data/otr/pool_full_transcripts.jsonl", "data/otr/unlabelled_transcripts.jsonl"]
ROLE_OF = {"A": "CANDIDATE", "CANDIDATE": "CANDIDATE", "CALLER": "CANDIDATE", "B": "AGENT", "AGENT": "AGENT",
           "SYSTEM": "SYSTEM", "IVR": "SYSTEM"}
TAG = re.compile(r"^\s*([A-Za-z]+)\s*:\s*")
OUT_MODEL = ROOT / "models/turns_v2.pkl"


def jl(p):
    path = ROOT / p if not Path(p).is_absolute() else Path(p)
    if not path.exists():
        return {}
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").split(chr(10)) if l.strip()]
    return {r["file"].replace(".wav", ""): r for r in rows}


def portal_words(dialogue):
    out, role = [], "CANDIDATE"
    for line in (dialogue or "").split(chr(10)):
        m = TAG.match(line)
        if m and m.group(1).upper() in ROLE_OF:
            role, line = ROLE_OF[m.group(1).upper()], line[m.end():]
        out += [(w, role) for w in seg_words(line)]
    return out


R = Romanizer.load()
portal = {}
for p in PORTAL:
    portal.update({k: v["dialogue"] for k, v in jl(p).items()})
calls = jl(SEGS)
print(f"kaggle calls {len(calls)} | with portal turns {sum(f in portal for f in calls)}", flush=True)


def label_call(f):
    segs = [s for s in (calls[f].get("segments") or []) if (s.get("text") or "").strip()]
    if len(segs) < 1 or f not in portal:
        return None
    texts = [R.text(s["text"]) for s in segs]
    o_words, o_seg = [], []
    for i, t in enumerate(texts):
        for w in seg_words(t):
            o_words.append(w)
            o_seg.append(i)
    g = portal_words(portal[f])
    if not o_words or not g:
        return None
    out = jiwer.process_words(" ".join(ac.phon(w) for w, _ in g), " ".join(ac.phon(w) for w in o_words))
    votes = [Counter() for _ in segs]
    pairs = []
    for ch in out.alignments[0]:
        if ch.type in ("equal", "substitute"):
            for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                votes[o_seg[j]][g[i][1]] += 1
                pairs.append((o_seg[j], g[i][1]))
    lab = [v.most_common(1)[0][0] if v else None for v in votes]
    return segs, texts, lab, pairs


data = {}
for f in calls:
    r = label_call(f)
    if r:
        data[f] = r
train_f = [f for f in data if calls[f]["set"] == "train"]
test_f = [f for f in data if calls[f]["set"] == "test"]
print(f"labelled calls: train {len(train_f)} | test {len(test_f)}", flush=True)

# 1. text model, out-of-fold probabilities on the training calls (5 folds by call)
folds = [train_f[i::5] for i in range(5)]


def fit_text(fs):
    Xd, y = [], []
    for f in fs:
        segs, texts, lab, _ = data[f]
        Xd += [x for x, l in zip(features(segs, texts), lab) if l]
        y += [l for l in lab if l]
    vec = DictVectorizer()
    clf = LogisticRegression(C=2.0, max_iter=2000, n_jobs=-1).fit(vec.fit_transform(Xd), y)
    return vec, clf


CLASSES = ["AGENT", "CANDIDATE", "SYSTEM"]


def text_logp(vec, clf, segs, texts):
    P = clf.predict_proba(vec.transform(features(segs, texts)))
    out = np.full((len(segs), 3), 1e-6)
    for j, c in enumerate(clf.classes_):
        out[:, CLASSES.index(c)] = P[:, j]
    return np.log(np.clip(out, 1e-6, 1))


oof = {}
for k in range(5):
    vec, clf = fit_text([f for j, fo in enumerate(folds) if j != k for f in fo])
    for f in folds[k]:
        segs, texts, _, _ = data[f]
        oof[f] = text_logp(vec, clf, segs, texts)
    print(f"  text fold {k + 1}/5", flush=True)
tvec, tclf = fit_text(train_f)

# 2. booster on dense features
Xs, ys, seqs = [], [], []
for f in train_f:
    segs, texts, lab, _ = data[f]
    D = dense_features(segs, oof[f])
    Xs += [d for d, l in zip(D, lab) if l]
    ys += [l for l in lab if l]
    seqs.append([l for l in lab if l])
Xs = np.array(Xs, dtype=np.float32)
gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
                                    early_stopping=True, validation_fraction=0.1, random_state=0)
gb.fit(Xs, ys)
print(f"booster: {len(ys)} segments, {Xs.shape[1]} features, {gb.n_iter_} rounds", flush=True)

classes = list(gb.classes_)
tc, sc = np.ones((3, 3)), np.ones(3)
for s in seqs:
    if s:
        sc[classes.index(s[0])] += 1
    for a_, b_ in zip(s, s[1:]):
        tc[classes.index(a_), classes.index(b_)] += 1
model = {"tvec": tvec, "tclf": tclf, "gb": gb, "trans": np.log(tc / tc.sum(1, keepdims=True)),
         "start": np.log(sc / sc.sum()), "classes": CLASSES}
OUT_MODEL.write_bytes(pickle.dumps(model))

# 3. evaluation on the test calls, v1 vs v2
v1 = TurnLabeller.load(romanizer=R)
v2 = TurnLabeller2.load(OUT_MODEL, romanizer=R)
res = {"v1 text": [0, 0, 0, 0], "v2 words+voice": [0, 0, 0, 0]}
agent_conf = Counter()
for f in test_f:
    segs, texts, lab, pairs = data[f]
    for name, pred in (("v1 text", v1.roles(segs, texts)), ("v2 words+voice", v2.roles(segs, texts))):
        r = res[name]
        for p_, l_ in zip(pred, lab):
            if l_:
                r[0] += 1
                r[1] += p_ == l_
        for si, role in pairs:
            r[2] += 1
            r[3] += pred[si] == role
            if name.startswith("v2") and role in ("AGENT", "CANDIDATE"):
                agent_conf[(role, pred[si])] += 1
pure = n = 0
for f in test_f:
    segs, texts, lab, pairs = data[f]
    best = [Counter(role for si, role in pairs if si == i).most_common(1) for i in range(len(segs))]
    for si, role in pairs:
        n += 1
        pure += bool(best[si]) and best[si][0][0] == role
lines = [f"test calls {len(test_f)} (portal Gemini turns as reference)"]
for name, (sn, sok, wn, wok) in res.items():
    lines.append(f"{name:16s} segment accuracy {sok / max(1, sn):.3f} | word role agreement {wok / max(1, wn):.3f}")
lines.append(f"ceiling (segments that mix both speakers) {pure / max(1, n):.3f}")
for role in ("AGENT", "CANDIDATE"):
    tot = sum(v for (r, _), v in agent_conf.items() if r == role)
    lines.append(f"  portal {role:9s} words -> v2 says " + ", ".join(
        f"{p} {v / max(1, tot):.0%}" for (r, p), v in sorted(agent_conf.items()) if r == role))
f0 = test_f[0]
lines += ["", "sample:", v2.transcript(data[f0][0])[:600], "", "portal:", portal[f0][:600]]
txt = chr(10).join(lines)
print(txt)
(ROOT / "out/turns_v2_eval.txt").write_text(txt, encoding="utf-8")
