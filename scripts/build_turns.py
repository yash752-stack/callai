"""Train and evaluate the speaker-turn labeller (callai/turns.py) against the portal's Gemini turns.

    python scripts/build_turns.py

Labels: our ASR segments are romanized, word-aligned to the portal transcript (phonetic keys, jiwer), and each
segment takes the majority portal role (CANDIDATE / AGENT / SYSTEM) of the words aligned to it. Train on every
paired call except the 300 test calls; report on the test calls:
  segment accuracy      predicted role vs the aligned majority role
  word role agreement   share of aligned words whose predicted role equals the portal's role
  purity (ceiling)      same, if every segment got its best single role (segments that mix speakers cap it)
Writes models/turns_model.pkl and out/turns_eval.txt.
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
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import MODEL, ROLES, TurnLabeller, features, seg_words, viterbi  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

PORTAL = ["data/otr/test_transcripts.jsonl", "data/otr/pool_transcripts.jsonl",
          "data/otr/pool_full_transcripts.jsonl", "data/otr/unlabelled_transcripts.jsonl"]
OURS = ["data/otr/asr_test_tx.jsonl", "data/otr/asr_pool_tx.jsonl", "data/otr/asr_other_tx.jsonl",
        "data/otr/asr_other2_tx.jsonl"]
ROLE_OF = {"A": "CANDIDATE", "CANDIDATE": "CANDIDATE", "CALLER": "CANDIDATE", "B": "AGENT", "AGENT": "AGENT",
           "SYSTEM": "SYSTEM", "IVR": "SYSTEM"}
TAG = re.compile(r"^\s*([A-Za-z]+)\s*:\s*")


def jl(p):
    path = ROOT / p
    if not path.exists():
        return {}
    return {json.loads(l)["file"].replace(".wav", ""): json.loads(l) for l in path.read_text(encoding="utf-8").split(chr(10)) if l.strip()}


def portal_words(dialogue: str) -> list[tuple[str, str]]:
    out, role = [], "CANDIDATE"
    for line in (dialogue or "").split(chr(10)):
        m = TAG.match(line)
        if m and m.group(1).upper() in ROLE_OF:
            role, line = ROLE_OF[m.group(1).upper()], line[m.end():]
        out += [(w, role) for w in seg_words(line)]
    return out


R = Romanizer.load()
portal, ours = {}, {}
for p in PORTAL:
    portal.update({k: v["dialogue"] for k, v in jl(p).items()})
for p in OURS:
    ours.update(jl(p))
test_ids = set(jl(PORTAL[0]))


def label_call(f):
    """-> (segments, romanized texts, per-segment majority role or None, aligned (seg, portal role) pairs)."""
    segs = [s for s in (ours[f].get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
    if not segs:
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


files = [f for f in ours if f in portal]
train_f = [f for f in files if f not in test_ids]
test_f = [f for f in files if f in test_ids]
print(f"paired calls {len(files)} | train {len(train_f)} | test {len(test_f)}", flush=True)

Xd, y, seqs = [], [], []
for f in train_f:
    r = label_call(f)
    if not r:
        continue
    segs, texts, lab, _ = r
    feats = features(segs, texts)
    Xd += [x for x, l in zip(feats, lab) if l]
    y += [l for l in lab if l]
    seqs.append([l for l in lab if l])
vec = DictVectorizer()
X = vec.fit_transform(Xd)
clf = LogisticRegression(C=2.0, max_iter=2000, n_jobs=-1)
clf.fit(X, y)
classes = list(clf.classes_)
k = len(classes)
tc, sc = np.ones((k, k)), np.ones(k)
for s in seqs:
    if s:
        sc[classes.index(s[0])] += 1
    for a_, b_ in zip(s, s[1:]):
        tc[classes.index(a_), classes.index(b_)] += 1
trans = np.log(tc / tc.sum(1, keepdims=True))
start = np.log(sc / sc.sum())
MODEL.parent.mkdir(parents=True, exist_ok=True)
MODEL.write_bytes(pickle.dumps({"vec": vec, "clf": clf, "trans": trans, "start": start, "classes": classes}))
print(f"trained on {len(y)} segments {dict(Counter(y))} -> {MODEL}", flush=True)

tl = TurnLabeller.load(romanizer=R)
seg_ok = seg_n = w_ok = w_n = pure = 0
turns_ours, turns_portal = [], []
for f in test_f:
    r = label_call(f)
    if not r:
        continue
    segs, texts, lab, pairs = r
    pred = tl.roles(segs, texts)
    for p_, l_ in zip(pred, lab):
        if l_:
            seg_n += 1
            seg_ok += p_ == l_
    best = [Counter(role for si, role in pairs if si == i).most_common(1) for i in range(len(segs))]
    for si, role in pairs:
        w_n += 1
        w_ok += pred[si] == role
        pure += bool(best[si]) and best[si][0][0] == role
    turns_ours.append(sum(1 for i in range(len(pred)) if i == 0 or pred[i] != pred[i - 1]))
    turns_portal.append(sum(1 for l in portal[f].split(chr(10)) if l.strip()))
lines = [f"test calls {len(turns_ours)} | segments with a label {seg_n}",
         f"segment accuracy    {seg_ok / max(1, seg_n):.3f}",
         f"word role agreement {w_ok / max(1, w_n):.3f}   (ceiling from segment purity {pure / max(1, w_n):.3f})",
         f"turns per call: ours median {np.median(turns_ours):.0f} | portal median {np.median(turns_portal):.0f}",
         "", "sample (first test call):", tl.transcript(ours[test_f[0]]["segments"])[:700],
         "", "portal:", portal[test_f[0]][:700]]
txt = chr(10).join(lines)
print(txt)
(ROOT / "out/turns_eval.txt").write_text(txt, encoding="utf-8")
