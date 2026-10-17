"""Train callai.gemini_cls.GeminiClassifier on Gemini's portal labels.

    python scripts/train_gemini_cls.py --eval     train without the 631 calls of the 25 Sep-6 Oct report, report on them
    python scripts/train_gemini_cls.py --final    train on everything labelled -> models/gemini_cls.pkl (for the package)

Data: data/otr/calls_labelled.csv (Gemini labels, 4-25 Sep) with our Whisper transcripts (asr_all_whisperft_repaired)
plus Gemini's own transcripts as a second view for the SVM; the 631 report calls (out/score_run: transcripts made by
the package) with labels from out/agent_score_cal/gemini_scored.csv. Optional MuRIL scores from the Kaggle kernel
kaggle/build_cls_notebook.py in out/gemcls/muril/ (probs_A/B = out-of-fold, probs_FULL = the 631 calls).
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.gemini_cls import GeminiClassifier, candidate_rows, knn_share, name_match, to_full  # noqa: E402
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
g_ = ap.add_mutually_exclusive_group(required=True)
g_.add_argument("--eval", action="store_true")
g_.add_argument("--final", action="store_true")
ap.add_argument("--no-muril", action="store_true")
a = ap.parse_args()
T0 = time.time()
MU = ROOT / "out/gemcls/muril"


def log(m):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


TAG = re.compile(r"^\s*[A-Za-z]+\s*:\s*", re.M)
ours = {json.loads(l)["file"].replace(".wav", ""): json.loads(l).get("dialogue") or ""
        for l in open(ROOT / "data/otr/asr_all_whisperft_repaired_tx.jsonl", encoding="utf-8")}
gem = {}
for fn in ("pool_full_transcripts", "pool_transcripts", "test_transcripts", "unlabelled_transcripts"):
    for l in open(ROOT / f"data/otr/{fn}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        gem[r["file"].replace(".wav", "")] = TAG.sub("", r.get("dialogue") or "")
rep = pd.read_csv(ROOT / "out/agent_score_cal/gemini_scored.csv")
rep_tx = {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in open(ROOT / "out/score_run/work/transcripts.jsonl", encoding="utf-8")}
rep = rep[rep["file"].isin(rep_tx) & rep["Sub-Category"].notna()].reset_index(drop=True)
for f, t in zip(rep["file"], rep["Transcription"].fillna("")):
    gem.setdefault(f, TAG.sub("", t))

old = pd.read_csv(ROOT / "data/otr/calls_labelled.csv").dropna(subset=["Sub-Category"])
old = old[~old["file"].isin(set(rep["file"]))]
old = old[old["file"].map(lambda f: len(ours.get(f, "").split()) >= 20)]
tr = pd.DataFrame({"file": old["file"], "text": old["file"].map(ours), "sub": old["Sub-Category"], "cat": old["Call Category"]})
te = pd.DataFrame({"file": rep["file"], "text": rep["file"].map(rep_tx), "sub": rep["Sub-Category"], "cat": rep["Call Category"]})
if a.final:
    tr = pd.concat([tr, te[te["text"].fillna("").str.split().str.len() >= 20]], ignore_index=True)
tr = tr[tr["sub"].map(tr["sub"].value_counts()) >= 2].reset_index(drop=True)
labels = sorted(tr["sub"].unique())
ci = {c: i for i, c in enumerate(labels)}
sub2cat = dict(zip(tr["sub"], tr["cat"]))
cats = sorted(set(sub2cat.values()))
cat_of = np.array([cats.index(sub2cat[c]) for c in labels])
y = tr["sub"].values
y_idx = np.array([ci[c] for c in y])
log_prior = np.log(np.array([np.mean(y == c) for c in labels]) + 1e-6)
log(f"{'FINAL' if a.final else 'EVAL'}: train {len(tr)} calls, {len(labels)} labels | test {len(te)}")

enc = ExamplePool.__new__(ExamplePool)
enc._model_name, enc._model = "BAAI/bge-m3", None


def emb(texts):
    texts = [t if isinstance(t, str) else "" for t in texts]
    need = [t for t in texts if t.strip() and not (ExamplePool.CACHE_DIR / f"{ExamplePool._row_key(t)}.npy").exists()]
    if need:
        log(f"embedding {len(need)} new texts")
        enc._cached_encode(need)
    rows = [np.load(ExamplePool.CACHE_DIR / f"{ExamplePool._row_key(t)}.npy") if t.strip() else None for t in texts]
    d = next(r for r in rows if r is not None).shape[-1]
    return np.vstack([r if r is not None else np.zeros(d) for r in rows]).astype(np.float32)


E = emb(tr["text"].tolist())
Ete = emb(te["text"].tolist())


def svm_fit(idx):
    X = [tr["text"][i] for i in idx]
    Y = list(y[idx])
    for i in idx:
        g = gem.get(tr["file"][i], "")
        if len(g.split()) >= 20:
            X.append(g)
            Y.append(y[i])
    w = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=50000, dtype=np.float32)
    c = TfidfVectorizer(sublinear_tf=True, min_df=3, analyzer="char_wb", ngram_range=(2, 5), max_features=50000, dtype=np.float32)
    A = sp.hstack([w.fit_transform(X), c.fit_transform(X)]).tocsr()
    return w, c, LinearSVC(C=0.5).fit(A, Y)


def svm_scores(w, c, m, texts):
    return to_full(m, m.decision_function(sp.hstack([w.transform(texts), c.transform(texts)]).tocsr()), ci, len(labels), -1e3)


models = ["svm", "emb", "knn"]
muril_ok = not a.no_muril and (MU / "probs_FULL.npy").exists()
if muril_ok:
    models.append("muril")
oof = {m: np.zeros((len(tr), len(labels))) for m in models}
for k, (i_a, i_b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y)):
    w, c, m = svm_fit(i_a)
    oof["svm"][i_b] = svm_scores(w, c, m, [tr["text"][i] for i in i_b])
    lr = LogisticRegression(C=10, max_iter=2000).fit(E[i_a], y[i_a])
    oof["emb"][i_b] = to_full(lr, lr.predict_proba(E[i_b]), ci, len(labels), 0.0)
    oof["knn"][i_b] = knn_share(E[i_a], y_idx[i_a], E[i_b], len(labels))
    log(f"fold {k + 1}/5")

muril_te = None
if muril_ok:
    mlab = json.load(open(MU / "labels.json"))

    def remap(P):
        out = np.zeros((len(P), len(labels)))
        for j, c in enumerate(mlab):
            if c in ci:
                out[:, ci[c]] = P[:, j]
        return out
    got = {}
    for part in ("A", "B", "FULL"):
        for f, row in zip(json.load(open(MU / f"files_{part}.json")), remap(np.load(MU / f"probs_{part}.npy"))):
            got.setdefault(f, row)                      # A/B = out-of-fold for old calls, FULL = report calls
    oof["muril"] = np.stack([got.get(f, np.zeros(len(labels))) for f in tr["file"]])
    muril_te = np.stack([got.get(f, np.zeros(len(labels))) for f in te["file"]])
    log(f"muril scores for {sum(f in got for f in tr['file'])}/{len(tr)} train calls")

import os
if os.environ.get("GEMCLS_NAME", "0") == "1":
    models.append("name")
    oof["name"] = name_match(tr["text"].tolist(), labels)
R, F = candidate_rows(oof, models, cat_of, len(cats), log_prior, len(tr))
Y = np.array([labels[j] == y[i] for i, j in R])
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                    early_stopping=True, validation_fraction=0.1, random_state=0).fit(F, Y)
log(f"re-ranker: {len(R)} candidate rows, {gb.n_iter_} rounds")
w, c, m = svm_fit(np.arange(len(tr)))
lr = LogisticRegression(C=10, max_iter=2000).fit(E, y)
gc = GeminiClassifier({"labels": labels, "sub2cat": sub2cat, "cats": cats, "cat_of": cat_of, "log_prior": log_prior,
                       "models": models, "vec_w": w, "vec_c": c, "svm": m, "emb_lr": lr, "knn_E": E.astype(np.float16),
                       "knn_y": y_idx, "gb": gb, "n_train": len(tr)})
if a.eval:
    pred = gc.predict(te["text"].fillna("").tolist(), Ete, muril_te)
    ps = np.array([p["sub"] for p in pred])
    pc = np.array([p["cat"] for p in pred])
    conf = np.array([p["confidence"] for p in pred])
    lines = [f"EVAL on {len(te)} report calls (package transcripts), models {models}",
             f"sub-category = Gemini {np.mean(ps == te['sub'].values):.3f} | category = Gemini {np.mean(pc == te['cat'].values):.3f}",
             f"Gemini's label in top 3 {np.mean([s in [c for c, _ in p['top'][:3]] for s, p in zip(te['sub'], pred)]):.3f}"]
    for q in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        k = conf >= q
        lines.append(f"  confidence >= {q}: {k.mean():.0%} of calls, sub = Gemini {np.mean(ps[k] == te['sub'].values[k]):.3f}, "
                     f"cat = Gemini {np.mean(pc[k] == te['cat'].values[k]):.3f}")
    xr = pd.read_excel(Path.home() / "Downloads/call-report-2026-09-25-to-2026-10-06.xlsx", sheet_name="Calls")
    xr["file"] = xr["Recording URL"].astype(str).str.rsplit("/", n=1).str[-1].str.replace(".wav", "", regex=False)
    tags = xr.set_index("file")["Tags"].fillna("").astype(str).to_dict()
    anytag = np.mean([s_ in tags.get(f, "") for s_, f in zip(ps, te["file"])])
    lines.append(f"sub-category among any of Gemini's tags: {anytag:.3f}")
    pd.DataFrame({"file": te["file"], "pred_sub": ps, "pred_cat": pc, "conf": conf, "gem_sub": te["sub"], "gem_cat": te["cat"]}).to_csv(
        ROOT / "out/gemcls/eval_preds.csv", index=False)
    txt = chr(10).join(lines)
    log(chr(10) + txt)
    (ROOT / "out/gemcls/eval_gemini_cls.txt").write_text(txt, encoding="utf-8")
else:
    out = ROOT / "models/gemini_cls.pkl"
    out.write_bytes(pickle.dumps(gc.__dict__ | {}, protocol=4))
    log(f"-> {out} ({out.stat().st_size / 1e6:.0f} MB)")
