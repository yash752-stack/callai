"""Train the ConnectView category classifier (same model as OTR's gemini_cls: text SVM + bge-m3 LR + kNN, re-ranked).

    python scripts/train_cv_cls.py --eval     train on the 270-call pool, report on the 100 adjudicated held-out calls
    python scripts/train_cv_cls.py --final    train on all 370 human-labelled calls -> models/cv_cls.pkl (for the package)

Labels are human (data/labels/connectview_gold_plus_pool.csv, connectview_heldout_adjudicated.csv), stored as
taxonomy ids and turned into the taxonomy's display names here, so the package returns names like OTR does.
Text = the call's dialogue without speaker tags, the same form the package classifies.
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
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.gemini_cls import GeminiClassifier, candidate_rows, knn_share, to_full  # noqa: E402
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
g_ = ap.add_mutually_exclusive_group(required=True)
g_.add_argument("--eval", action="store_true")
g_.add_argument("--final", action="store_true")
ap.add_argument("--transcripts", default="data/transcripts/connectview_hinglish.jsonl")
ap.add_argument("--extra", default="", help="optional CSV file,sub_issue of machine-labelled calls added to training")
a = ap.parse_args()
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


tax = yaml.safe_load((ROOT / "products/connectview/taxonomy.yaml").read_text(encoding="utf-8"))
sub_name = {s["id"]: s["name"] for i in tax["issues"] for s in i["sub_issues"]}
cat_of_sub = {s["name"]: i["name"] for i in tax["issues"] for s in i["sub_issues"]}
TAG = re.compile(r"^\s*[A-Za-z]+\s*:\s*", re.M)
tx = {}
for l in open(ROOT / a.transcripts, encoding="utf-8"):
    r = json.loads(l)
    tx[r["file"].replace(".wav", "")] = TAG.sub("", r.get("dialogue") or "").replace("\n", " ").strip()


def load(path, extra_cols=()):
    d = pd.read_csv(ROOT / path, encoding="utf-8-sig")
    d["file"] = d["file"].str.replace(".wav", "", regex=False)
    d = d[d["sub_issue"].isin(sub_name) & d["file"].isin(tx)]
    out = pd.DataFrame({"file": d["file"].values, "text": d["file"].map(tx).values,
                        "sub": d["sub_issue"].map(sub_name).values})
    for c in extra_cols:
        out[c] = d[c].values
    out["cat"] = out["sub"].map(cat_of_sub)
    return out.reset_index(drop=True)


tr = load("data/labels/connectview_gold_plus_pool.csv")
te = load("data/labels/connectview_heldout_adjudicated.csv", ("confidence", "secondary_sub_issue"))
te["second"] = te["secondary_sub_issue"].map(sub_name).fillna("")
if a.final:
    tr = pd.concat([tr, te[["file", "text", "sub", "cat"]]], ignore_index=True)
if a.extra:
    ex = pd.read_csv(ROOT / a.extra)
    ex["file"] = ex["file"].str.replace(".wav", "", regex=False)
    ex = ex[ex["sub_issue"].isin(sub_name) & ex["file"].isin(tx) & ~ex["file"].isin(set(tr["file"]) | set(te["file"]))]
    tr = pd.concat([tr, pd.DataFrame({"file": ex["file"], "text": ex["file"].map(tx), "sub": ex["sub_issue"].map(sub_name),
                                      "cat": ex["sub_issue"].map(sub_name).map(cat_of_sub)})], ignore_index=True)
    log(f"+{len(ex)} machine-labelled calls from {a.extra}")
tr = tr[tr["sub"].map(tr["sub"].value_counts()) >= 2].reset_index(drop=True)   # stratified folds need 2 per label
labels = sorted(tr["sub"].unique())
ci = {c: i for i, c in enumerate(labels)}
sub2cat = {s: cat_of_sub[s] for s in labels}
cats = sorted(set(sub2cat.values()))
cat_of = np.array([cats.index(sub2cat[c]) for c in labels])
y = tr["sub"].values
y_idx = np.array([ci[c] for c in y])
log_prior = np.log(np.array([np.mean(y == c) for c in labels]) + 1e-6)
log(f"{'FINAL' if a.final else 'EVAL'}: train {len(tr)} calls, {len(labels)} sub-categories | held-out {len(te)}")

enc = ExamplePool.__new__(ExamplePool)
enc._model_name, enc._model = "BAAI/bge-m3", None


def emb(texts):
    texts = [t if isinstance(t, str) and t.strip() else "-" for t in texts]
    need = [t for t in texts if not (ExamplePool.CACHE_DIR / f"{ExamplePool._row_key(t)}.npy").exists()]
    if need:
        log(f"embedding {len(need)} new texts")
        for i in range(0, len(need), 8):
            enc._cached_encode(need[i:i + 8])
    return np.vstack([np.load(ExamplePool.CACHE_DIR / f"{ExamplePool._row_key(t)}.npy") for t in texts]).astype(np.float32)


E = emb(tr["text"].tolist())
Ete = emb(te["text"].tolist())


def svm_fit(idx):
    X, Y = [tr["text"][i] for i in idx], list(y[idx])
    w = TfidfVectorizer(sublinear_tf=True, min_df=1, ngram_range=(1, 2), max_features=30000, dtype=np.float32)
    c = TfidfVectorizer(sublinear_tf=True, min_df=2, analyzer="char_wb", ngram_range=(2, 5), max_features=30000, dtype=np.float32)
    A = sp.hstack([w.fit_transform(X), c.fit_transform(X)]).tocsr()
    return w, c, LinearSVC(C=0.5).fit(A, Y)


def svm_scores(w, c, m, texts):
    return to_full(m, m.decision_function(sp.hstack([w.transform(texts), c.transform(texts)]).tocsr()), ci, len(labels), -1e3)


models = ["svm", "emb", "knn"]
oof = {m: np.zeros((len(tr), len(labels))) for m in models}
n_folds = int(min(5, tr["sub"].value_counts().min()))
for k, (i_a, i_b) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=0).split(tr, y)):
    w, c, m = svm_fit(i_a)
    oof["svm"][i_b] = svm_scores(w, c, m, [tr["text"][i] for i in i_b])
    lr = LogisticRegression(C=10, max_iter=3000).fit(E[i_a], y[i_a])
    oof["emb"][i_b] = to_full(lr, lr.predict_proba(E[i_b]), ci, len(labels), 0.0)
    oof["knn"][i_b] = knn_share(E[i_a], y_idx[i_a], E[i_b], len(labels))
R, F = candidate_rows(oof, models, cat_of, len(cats), log_prior, len(tr))
Yr = np.array([labels[j] == y[i] for i, j in R])
gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                    min_samples_leaf=10, random_state=0).fit(F, Yr)
w, c, m = svm_fit(np.arange(len(tr)))
lr = LogisticRegression(C=10, max_iter=3000).fit(E, y)
gc = GeminiClassifier({"labels": labels, "sub2cat": sub2cat, "cats": cats, "cat_of": cat_of, "log_prior": log_prior,
                       "models": models, "vec_w": w, "vec_c": c, "svm": m, "emb_lr": lr, "knn_E": E.astype(np.float16),
                       "knn_y": y_idx, "gb": gb, "n_train": len(tr)})
OUT = ROOT / "out/cv_cls"
OUT.mkdir(parents=True, exist_ok=True)
if a.eval:
    pred = gc.predict(te["text"].tolist(), Ete)
    ps, pc = np.array([p["sub"] for p in pred]), np.array([p["cat"] for p in pred])
    conf = np.array([p["confidence"] for p in pred])
    ok = ps == te["sub"].values
    ok2 = ok | (ps == te["second"].values)
    sure = (te["confidence"] != "low").values
    single = {}                                  # each base model alone, for comparison
    for mname in models:
        s = gc.base_scores(te["text"].tolist(), Ete)[mname]
        single[mname] = np.mean(np.array(labels)[s.argmax(1)] == te["sub"].values)
    lines = [f"EVAL ConnectView classifier: train {len(tr)} human-labelled calls ({len(labels)} sub-categories), "
             f"held-out {len(te)} adjudicated calls ({sure.sum()} confident)",
             f"sub-category {ok.mean():.3f} (incl. secondary label {ok2.mean():.3f}) | category {np.mean(pc == te['cat'].values):.3f}",
             f"confident held-out: sub {ok[sure].mean():.3f} (incl. secondary {ok2[sure].mean():.3f}) | category "
             f"{np.mean(pc[sure] == te['cat'].values[sure]):.3f}",
             f"top-3 contains the label {np.mean([s in [c for c, _ in p['top'][:3]] for s, p in zip(te['sub'], pred)]):.3f}",
             "single models (sub): " + ", ".join(f"{k} {v:.3f}" for k, v in single.items()),
             f"held-out labels never seen in training: {(~te['sub'].isin(labels)).sum()}"]
    for q in (0.3, 0.4, 0.5, 0.6, 0.7):
        k = conf >= q
        lines.append(f"  confidence >= {q}: {k.mean():.0%} of calls, sub {ok[k].mean() if k.any() else 0:.3f}")
    pd.DataFrame({"file": te["file"], "pred_sub": ps, "pred_cat": pc, "conf": conf, "gold_sub": te["sub"],
                  "gold_second": te["second"], "gold_conf": te["confidence"]}).to_csv(OUT / "eval_preds.csv", index=False)
    txt = "\n".join(lines)
    log("\n" + txt)
    (OUT / "eval.txt").write_text(txt, encoding="utf-8")
else:
    out = ROOT / "models/cv_cls.pkl"
    out.write_bytes(pickle.dumps(gc.__dict__, protocol=4))
    log(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")
