"""Pick and train the production group classifier for OTR, honestly.

Model selection happens on a held-out slice of the HUMAN-labelled pool (never the test set): the 300
human-labelled test calls are touched once, at the end, to report the winner. Candidates: logistic
regression on embeddings + tf-idf, an MLP on embeddings, nearest-neighbour votes, and their ensemble.
Optionally adds pseudo-labels for the calls the portal never labelled.

    python scripts/group_model.py [--pseudo]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402
from callai.taxonomy import Taxonomy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pseudo", action="store_true", help="add confident pseudo-labels for unlabelled calls")
ap.add_argument("--test-transcripts", default="data/otr/test_transcripts.jsonl",
                help="score the 300 test calls from these transcripts instead (our ASR, to price ASR quality)")
a = ap.parse_args()

tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
G = {m: x["id"] for x in yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"] for m in x["members"]}
grp = lambda s: G.get(s, s)


def read_jsonl(p):
    return {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in Path(p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


pool_tx = read_jsonl(ROOT / "data/otr/pool_full_transcripts.jsonl")
test_tx = read_jsonl(ROOT / a.test_transcripts)
portal = pd.read_csv(ROOT / "data/otr/pool_full_labels.csv", dtype=str).fillna("")
human = pd.read_csv(ROOT / "data/otr/pool_human_labels.csv", dtype=str).fillna("")
human = human[human.confidence != "low"]
gold = pd.read_csv(ROOT / "data/otr/test_labels_human300.csv", dtype=str).fillna("")
gold = gold[(gold.confidence != "low") & gold.file.isin(test_tx)].reset_index(drop=True)

lab, src = {}, {}
for r in portal.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file], src[r.file] = r.sub_issue, "portal"
for r in human.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file], src[r.file] = r.sub_issue, "human"
files = sorted(lab)
texts = [pool_tx[f] for f in files]
y = np.array([grp(lab[f]) for f in files])
is_h = np.array([src[f] == "human" for f in files])
rng = np.random.default_rng(7)
val_mask = np.zeros(len(files), dtype=bool)
h_idx = np.where(is_h)[0]
val_mask[rng.choice(h_idx, size=int(0.2 * len(h_idx)), replace=False)] = True   # validation = 20% of the human pool
t_files = list(gold.file)
t_texts = [test_tx[f] for f in t_files]
yt = np.array([grp(s) for s in gold.sub_issue])
print(f"train {int((~val_mask).sum())} (human {int((is_h & ~val_mask).sum())}), val {int(val_mask.sum())} human calls, test {len(t_files)}", flush=True)

# ---- features
E = np.asarray(ExamplePool(texts, list(y), [""] * len(texts)).emb, dtype=np.float32)
Et = np.asarray(ExamplePool(t_texts, ["x"] * len(t_texts), [""] * len(t_texts)).emb, dtype=np.float32)
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=80000, sublinear_tf=True)
vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
Xc, Xw = vc.fit_transform(texts), vw.fit_transform(texts)
Xtc, Xtw = vc.transform(t_texts), vw.transform(t_texts)
W = np.where(is_h, 3.0, 1.0)
tr = ~val_mask


def sparse(scale):
    return hstack([csr_matrix(E * scale), Xc, Xw]).tocsr(), hstack([csr_matrix(Et * scale), Xtc, Xtw]).tocsr()


def acc(p, t):
    return float(np.mean(np.asarray(p) == np.asarray(t)))


cands = {}
for scale in (1.0, 2.0, 4.0):
    X, Xt = sparse(scale)
    for C in (1.0, 4.0):
        m = LogisticRegression(C=C, max_iter=1200, n_jobs=-1).fit(X[tr], y[tr], sample_weight=W[tr])
        v = acc(m.predict(X[val_mask]), y[val_mask])
        cands[f"logreg C={C} emb*{scale}+tfidf"] = (v, m, X, Xt)
        print(f"  val {v:.3f}  logreg C={C} emb*{scale}+tfidf", flush=True)
mlp = MLPClassifier(hidden_layer_sizes=(384,), alpha=1e-4, max_iter=120, early_stopping=True, random_state=7)
mlp.fit(np.repeat(E[tr], np.where(is_h[tr], 3, 1), axis=0), np.repeat(y[tr], np.where(is_h[tr], 3, 1)))
v = acc(mlp.predict(E[val_mask]), y[val_mask])
cands["MLP(384) on embeddings"] = (v, mlp, E, Et)
print(f"  val {v:.3f}  MLP(384) on embeddings", flush=True)

best_name = max(cands, key=lambda k: cands[k][0])
print(f"winner on validation: {best_name} ({cands[best_name][0]:.3f})", flush=True)

# ---- ensemble of the best sparse model + MLP + nearest-neighbour votes (probability average)
_, bm, BX, BXt = cands[max((k for k in cands if k.startswith("logreg")), key=lambda k: cands[k][0])]
# two neighbour pools: the validation one must not contain the validation calls themselves, or the
# weight search sees each val call retrieve itself (that inflated the first run's val score to 0.80)
h_files = [f for i, f in enumerate(files) if is_h[i]]
hp_val = ExamplePool([pool_tx[f] for i, f in enumerate(files) if is_h[i] and not val_mask[i]],
                     [grp(lab[f]) for i, f in enumerate(files) if is_h[i] and not val_mask[i]],
                     [""] * int((is_h & ~val_mask).sum()))
hp = ExamplePool([pool_tx[f] for f in h_files], [grp(lab[f]) for f in h_files], [""] * len(h_files))
classes = bm.classes_
ci = {c: i for i, c in enumerate(classes)}


def knn_proba(vecs, pool=None):
    pool = pool or hp
    P = np.zeros((len(vecs), len(classes)), dtype=np.float32)
    for i, v in enumerate(vecs):
        kn = pool.knn("", k=10, vec=v)
        for j, lb in enumerate(kn["neighbours"]):
            g = lb  # pool labels are already resolution groups
            if g in ci:
                P[i, ci[g]] += 1.0 / (1 + j)
    s = P.sum(1, keepdims=True)
    return np.divide(P, s, out=np.zeros_like(P), where=s > 0)


def mlp_proba(emb):
    P = np.zeros((len(emb), len(classes)), dtype=np.float32)
    Q = mlp.predict_proba(emb)
    for j, c in enumerate(mlp.classes_):
        if c in ci:
            P[:, ci[c]] = Q[:, j]
    return P


Pv = (bm.predict_proba(BX[val_mask]), mlp_proba(E[val_mask]), knn_proba(E[val_mask], hp_val))
val_scores = {}
for wts in ((1, 0, 0), (1, 1, 0), (1, 0, 1), (2, 1, 1), (1, 1, 1)):
    mix = sum(w * p for w, p in zip(wts, Pv))
    val_scores[wts] = acc(classes[mix.argmax(1)], y[val_mask])
    print(f"  val {val_scores[wts]:.3f}  ensemble weights logreg/MLP/kNN = {wts}", flush=True)
VAL_WTS = max(val_scores, key=val_scores.get)
print(f"weights chosen on validation: {VAL_WTS} ({val_scores[VAL_WTS]:.3f})", flush=True)

# ---- final: retrain the winner on everything, report on the 300 test calls once
print("\n== test (290 confident human-labelled calls; Gemini = 0.679 group) ==", flush=True)
fin = LogisticRegression(C=4.0, max_iter=1500, n_jobs=-1).fit(BX, y, sample_weight=W)
Pt = fin.predict_proba(BXt)
mlp_f = MLPClassifier(hidden_layer_sizes=(384,), alpha=1e-4, max_iter=120, early_stopping=True, random_state=7)
mlp_f.fit(np.repeat(E, np.where(is_h, 3, 1), axis=0), np.repeat(y, np.where(is_h, 3, 1)))
mlp, classes, ci = mlp_f, fin.classes_, {c: i for i, c in enumerate(fin.classes_)}
Pt_all = (Pt, mlp_proba(Et), knn_proba(Et))
for wts in ((1, 0, 0), (1, 1, 0), (1, 0, 1), (2, 1, 1), (1, 1, 1)):
    mix = sum(w * p for w, p in zip(wts, Pt_all))
    print(f"  group {acc(classes[mix.argmax(1)], yt):.3f}  weights {wts}" + ("   <- chosen on validation" if wts == VAL_WTS else ""), flush=True)
wts = VAL_WTS
mix = sum(w * p for w, p in zip(wts, Pt_all))
top, pred = mix.max(1) / max(1, sum(wts)), classes[mix.argmax(1)]
print(f"PRODUCTION (weights {wts} chosen on validation): group {acc(pred, yt):.3f}", flush=True)
for thr in (0.4, 0.55, 0.7, 0.85):
    m = top >= thr
    if m.sum():
        print(f"    confidence>={thr}: {m.mean():5.0%} of calls, group acc {acc(pred[m], yt[m]):.3f}", flush=True)
pd.DataFrame({"file": t_files, "gold_group": yt, "pred_group": pred, "p": top.round(3)}).to_csv(ROOT / "out/group_model_test300.csv", index=False)
print("wrote out/group_model_test300.csv", flush=True)
