"""Character n-gram TF-IDF + linear SVM on the transcripts (spelling-robust for Hinglish ASR): a cheap
CPU classifier to compare with the embedding probe and to feed the ensemble.  python scripts/tfidf_probe.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.taxonomy import Taxonomy  # noqa: E402


def read_jsonl(p):
    return {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in Path(p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
g = yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))
g2 = {m: x["id"] for x in g["groups"] for m in x["members"]}
full_tx = read_jsonl(ROOT / "data/otr/pool_full_transcripts.jsonl")
test_tx = read_jsonl(ROOT / "data/otr/test_transcripts.jsonl")
full = pd.read_csv(ROOT / "data/otr/pool_full_labels.csv", dtype=str).fillna("")
hum = pd.read_csv(ROOT / "data/otr/pool_human_labels.csv", dtype=str).fillna("")
hum = hum[hum.confidence != "low"]
gold = pd.read_csv(ROOT / "data/otr/test_labels_human300.csv", dtype=str).fillna("")
gold = gold[(gold.confidence != "low") & gold.file.isin(test_tx)]
lab = {r.file: (r.sub_issue, 1.0) for r in full.itertuples() if r.file in full_tx and r.sub_issue in tax.by_sub}
for r in hum.itertuples():
    if r.file in full_tx and r.sub_issue in tax.by_sub:
        lab[r.file] = (r.sub_issue, 3.0)
files = sorted(lab)
X_text = [full_tx[f] for f in files]
y = np.array([lab[f][0] for f in files])
w = np.array([lab[f][1] for f in files])
Xt_text = [test_tx[f] for f in gold.file]
yt, yt2 = np.array(gold.sub_issue), np.array(gold.secondary_sub_issue)


def score(pred, name):
    exact = (pred == yt).mean()
    alt = ((pred == yt) | ((yt2 != "") & (pred == yt2))).mean()
    grp = np.mean([g2.get(a, a) == g2.get(b, b) for a, b in zip(pred, yt)])
    cat = np.mean([tax.by_sub[a][0].id == tax.by_sub[b][0].id for a, b in zip(pred, yt)])
    print(f"{name:44s} exact {exact:.3f}  incl.secondary {alt:.3f}  group {grp:.3f}  category {cat:.3f}", flush=True)


vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300000, sublinear_tf=True, lowercase=True)
X = vec.fit_transform(X_text)
Xt = vec.transform(Xt_text)
print(f"train {X.shape} test {Xt.shape}", flush=True)
for C in (0.3, 1.0, 3.0):
    clf = LinearSVC(C=C).fit(X, y, sample_weight=w)
    score(clf.predict(Xt), f"char2-5 tfidf + LinearSVC C={C}")
vec2 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=300000, sublinear_tf=True)
X2 = vec2.fit_transform(X_text)
Xt2 = vec2.transform(Xt_text)
clf = LinearSVC(C=1.0).fit(X2, y, sample_weight=w)
score(clf.predict(Xt2), "word1-2 tfidf + LinearSVC C=1")
from scipy.sparse import hstack  # noqa: E402

Xc, Xtc = hstack([X, X2]).tocsr(), hstack([Xt, Xt2]).tocsr()
clf = LinearSVC(C=1.0).fit(Xc, y, sample_weight=w)
pred = clf.predict(Xtc)
score(pred, "char+word tfidf + LinearSVC C=1")
lr = LogisticRegression(C=10.0, max_iter=2000, n_jobs=-1).fit(Xc, y, sample_weight=w)
P = lr.predict_proba(Xtc)
top = P.max(1)
predlr = lr.classes_[P.argmax(1)]
score(predlr, "char+word tfidf + logreg C=10")
for thr in (0.3, 0.5, 0.7):
    m = top >= thr
    print(f"  logreg confidence>={thr}: {m.mean():.0%} of calls, exact {np.mean(predlr[m] == yt[m]):.3f}, group {np.mean([g2.get(a, a) == g2.get(b, b) for a, b in zip(predlr[m], yt[m])]):.3f}")
pd.DataFrame({"file": list(gold.file), "gold": yt, "tfidf_svm": pred, "tfidf_lr": predlr, "p": top.round(3)}).to_csv(ROOT / "out/tfidf_test300.csv", index=False)
print("wrote out/tfidf_test300.csv")
