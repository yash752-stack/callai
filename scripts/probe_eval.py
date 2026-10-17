"""Linear probe on bge-m3 embeddings: is a trained classifier better than kNN / zero-shot LLM?

    python scripts/probe_eval.py
Trains on the portal-labelled pool (6.9k) with human labels overriding (x3 weight), tests on the 300 human labels.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402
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
texts = [full_tx[f] for f in files]
pool = ExamplePool(texts, [lab[f][0] for f in files], [""] * len(files))  # cached bge-m3 embeddings
X = np.asarray(pool.emb, dtype=np.float32)
y = np.array([lab[f][0] for f in files])
w = np.array([lab[f][1] for f in files])
tfiles = list(gold.file)
tpool = ExamplePool([test_tx[f] for f in tfiles], ["x"] * len(tfiles), [""] * len(tfiles))
Xt = np.asarray(tpool.emb, dtype=np.float32)
yt = np.array(gold.sub_issue)
yt2 = np.array(gold.secondary_sub_issue)
print(f"train {len(y)} (human-overridden {int((w > 1).sum())}), test {len(yt)}, classes {len(set(y))}", flush=True)


def score(pred, name):
    exact = (pred == yt).mean()
    alt = ((pred == yt) | ((yt2 != "") & (pred == yt2))).mean()
    grp = np.mean([g2.get(a, a) == g2.get(b, b) for a, b in zip(pred, yt)])
    cat = np.mean([tax.by_sub[a][0].id == tax.by_sub[b][0].id for a, b in zip(pred, yt)])
    print(f"{name:42s} exact {exact:.3f}  incl.secondary {alt:.3f}  group {grp:.3f}  category {cat:.3f}", flush=True)


from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

for C in (1.0, 4.0, 16.0):
    clf = LogisticRegression(C=C, max_iter=3000, n_jobs=-1)
    clf.fit(X, y, sample_weight=w)
    score(clf.predict(Xt), f"logreg C={C} full+human(x3)")
clf = LinearSVC(C=1.0)
clf.fit(X, y, sample_weight=w)
score(clf.predict(Xt), "linearSVC C=1 full+human(x3)")
hm = w > 1
clf = LogisticRegression(C=4.0, max_iter=3000, n_jobs=-1).fit(X[hm], y[hm])
score(clf.predict(Xt), "logreg C=4 human only (1.2k)")
# probability-calibrated: how good is the top-1 when confident?
clf = LogisticRegression(C=4.0, max_iter=3000, n_jobs=-1).fit(X, y, sample_weight=w)
P = clf.predict_proba(Xt)
top = P.max(1)
pred = clf.classes_[P.argmax(1)]
for thr in (0.3, 0.5, 0.7):
    m = top >= thr
    print(f"  confidence>={thr}: {m.mean():.0%} of calls, exact {np.mean(pred[m] == yt[m]):.3f}, group {np.mean([g2.get(a, a) == g2.get(b, b) for a, b in zip(pred[m], yt[m])]):.3f}")
out = pd.DataFrame({"file": tfiles, "gold": yt, "probe": pred, "p": top.round(3)})
out.to_csv(ROOT / "out/probe_test300.csv", index=False)
print("wrote out/probe_test300.csv")
