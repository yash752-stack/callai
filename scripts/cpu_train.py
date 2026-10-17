"""Fit and save the CPU-only resolution-group classifier, so calls can be labelled without a GPU.

This is the model that scored 0.769 group accuracy on the 300 held-out calls - above Gemini's 0.679 -
with no LLM involved at all: logistic regression over bge-m3 embeddings stacked with character and
word tf-idf, mixed with nearest-neighbour votes from the hand-labelled pool (the 1,0,1 ensemble that
won on validation in scripts/group_model.py).

    python scripts/cpu_train.py            # -> models/otr_cpu_group.joblib

Run it once. scripts/cpu_call.py loads the result and labels a recording on the CPU alone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402
from callai.taxonomy import Taxonomy  # noqa: E402

OUT = ROOT / "models/otr_cpu_group.joblib"
EMB_SCALE = 1.0
tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
G = {m: x["id"] for x in yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"]
     for m in x["members"]}
grp = lambda s: G.get(s, s)
NAMES = {x["id"]: x.get("name", x["id"]) for x in yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"]}


def read_jsonl(p):
    return {json.loads(l)["file"]: json.loads(l)["dialogue"]
            for l in Path(p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


pool_tx = read_jsonl(ROOT / "data/otr/pool_full_transcripts.jsonl")
portal = pd.read_csv(ROOT / "data/otr/pool_full_labels.csv", dtype=str).fillna("")
human = pd.read_csv(ROOT / "data/otr/pool_human_labels.csv", dtype=str).fillna("")
human = human[human.confidence != "low"]

lab, src = {}, {}
for r in portal.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file], src[r.file] = r.sub_issue, "portal"
for r in human.itertuples():                      # human labels win where both exist
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file], src[r.file] = r.sub_issue, "human"

files = sorted(lab)
texts = [pool_tx[f] for f in files]
y = np.array([grp(lab[f]) for f in files])
is_h = np.array([src[f] == "human" for f in files])
W = np.where(is_h, 3.0, 1.0)                      # a hand label is worth three portal labels
print(f"training on {len(files)} calls ({int(is_h.sum())} hand-labelled), {len(set(y))} groups", flush=True)

print("embedding the training calls (cached after the first run)...", flush=True)
E = np.asarray(ExamplePool(texts, list(y), [""] * len(texts)).emb, dtype=np.float32)
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=80000, sublinear_tf=True)
vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
X = hstack([csr_matrix(E * EMB_SCALE), vc.fit_transform(texts), vw.fit_transform(texts)]).tocsr()

print("fitting the classifier...", flush=True)
clf = LogisticRegression(C=4.0, max_iter=1500).fit(X, y, sample_weight=W)

h_files = [f for f in files if src[f] == "human"]
knn_texts = [pool_tx[f] for f in h_files]
knn_labels = [grp(lab[f]) for f in h_files]
knn_emb = np.asarray(ExamplePool(knn_texts, knn_labels, [""] * len(knn_texts)).emb, dtype=np.float32)

OUT.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"clf": clf, "vc": vc, "vw": vw, "classes": list(clf.classes_), "emb_scale": EMB_SCALE,
             "knn_emb": knn_emb, "knn_labels": knn_labels, "names": NAMES, "weights": (1, 0, 1)}, OUT)
print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)", flush=True)
print("label a call with:  python scripts/cpu_call.py --last", flush=True)
