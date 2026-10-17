"""Combine the cheap classifiers (kNN on human pool, embedding probe, TF-IDF) and any finished LLM runs on
the 300 human-labelled OTR test calls; fixed rules only (no tuning on the test set).  python scripts/otr_ensemble.py"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402
from callai.taxonomy import Taxonomy  # noqa: E402

tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
g = yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))
g2 = {m: x["id"] for x in g["groups"] for m in x["members"]}
test_tx = {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in (ROOT / "data/otr/test_transcripts.jsonl").read_text(encoding="utf-8").split(chr(10)) if l.strip()}
gold = pd.read_csv(ROOT / "data/otr/test_labels_human300.csv", dtype=str).fillna("")
gold = gold[(gold.confidence != "low") & gold.file.isin(test_tx)].reset_index(drop=True)
files = list(gold.file)
yt, yt2 = np.array(gold.sub_issue), np.array(gold.secondary_sub_issue)


def score(pred, name):
    pred = np.asarray(pred)
    exact = (pred == yt).mean()
    alt = ((pred == yt) | ((yt2 != "") & (pred == yt2))).mean()
    grp = np.mean([g2.get(a, a) == g2.get(b, b) for a, b in zip(pred, yt)])
    cat = np.mean([(tax.by_sub[a][0].id if a in tax.by_sub else "?") == tax.by_sub[b][0].id for a, b in zip(pred, yt)])
    print(f"{name:52s} exact {exact:.3f}  +2nd {alt:.3f}  group {grp:.3f}  cat {cat:.3f}", flush=True)


preds: dict[str, np.ndarray] = {}
# kNN on the human pool (cached embeddings)
pool = ExamplePool.build(ROOT / "data/otr/pool_transcripts.jsonl", ROOT / "data/otr/pool_human_labels.csv")
knn_rows = [pool.knn(test_tx[f], k=10, exclude_text=test_tx[f]) for f in files]
preds["knn10_human"] = np.array([r["label"] for r in knn_rows])
knn5 = [pool.knn(test_tx[f], k=5, exclude_text=test_tx[f]) for f in files]
unanimous5 = np.array([r["unanimous"] for r in knn5])
for name, csv, col in [("probe_bge", "out/probe_test300.csv", "probe"), ("tfidf_lr", "out/tfidf_test300.csv", "tfidf_lr"), ("tfidf_svm", "out/tfidf_test300.csv", "tfidf_svm")]:
    p = ROOT / csv
    if p.exists():
        d = pd.read_csv(p, dtype=str).fillna("").set_index("file")
        preds[name] = np.array([d[col].get(f, "") for f in files])
        if name == "probe_bge":
            probe_p = np.array([float(d["p"].get(f, 0)) for f in files])
        if name == "tfidf_lr":
            tfidf_p = np.array([float(d["p"].get(f, 0)) for f in files])
llm = {}
for d in sorted(ROOT.glob("out/exp_otr_*_H")):
    if (d / "results.csv").exists():
        r = pd.read_csv(d / "results.csv", dtype=str).fillna("").drop_duplicates("file").set_index("file")
        if len(r) >= 0.9 * len(files):
            llm[d.name.replace("exp_otr_", "").replace("_H", "")] = np.array([r.sub_issue.get(f, "") for f in files])
gem = pd.read_csv(ROOT / "out/exp_gemini_portal_H/results.csv", dtype=str).fillna("").set_index("file")
score(np.array([gem.sub_issue.get(f, "") for f in files]), "Gemini (portal) baseline")
for k, v in preds.items():
    score(v, k)
for k, v in llm.items():
    score(v, "LLM " + k)


def vote(cols, fallback):
    out = []
    for i in range(len(files)):
        c = Counter(col[i] for col in cols if col[i])
        top, n = c.most_common(1)[0]
        out.append(top if n >= 2 else fallback[i])
    return np.array(out)


cheap = [preds[k] for k in ("knn10_human", "probe_bge", "tfidf_lr") if k in preds]
if len(cheap) == 3:
    score(vote(cheap, preds["knn10_human"]), "vote(kNN, probe, tfidf) -> kNN if no majority")
    agree = (preds["knn10_human"] == preds["probe_bge"]) & (preds["knn10_human"] == preds["tfidf_lr"])
    print(f"  all three cheap models agree on {agree.mean():.0%} of calls; exact there {np.mean(preds['knn10_human'][agree] == yt[agree]):.3f}, group {np.mean([g2.get(a, a) == g2.get(b, b) for a, b in zip(preds['knn10_human'][agree], yt[agree])]):.3f}")
    print(f"  kNN k=5 unanimous on {unanimous5.mean():.0%} of calls; exact there {np.mean(preds['knn10_human'][unanimous5] == yt[unanimous5]):.3f}")
for k, v in llm.items():
    score(np.where(unanimous5, preds["knn10_human"], v), f"{k}: kNN when k=5 unanimous, else LLM")
    if len(cheap) == 3:
        score(vote(cheap + [v, v], v), f"{k}: vote(LLM x2, kNN, probe, tfidf)")
        agree2 = (preds["knn10_human"] == preds["probe_bge"]) & (preds["knn10_human"] == preds["tfidf_lr"])
        score(np.where(agree2, preds["knn10_human"], v), f"{k}: cheap-trio when unanimous, else LLM")
