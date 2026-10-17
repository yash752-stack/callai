"""Stacked cheap classifier for OTR: bge-m3 embeddings + char/word TF-IDF -> sub_issue, resolution group,
category. Trains on every labelled call (portal/Gemini labels, human labels override and are upweighted),
optionally drops portal rows whose label disagrees with the human-pool neighbourhood (label noise), and
reports accuracy-vs-coverage so the product can auto-answer the confident slice.

    python scripts/stack_eval.py              # portal transcripts
    python scripts/stack_eval.py --asr        # our own ASR transcripts for the test set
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402
from callai.taxonomy import Taxonomy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--asr", action="store_true", help="score on our own ASR transcripts of the test calls")
a = ap.parse_args()

tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
g = yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))
G = {m: x["id"] for x in g["groups"] for m in x["members"]}
grp = lambda s: G.get(s, s)
cat = lambda s: tax.by_sub[s][0].id if s in tax.by_sub else "?"


def read_jsonl(p):
    return {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in Path(p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


pool_tx = read_jsonl(ROOT / "data/otr/pool_full_transcripts.jsonl")
test_tx = read_jsonl(ROOT / ("data/otr/asr_test_transcripts.jsonl" if a.asr else "data/otr/test_transcripts.jsonl"))
test_tx = {k.replace(".wav", ""): v for k, v in test_tx.items()}
portal = pd.read_csv(ROOT / "data/otr/pool_full_labels.csv", dtype=str).fillna("")
human = pd.read_csv(ROOT / "data/otr/pool_human_labels.csv", dtype=str).fillna("")
human = human[human.confidence != "low"]
gold = pd.read_csv(ROOT / "data/otr/test_labels_human300.csv", dtype=str).fillna("")
gold = gold[(gold.confidence != "low") & gold.file.isin(test_tx)].reset_index(drop=True)

lab = {}
for r in portal.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file] = [r.sub_issue, 1.0, "portal"]
for r in human.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file] = [r.sub_issue, 3.0, "human"]
files = sorted(lab)
texts = [pool_tx[f] for f in files]
y_sub = np.array([lab[f][0] for f in files])
w = np.array([lab[f][1] for f in files])
src = np.array([lab[f][2] for f in files])
t_files = list(gold.file)
t_texts = [test_tx[f] for f in t_files]
yt_sub, yt_2nd = np.array(gold.sub_issue), np.array(gold.secondary_sub_issue)
print(f"train {len(files)} ({int((src == 'human').sum())} human), test {len(t_files)} ({'our ASR' if a.asr else 'portal'} transcripts)", flush=True)

# ---- features: cached bge-m3 embeddings + char/word TF-IDF
emb_pool = ExamplePool(texts, list(y_sub), [""] * len(texts))
E = np.asarray(emb_pool.emb, dtype=np.float32)
Et = np.asarray(ExamplePool(t_texts, ["x"] * len(t_texts), [""] * len(t_texts)).emb, dtype=np.float32)
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=80000, sublinear_tf=True)
vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
Xc, Xw = vc.fit_transform(texts), vw.fit_transform(texts)
Xtc, Xtw = vc.transform(t_texts), vw.transform(t_texts)
X = hstack([csr_matrix(E * 2.0), Xc, Xw]).tocsr()   # embeddings scaled up: dense block competes with sparse tf-idf
Xt = hstack([csr_matrix(Et * 2.0), Xtc, Xtw]).tocsr()
print(f"features {X.shape[1]} (emb {E.shape[1]} + char {Xc.shape[1]} + word {Xw.shape[1]})", flush=True)


def report(name, pred, proba=None, classes=None, level="sub"):
    if level == "sub":
        exact = (pred == yt_sub).mean()
        alt = ((pred == yt_sub) | ((yt_2nd != "") & (pred == yt_2nd))).mean()
        gr = np.mean([grp(p) == grp(t) for p, t in zip(pred, yt_sub)])
        ca = np.mean([cat(p) == cat(t) for p, t in zip(pred, yt_sub)])
        print(f"{name:46s} exact {exact:.3f}  +2nd {alt:.3f}  group {gr:.3f}  cat {ca:.3f}", flush=True)
    elif level == "group":
        gt = np.array([grp(s) for s in yt_sub])
        print(f"{name:46s} group {np.mean(pred == gt):.3f}", flush=True)
    else:
        ct = np.array([cat(s) for s in yt_sub])
        print(f"{name:46s} category {np.mean(pred == ct):.3f}", flush=True)
    if proba is not None:
        top = proba.max(1)
        p = classes[proba.argmax(1)]
        truth = yt_sub if level == "sub" else (np.array([grp(s) for s in yt_sub]) if level == "group" else np.array([cat(s) for s in yt_sub]))
        for thr in (0.4, 0.55, 0.7, 0.85):
            m = top >= thr
            if m.sum():
                acc = np.mean(p[m] == truth[m])
                gacc = np.mean([grp(x) == grp(t) for x, t in zip(p[m], yt_sub[m])]) if level == "sub" else acc
                print(f"    p>={thr}: {m.mean():5.0%} of calls, {level} acc {acc:.3f}" + (f", group acc {gacc:.3f}" if level == "sub" else ""), flush=True)


# ---- 1. predict the sub_issue (197 classes)
from sklearn.svm import LinearSVC  # 197 classes: one-vs-rest hinge loss takes minutes; logreg took hours

pred_sub = LinearSVC(C=0.5).fit(X, y_sub, sample_weight=w).predict(Xt)
report("stack -> sub_issue (LinearSVC)", pred_sub, None, None, "sub")

# ---- 2. predict the resolution group directly (67 classes: the answer the caller gets)
y_grp = np.array([grp(s) for s in y_sub])
clf_g = LogisticRegression(C=4.0, max_iter=1500, n_jobs=-1).fit(X, y_grp, sample_weight=w)
Pg = clf_g.predict_proba(Xt)
report("stack -> resolution group (direct)", clf_g.classes_[Pg.argmax(1)], Pg, clf_g.classes_, "group")

# ---- 3. predict the category (6 classes)
y_cat = np.array([cat(s) for s in y_sub])
clf_c = LogisticRegression(C=4.0, max_iter=1500, n_jobs=-1).fit(X, y_cat, sample_weight=w)
Pc = clf_c.predict_proba(Xt)
report("stack -> category (direct)", clf_c.classes_[Pc.argmax(1)], Pc, clf_c.classes_, "cat")

# ---- 4. drop portal rows whose label's group disagrees with the human-pool neighbourhood (label noise)
hp = ExamplePool.build(ROOT / "data/otr/pool_transcripts.jsonl", ROOT / "data/otr/pool_human_labels.csv")
keep = np.ones(len(files), dtype=bool)
for i, f in enumerate(files):
    if src[i] == "portal":
        kn = hp.knn(texts[i], k=5, exclude_text=texts[i], vec=E[i])
        if grp(kn["label"]) != grp(y_sub[i]) and kn["unanimous"]:
            keep[i] = False
print(f"noise filter drops {int((~keep).sum())} of {int((src == 'portal').sum())} portal rows (unanimous human neighbourhood disagrees at group level)", flush=True)
report("stack + noise filter -> sub_issue", LinearSVC(C=0.5).fit(X[keep], y_sub[keep], sample_weight=w[keep]).predict(Xt), None, None, "sub")
for level, target, name in (("group", y_grp, "group"), ("cat", y_cat, "category")):
    c = LogisticRegression(C=4.0, max_iter=1500, n_jobs=-1).fit(X[keep], target[keep], sample_weight=w[keep])
    Pk = c.predict_proba(Xt)
    report(f"stack + noise filter -> {name}", c.classes_[Pk.argmax(1)], Pk, c.classes_, level)

# ---- 5. cascade: trust the group model above a threshold, hand the rest to a finished LLM run
gt = np.array([grp(s) for s in yt_sub])
g_pred, g_top = clf_g.classes_[Pg.argmax(1)], Pg.max(1)
for run in sorted(ROOT.glob("out/exp_otr_*_H")):
    f = run / "results.csv"
    if not f.exists():
        continue
    r = pd.read_csv(f, dtype=str).fillna("").drop_duplicates("file").set_index("file")
    if len(r) < 0.9 * len(t_files):
        continue
    llm = np.array([grp(r.sub_issue.get(x, "")) for x in t_files])
    name = run.name.replace("exp_otr_", "").replace("_H", "")
    print(f"  LLM {name:34s} group {np.mean(llm == gt):.3f}", flush=True)
    for thr in (0.55, 0.7, 0.85):
        mix = np.where(g_top >= thr, g_pred, llm)
        print(f"    cascade thr {thr}: classifier on {np.mean(g_top >= thr):.0%} of calls -> group {np.mean(mix == gt):.3f}", flush=True)

out = pd.DataFrame({"file": t_files, "gold_sub": yt_sub, "pred_sub": pred_sub,
                    "pred_group": clf_g.classes_[Pg.argmax(1)], "p_group": Pg.max(1).round(3),
                    "pred_cat": clf_c.classes_[Pc.argmax(1)], "p_cat": Pc.max(1).round(3)})
out.to_csv(ROOT / ("out/stack_test300_asr.csv" if a.asr else "out/stack_test300.csv"), index=False)
print("wrote", "out/stack_test300_asr.csv" if a.asr else "out/stack_test300.csv", flush=True)
