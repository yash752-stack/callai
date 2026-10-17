"""kNN-only scoring of labelled pools against a human reference (no LLM): which pool / k is best?

    python scripts/knn_eval.py --test data/otr/test100_transcripts.jsonl --gold data/otr/test_labels_human100.csv \
        --groups products/otr/groups.yaml --pools g1261=data/otr/pool_transcripts.jsonl,data/otr/pool_labels.csv ...
"""
from __future__ import annotations

import argparse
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--groups")
    ap.add_argument("--product", default="otr")
    ap.add_argument("--pools", nargs="+", required=True, help="name=transcripts.jsonl,labels.csv")
    ap.add_argument("--ks", default="1,3,5,7,10,15")
    a = ap.parse_args()
    tax = Taxonomy.load(ROOT / "products" / a.product / "taxonomy.yaml")
    g2 = {}
    if a.groups:
        raw = yaml.safe_load(Path(a.groups).read_text(encoding="utf-8"))
        g2 = {m: g["id"] for g in raw["groups"] for m in g["members"]}
    rows = {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in Path(a.test).read_text(encoding="utf-8").splitlines() if l.strip()}
    gold = pd.read_csv(a.gold, dtype=str).fillna("")
    gold = gold[gold.file.isin(rows) & (gold.confidence != "low")]
    print(f"test {len(gold)} confident human-labelled calls")
    ks = [int(k) for k in a.ks.split(",")]
    for spec in a.pools:
        name, rest = spec.split("=", 1)
        tr, lb = rest.split(",")
        pool = ExamplePool.build(tr, lb)
        q = pool.model.encode([rows[f] for f in gold.file], normalize_embeddings=True, batch_size=8, show_progress_bar=False)
        sims = q @ pool.emb.T  # (n_test, n_pool)
        order = np.argsort(-sims, axis=1)
        labels = np.array(pool.labels)
        print(f"\npool {name}: {len(pool.texts)} examples")
        for k in ks:
            pred, unan = [], []
            for i in range(len(gold)):
                idx = order[i, :k]
                w: dict[str, float] = {}
                for j in idx:
                    w[labels[j]] = w.get(labels[j], 0.0) + float(sims[i, j])
                pred.append(max(w, key=w.get))
                unan.append(len(w) == 1)
            pred = np.array(pred)
            gs = gold.sub_issue.values
            exact = (pred == gs).mean()
            grp = np.mean([g2.get(p, p) == g2.get(g, g) for p, g in zip(pred, gs)]) if g2 else float("nan")
            cat = np.mean([tax.by_sub[p][0].id == tax.by_sub[g][0].id if p in tax.by_sub and g in tax.by_sub else False for p, g in zip(pred, gs)])
            unan = np.array(unan)
            u_acc = (pred[unan] == gs[unan]).mean() if unan.any() else float("nan")
            print(f"  k={k:2d}  exact {exact:.3f}  group {grp:.3f}  category {cat:.3f}   unanimous {unan.mean():.0%} of calls, exact acc among them {u_acc:.3f}")


if __name__ == "__main__":
    main()
