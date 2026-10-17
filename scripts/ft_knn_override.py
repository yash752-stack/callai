"""Apply the served kNN override to the Kaggle fine-tune's predictions, offline.

The fine-tuned model was evaluated on Kaggle with a single greedy pass. Production adds one rule on
top: when the three nearest hand-labelled calls agree, their label wins. That rule needs no GPU, so
we can measure the fine-tune's real served accuracy here instead of re-running it.

    python scripts/ft_knn_override.py out/kaggle_ft_err/test_predictions.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402

pred_path = Path(sys.argv[1] if len(sys.argv) > 1 else "out/kaggle_ft_err/test_predictions.csv")
G = {m: x["id"] for x in yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"] for m in x["members"]}
grp = lambda s: G.get(s, s)

tx = {json.loads(l)["file"]: json.loads(l)["dialogue"]
      for l in (ROOT / "data/otr/test_transcripts.jsonl").read_text(encoding="utf-8").split(chr(10)) if l.strip()}
pred = pd.read_csv(pred_path, dtype=str).fillna("")
pool = ExamplePool.build(ROOT / "data/otr/pool_transcripts.jsonl", ROOT / "data/otr/pool_human_labels.csv")
print(f"{len(pred)} predictions | retrieval pool {len(pool.texts)} hand-labelled calls", flush=True)


def score(col):
    ex = float((pred[col] == pred.gold_sub).mean())
    gr = float((pred[col].map(grp) == pred.gold_sub.map(grp)).mean())
    return ex, gr


rows, over = [], 0
for r in pred.itertuples():
    k = pool.knn(tx[r.file], k=3)
    if k["unanimous"] and k["label"] != r.pred_sub:
        rows.append(k["label"])
        over += 1
    else:
        rows.append(r.pred_sub)
pred["pred_knn"] = rows

ex0, gr0 = score("pred_sub")
ex1, gr1 = score("pred_knn")
print(f"fine-tune alone          exact {ex0:.3f}  group {gr0:.3f}")
print(f"+ kNN unanimous override exact {ex1:.3f}  group {gr1:.3f}   ({over} of {len(pred)} calls overridden)")
print(f"(bar: Gemini exact 0.366 group 0.679 | untrained 4B + kNN hybrid exact 0.545 group 0.797)")
pred.to_csv(ROOT / "out/ft_knn_override.csv", index=False)
