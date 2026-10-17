"""OTR scoreboard: every finished run vs the Gemini (portal) baseline on the human-labelled test calls.

    python scripts/otr_scoreboard.py            # table for O3 (300) and O (100)
Also splits O3 accuracy by whether Gemini agreed with the human label (easy) or not (hard).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.taxonomy import Taxonomy  # noqa: E402

tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
g = yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))
g2 = {m: x["id"] for x in g["groups"] for m in x["members"]}
GOLD = {"H": ROOT / "data/otr/test_labels_human300.csv", "O": ROOT / "data/otr/test_labels_human100.csv"}


def cat(s):
    return tax.by_sub[s][0].id if s in tax.by_sub else "?"


def score(pred: pd.Series, gold: pd.DataFrame):
    p = pred.reindex(gold.file).fillna("").values
    y = gold.sub_issue.values
    y2 = gold.secondary_sub_issue.values
    return dict(exact=(p == y).mean(), alt=((p == y) | ((y2 != "") & (p == y2))).mean(),
                group=sum(g2.get(a, a) == g2.get(b, b) for a, b in zip(p, y)) / len(y),
                category=sum(cat(a) == cat(b) for a, b in zip(p, y)) / len(y), n=len(y))


for set_name, gold_p in GOLD.items():
    gold = pd.read_csv(gold_p, dtype=str).fillna("")
    gold = gold[gold.confidence != "low"]
    runs = sorted(d for d in ROOT.glob(f"out/exp_*_{set_name}") if (d / "results.csv").exists())
    gem = pd.read_csv(ROOT / f"out/exp_gemini_portal_{set_name}/results.csv", dtype=str).fillna("").set_index("file").sub_issue
    agree = gold.file.map(lambda f: gem.get(f, "") == gold.set_index("file").sub_issue.get(f, ""))
    print(f"\n== set {set_name}: {len(gold)} confident human-labelled calls; Gemini agrees with human on {int(agree.sum())} of them ==")
    print(f"{'run':40s} {'exact':>6s} {'+2nd':>6s} {'group':>6s} {'cat':>6s} | {'easy':>5s} {'hard':>5s}   (easy/hard = group acc where Gemini agreed / disagreed with the human)")
    rows = []
    for d in runs:
        r = pd.read_csv(d / "results.csv", dtype=str).fillna("")
        if "sub_issue" not in r or len(r) < len(gold) * 0.9:
            continue
        pred = r.drop_duplicates("file").set_index("file").sub_issue
        s = score(pred, gold)
        ge = score(pred, gold[agree.values])["group"] if agree.sum() else float("nan")
        gh = score(pred, gold[~agree.values])["group"] if (~agree).sum() else float("nan")
        rows.append((re.sub(r"^exp_|_H?$", "", d.name), s, ge, gh))
    for name, s, ge, gh in sorted(rows, key=lambda x: -x[1]["group"]):
        mark = " <- Gemini bar" if name == "gemini_portal" else ""
        print(f"{name:40s} {s['exact']:6.3f} {s['alt']:6.3f} {s['group']:6.3f} {s['category']:6.3f} | {ge:5.2f} {gh:5.2f}{mark}")
