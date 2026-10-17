"""Score a results.csv against a gold label file.

    python scripts/eval.py out/local/results.csv data/labels/connectview_gold.csv

Prints issue / sub-issue accuracy, per-issue precision and recall, the most common
confusions, and writes <results dir>/disagreements.csv for review. Gold rows with
confidence=low are reported separately: they are the calls a human could not label
with certainty either, so they do not count against the model in the headline number.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


def main(pred_path: str, gold_path: str, out: str | None = None, groups: str | None = None) -> None:
    pred = pd.read_csv(pred_path, dtype=str).fillna("")
    gold = pd.read_csv(gold_path, dtype=str).fillna("")
    df = gold.merge(pred, on="file", how="left", suffixes=("_gold", "_pred"))
    g2 = None
    if groups:  # resolution groups: sub-categories an agent handles the same way count as a match
        import yaml

        raw = yaml.safe_load(Path(groups).read_text(encoding="utf-8"))
        g2 = {m: g["id"] for g in raw["groups"] for m in g["members"]}
    missing = df["sub_issue_pred"].eq("") | df["sub_issue_pred"].isna()
    if missing.any():
        print(f"WARNING {missing.sum()} gold files have no prediction (not in {pred_path}); scored as wrong")
        df.loc[missing, ["issue_pred", "sub_issue_pred"]] = "MISSING"
    df["sub_ok"] = df["sub_issue_gold"] == df["sub_issue_pred"]
    df["issue_ok"] = df["issue_gold"] == df["issue_pred"]
    # a secondary gold label counts too: the call had two purposes and the model picked the other
    if "secondary_sub_issue" in df:
        alt = (df["secondary_sub_issue"] != "") & (df["secondary_sub_issue"] == df["sub_issue_pred"])
        df["sub_ok_alt"] = df["sub_ok"] | alt
    else:
        df["sub_ok_alt"] = df["sub_ok"]

    conf = df["confidence_gold"] if "confidence_gold" in df else df.get("confidence", pd.Series("high", index=df.index))
    sure = df[conf != "low"]
    print(f"gold: {len(df)} calls, {len(sure)} labelled with confidence (excluding low)\n")
    for name, d in (("all gold", df), ("confident gold only", sure)):
        extra = ""
        if g2 is not None:
            grp_ok = d["sub_issue_gold"].map(g2) == d["sub_issue_pred"].map(g2)
            extra = f"   group acc {grp_ok.mean():.3f}"
        print(f"{name:22s} issue acc {d['issue_ok'].mean():.3f}   sub-issue acc {d['sub_ok'].mean():.3f}"
              f"   sub-issue acc incl. secondary {d['sub_ok_alt'].mean():.3f}{extra}   (n={len(d)})")

    # review queue: does the model's own flag catch its mistakes?
    if "needs_review" in df:
        flagged = df["needs_review"].str.lower().eq("true")
        wrong = ~df["sub_ok_alt"]
        print(f"\nreview flag: {flagged.sum()} flagged; of the {wrong.sum()} wrong calls {int((flagged & wrong).sum())} were flagged"
              f"; of the {int((~wrong).sum())} right calls {int((flagged & ~wrong).sum())} were flagged")

    print("\nper issue (confident gold):")
    rows = []
    for iss in sorted(set(sure["issue_gold"]) | set(sure["issue_pred"])):
        g = sure["issue_gold"] == iss
        p = sure["issue_pred"] == iss
        tp = int((g & p).sum())
        rows.append((iss, int(g.sum()), int(p.sum()), tp / max(1, p.sum()), tp / max(1, g.sum())))
    print(pd.DataFrame(rows, columns=["issue", "gold_n", "pred_n", "precision", "recall"]).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\ntop confusions (gold sub-issue -> predicted), confident gold:")
    c = Counter(zip(sure.loc[~sure["sub_ok_alt"], "sub_issue_gold"], sure.loc[~sure["sub_ok_alt"], "sub_issue_pred"]))
    for (g, p), n in c.most_common(15):
        print(f"  {n:3d}  {g}  ->  {p}")

    out_path = Path(out) if out else Path(pred_path).parent / "disagreements.csv"
    cols = [c for c in ["file", "confidence_gold", "issue_gold", "sub_issue_gold", "secondary_sub_issue", "note",
                        "issue_pred", "sub_issue_pred", "confidence_pred", "needs_review", "summary", "evidence", "dialogue"] if c in df]
    dis = df.loc[~df["sub_ok_alt"], cols].copy()
    if "dialogue" in dis:
        dis["dialogue"] = dis["dialogue"].str.slice(0, 600)
    dis.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n{len(dis)} disagreements -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", help="results.csv from the pipeline")
    ap.add_argument("gold", help="labels csv: file,issue,sub_issue,confidence[,secondary_sub_issue,note]")
    ap.add_argument("--out", help="where to write disagreements.csv")
    ap.add_argument("--groups", help="groups.yaml: score at resolution-group level too")
    a = ap.parse_args()
    sys.exit(main(a.pred, a.gold, a.out, a.groups))
