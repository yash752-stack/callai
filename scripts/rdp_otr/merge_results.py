"""After the GPU run, on the laptop: join the box's otr_results.csv with the call report -> one Excel for the team.
    python scripts/rdp_otr/merge_results.py --report <call-report.xlsx> [--results out/rdp_otr/otr_results.csv]
Every report row keeps its columns; calls with a recording get our transcript, category, sub-category and confidence
next to Gemini's (where the portal has one). LOCAL ONLY: it holds callers' personal data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--report", required=True)
ap.add_argument("--results", default=str(ROOT / "out/rdp_otr/otr_results.csv"))
a = ap.parse_args()

rep = pd.read_excel(a.report, sheet_name=0)
res = pd.read_csv(a.results, dtype=str, encoding="utf-8-sig").fillna("")
url = rep["Recording URL"].fillna("").astype(str).str.strip()
rep["_file"] = url.str.split("/").str[-1].str.split("?").str[0].str.rsplit(".", n=1).str[0].where(url != "", "")
ours = res.rename(columns={"category": "Our Category", "sub_category": "Our Sub-Category", "confidence": "Our Confidence",
                           "needs_review": "Our Needs Review", "status": "Our Status", "transcript": "Our Transcription",
                           "summary": "Our Summary"})[["file", "Our Category", "Our Sub-Category", "Our Confidence",
                                                        "Our Needs Review", "Our Status", "Our Summary", "Our Transcription"]]
out = rep.merge(ours, how="left", left_on="_file", right_on="file").drop(columns=["_file", "file"])
dst = Path(a.results).with_name(Path(a.report).stem + "-with-our-categories.xlsx")
out.to_excel(dst, index=False)
has = out["Our Category"].fillna("") != ""
print(f"{len(out)} report rows, {int(has.sum())} with our category; "
      f"{int((out['Call Category'].fillna('') != '').sum())} with Gemini's -> {dst}")
