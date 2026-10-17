"""Our GPU results in the portal's own call-report format (same 31 columns, same rows, same order) + a side-by-side
comparison with Gemini on the calls the portal labelled.
    python scripts/rdp_otr/to_report_format.py --report <call-report.xlsx> --results <otr_results.csv>
-> out/rdp_otr/<report>_CallAI.xlsx (+ .csv) and out/rdp_otr/<report>_CallAI_vs_Gemini.xlsx
Rules (the portal's conventions): a recording we could not download -> "Recording Unavailable"; no speech or fewer
than 20 words -> "Audio Unclear" (sub-category blank, the same word in Tags); otherwise our category / sub-category
and our transcript. Columns only Gemini fills (AI Insight, Summary, Bug ..., Call Resolved, Agent Score, Audio Rating,
Language) are left blank for the calls we processed, so nothing of Gemini's is passed off as ours.
LOCAL ONLY: callers' personal data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--report", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--min-words", type=int, default=20)
a = ap.parse_args()

rep = pd.read_excel(a.report, sheet_name=0)
cols = list(rep.columns)
res = pd.read_csv(a.results, dtype=str, encoding="utf-8-sig").fillna("")
res = res.drop_duplicates("file").set_index("file")
url = rep["Recording URL"].fillna("").astype(str).str.strip()
fid = url.str.split("/").str[-1].str.split("?").str[0].str.rsplit(".", n=1).str[0].where(url != "", "")

GEMINI_ONLY = ["AI Insight", "Summary", "Bug Category", "Bug Description", "Call Resolved", "Agent Score", "Audio Rating", "Language"]
out = rep.copy()
for c in ["Call Category", "Sub-Category", "Tags", "Transcription"] + GEMINI_ONLY:
    out[c] = out[c].astype(object)
counts = {"ours": 0, "Audio Unclear": 0, "Recording Unavailable": 0, "pending (not in results yet)": 0, "no recording (missed call)": 0}
for i, f in fid.items():
    if not f:
        counts["no recording (missed call)"] += 1
        continue
    if f not in res.index or res.at[f, "status"] == "pending":
        counts["pending (not in results yet)"] += 1
        continue
    r = res.loc[f]
    words = int(r["words"] or 0) if str(r["words"]).isdigit() else 0
    if r["status"] == "ok" and words >= a.min_words:
        cat, sub, tag, tx = r["category"], r["sub_category"], "", r["transcript"]
        counts["ours"] += 1
    elif r["status"] in ("ok", "no speech"):
        cat, sub, tag, tx = "Audio Unclear", "", "Audio Unclear", r["transcript"]
        counts["Audio Unclear"] += 1
    else:                                                     # not transcribed / transcription error
        cat, sub, tag, tx = "Recording Unavailable", "", "Recording Unavailable", ""
        counts["Recording Unavailable"] += 1
    out.at[i, "Call Category"], out.at[i, "Sub-Category"], out.at[i, "Tags"] = cat, sub, tag
    out.at[i, "Transcription"] = ILLEGAL_CHARACTERS_RE.sub("", str(tx))[:32000]
    out.at[i, "Resolution Source"] = "AI"
    for c in GEMINI_ONLY:
        out.at[i, c] = None
stem = Path(a.report).stem
dst = ROOT / "out/rdp_otr"
out[cols].to_excel(dst / f"{stem}_CallAI.xlsx", index=False, sheet_name="Calls")   # the portal export's sheet name
out[cols].to_csv(dst / f"{stem}_CallAI.csv", index=False, encoding="utf-8-sig")
print("rows", len(out), "|", counts)

# ---- side by side with Gemini where the portal labelled the call ----
tax = yaml.safe_load((ROOT / "products/otr/taxonomy.yaml").read_text(encoding="utf-8"))
SUB2GRP = {m: g["id"] for g in yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"] for m in g.get("members", [])}
NAME2SUB = {s["name"].strip().lower(): s["id"] for i in tax["issues"] for s in i.get("sub_issues", [])}
cmp_rows = []
for i, f in fid.items():
    g_cat = rep.at[i, "Call Category"]
    if not f or pd.isna(g_cat) or str(g_cat).strip() == "":
        continue
    g_sub = "" if pd.isna(rep.at[i, "Sub-Category"]) else str(rep.at[i, "Sub-Category"]).strip()
    o_cat, o_sub = str(out.at[i, "Call Category"] or ""), str(out.at[i, "Sub-Category"] or "")
    if f not in res.index or res.at[f, "status"] == "pending":
        continue
    gs, os_ = NAME2SUB.get(g_sub.lower()), NAME2SUB.get(o_sub.lower())
    cmp_rows.append({
        "Call ID": rep.at[i, "Call ID"], "Call Start Time": rep.at[i, "Call Start Time"], "Recording URL": rep.at[i, "Recording URL"],
        "Gemini Category": g_cat, "Our Category": o_cat, "Category Match": str(g_cat).strip() == o_cat,
        "Gemini Sub-Category": g_sub, "Our Sub-Category": o_sub, "Sub-Category Match": bool(g_sub) and g_sub == o_sub,
        "Same Resolution Group": bool(gs and os_ and (gs == os_ or (gs in SUB2GRP and SUB2GRP.get(gs) == SUB2GRP.get(os_)))),
        "Gemini Summary": rep.at[i, "Summary"],
        "Gemini Transcription": ILLEGAL_CHARACTERS_RE.sub("", str(rep.at[i, "Transcription"] or ""))[:32000],
        "Our Transcription": ILLEGAL_CHARACTERS_RE.sub("", str(out.at[i, "Transcription"] or ""))[:32000]})
cmp_df = pd.DataFrame(cmp_rows)
if len(cmp_df):
    cmp_df.to_excel(dst / f"{stem}_CallAI_vs_Gemini.xlsx", index=False)
    real = cmp_df[~cmp_df["Gemini Category"].isin(["Audio Unclear", "Recording Unavailable"]) &
                  ~cmp_df["Our Category"].isin(["Audio Unclear", "Recording Unavailable"])]
    print(f"vs Gemini: {len(cmp_df)} calls labelled by both | special-category agreement: "
          f"{(cmp_df['Category Match'] & cmp_df['Gemini Category'].isin(['Audio Unclear','Recording Unavailable'])).sum()} "
          f"of {cmp_df['Gemini Category'].isin(['Audio Unclear','Recording Unavailable']).sum()} Gemini specials")
    if len(real):
        print(f"  on {len(real)} real conversations: category {real['Category Match'].mean():.1%} | "
              f"resolution group {real['Same Resolution Group'].mean():.1%} | sub-category {real['Sub-Category Match'].mean():.1%}")
print("->", dst / f"{stem}_CallAI.xlsx")
