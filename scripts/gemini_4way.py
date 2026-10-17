"""Four-way agreement with Gemini, the portal's reference: category, sub-category, transcript, context.

Everything is scored against what the portal's Gemini produced for the same call, which operations has
confirmed as the standard:

    1. category       our top-level category   == Gemini's 'Call Category'
    2. sub-category   our sub-category name    == Gemini's 'Sub-Category'
    3. transcript     word error rate of our transcript against Gemini's 'Transcription'
    4. context        did we understand the call the way Gemini did? Our summary and Gemini's summary are
                      embedded; we count how often our summary is closest to Gemini's summary of the SAME call
                      out of all of them (no threshold to tune), and report the mean similarity against a
                      random-pair baseline so the number has an anchor.

    python scripts/gemini_4way.py                          # our standalone pipeline on the 300 held-out calls
    python scripts/gemini_4way.py --run exp_otr_qwen4b_knnhyb_hpool_H --label "portal transcripts"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
_src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(_src[: _src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="exp_otr_qwen4b_knnhyb_ft_portalpool_Q")
ap.add_argument("--transcripts", default="data/otr/asr_test_ft_rom.jsonl",
                help="our transcripts for the WER column ('' to skip)")
ap.add_argument("--export", default=r"C:\Users\yash.chaudhary\Downloads\call-report-all-to-today.xlsx")
ap.add_argument("--label", default="our standalone pipeline (our audio -> our ASR -> our classifier)")
a = ap.parse_args()

ex = pd.read_excel(a.export, "Calls")
ex["fid"] = ex["Recording URL"].astype(str).str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0]
ex = ex[ex["Transcription"].notna()].drop_duplicates("fid", keep="last").set_index("fid")

rows = [json.loads(l) for l in (ROOT / "out" / a.run / "results.jsonl").read_text(encoding="utf-8").split(chr(10)) if l.strip()]
ours = {str(r["file"]).replace(".wav", ""): r.get("segregation") or {} for r in rows}
tx = {}
if a.transcripts:
    tx = {json.loads(l)["file"]: json.loads(l)["dialogue"]
          for l in (ROOT / a.transcripts).read_text(encoding="utf-8").split(chr(10)) if l.strip()}
files = [f for f in ours if f in ex.index]
print(f"{a.label}")
print(f"{len(files)} calls with both our output and Gemini's", flush=True)

g = ex.loc[files]
OURS_ONLY = {"Audio Unclear", "Unrelated / Wrong Call", "Post-Application & Status Updates"}
scorable = [f for f in files if str(g.loc[f, "Call Category"]) not in OURS_ONLY and pd.notna(g.loc[f, "Call Category"])]
cat = np.mean([ours[f].get("issue_name") == g.loc[f, "Call Category"] for f in scorable])
sub = np.mean([ours[f].get("sub_issue_name") == g.loc[f, "Sub-Category"] for f in scorable])
n_unc = len(files) - len(scorable)

wer = None
if tx:
    w = [jiwer.wer(ac.norm(str(g.loc[f, "Transcription"])), ac.norm(tx[f])) for f in files if f in tx and tx[f].strip()]
    wer = float(np.mean(w))

ok = [f for f in files if (ours[f].get("summary") or "").strip() and pd.notna(g.loc[f, "Summary"])]
O = np.asarray(ExamplePool([ours[f]["summary"] for f in ok], ["x"] * len(ok), [""] * len(ok)).emb, dtype=np.float32)
G = np.asarray(ExamplePool([str(g.loc[f, "Summary"]) for f in ok], ["x"] * len(ok), [""] * len(ok)).emb, dtype=np.float32)
S = O @ G.T                                         # ours (rows) against every Gemini summary (columns)
same = float(np.mean(np.diag(S)))
rng = np.random.default_rng(7)
perm = rng.permutation(len(ok))
rand = float(np.mean(S[np.arange(len(ok)), perm]))
top1 = float(np.mean(S.argmax(1) == np.arange(len(ok))))
top3 = float(np.mean([i in np.argsort(-S[i])[:3] for i in range(len(ok))]))

print()
print(f"  1. category      {cat:6.1%}   (on {len(scorable)} calls; {n_unc} that Gemini filed as Audio Unclear / Wrong Call left out)")
print(f"  2. sub-category  {sub:6.1%}")
if wer is not None:
    print(f"  3. transcript    WER {wer:.3f}   ->  {100 * (1 - wer):.0f} if Gemini = 100")
print(f"  4. context       our summary picks out Gemini's summary of the same call: {top1:.1%} first, {top3:.1%} in top 3")
print(f"                   similarity to the same call {same:.3f} vs a random call {rand:.3f}")
