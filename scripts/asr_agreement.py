"""Word-by-word agreement between our ASR and the portal's Gemini transcripts, at scale.

Runs over every call where we hold both transcripts (the 300 test calls and the 1,261 pool calls) and
reports where the words actually differ: how much is orthography we can normalise away, and how much
is the two systems genuinely hearing different things.

    python scripts/asr_agreement.py
    python scripts/asr_agreement.py --top 40      # more of the confusion table

Gemini is the reference in the WER sense only. It is not ground truth: against an independent third
ASR our transcripts recover more of what was said (0.889 vs 0.760), so a mismatch is not our error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]   # asr_compare parses argv at import
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=25)
a = ap.parse_args()

PAIRS = [("data/otr/test_transcripts.jsonl", "data/otr/asr_test_tx.jsonl"),
         ("data/otr/pool_transcripts.jsonl", "data/otr/asr_pool_tx.jsonl"),
         ("data/otr/pool_full_transcripts.jsonl", "data/otr/asr_other_tx.jsonl")]


def read(p):
    return {json.loads(l)["file"]: json.loads(l)["dialogue"]
            for l in (ROOT / p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


portal, ours = {}, {}
for pp, op in PAIRS:
    portal.update(read(pp))
    ours.update(read(op))
files = [f for f in portal if f in ours and portal[f].strip() and ours[f].strip()]
print(f"{len(files)} calls hold both transcripts", flush=True)

lit, pho, conf = [], [], Counter()
ins = dels = subs = hits = 0
for f in files:
    p_lit, o_lit = ac.norm(portal[f]), ac.norm(ours[f])
    p_pho, o_pho = ac.norm(portal[f], True), ac.norm(ours[f], True)
    if not p_lit.split() or not o_lit.split():
        continue
    lit.append(jiwer.wer(p_lit, o_lit))
    out = jiwer.process_words(p_pho, o_pho)
    pho.append(out.wer)
    ins += out.insertions
    dels += out.deletions
    subs += out.substitutions
    hits += out.hits
    pw, ow = p_pho.split(), o_pho.split()
    pl, ol = ac.norm(portal[f]).split(), ac.norm(ours[f]).split()
    for chunk in out.alignments[0]:
        if chunk.type == "substitute":
            for i, j in zip(range(chunk.ref_start_idx, chunk.ref_end_idx), range(chunk.hyp_start_idx, chunk.hyp_end_idx)):
                if i < len(pl) and j < len(ol) and i < len(pw) and j < len(ow) and pw[i] != ow[j]:
                    conf[(pl[i], ol[j])] += 1   # only where the phonetic codes really differ

tot = hits + subs + dels + ins
print(f"""
literal words   : WER {np.mean(lit):.3f}   median {np.median(lit):.3f}
phonetic words  : WER {np.mean(pho):.3f}   median {np.median(pho):.3f}   best 10% {np.percentile(pho, 10):.3f}   worst 10% {np.percentile(pho, 90):.3f}
agreement       : {hits / max(tot, 1):.1%} of aligned words match phonetically
where it differs: substitutions {subs / max(tot, 1):.1%}   we heard extra {ins / max(tot, 1):.1%}   we missed {dels / max(tot, 1):.1%}
calls under 0.35 phonetic WER: {sum(1 for w in pho if w < 0.35)} of {len(pho)}""", flush=True)

print(f"\ntop {a.top} word pairs behind the substitutions (portal -> ours):")
for (p_w, o_w), c in conf.most_common(a.top):
    print(f"  {c:5d}  {p_w:<22s} -> {o_w}")

conf_csv = ROOT / "out/asr_confusions.csv"
conf_csv.write_text("portal,ours,count" + chr(10) + chr(10).join(
    f'"{p_w}","{o_w}",{c}' for (p_w, o_w), c in conf.most_common(4000)), encoding="utf-8")
print(f"wrote {conf_csv}")
out_csv = ROOT / "out/asr_agreement.csv"
out_csv.write_text("file,literal_wer,phonetic_wer" + chr(10)
                   + chr(10).join(f"{f},{l:.3f},{p:.3f}" for f, l, p in zip(files, lit, pho)), encoding="utf-8")
print(f"\nwrote {out_csv}")
