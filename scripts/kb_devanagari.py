"""Write the KB's spoken replies in Devanagari, so the Hindi voice (Piper Pratham) reads them naturally.

The KB stores each case's "Recommended response (spoken)" in romanised Hinglish; Hindi voices are built for
Devanagari and read Roman letters with English rules. This changes the SCRIPT only, word by word, from a fixed
dictionary (products/otr/kb_devanagari_lexicon.json, 1,280 words - every word the 317 replies use). Nothing is
generated, so no word can be added, dropped or changed in meaning. (A local LLM was tried first and rewrote facts:
"pati paksh" became "pita paksh", husband's side to father's side, so it is not used.)

Rules on top of the dictionary: acronyms are spoken letter by letter (OTR -> ओ टी आर) unless they are words (PAN,
TET, VIEW); numbers, dates, money and percentages become spoken Hindi; URLs are read part by part; "use" is यूज़
before a verb (browser use kariye) and उसे otherwise.

    python scripts/kb_devanagari.py

Writes out/kb_replies_devanagari.jsonl: {case, category, calls, roman, devanagari, placeholder, unknown}.
`placeholder` marks the replies whose KB text still has "[OFFICIAL HELPLINE / EMAIL - to be confirmed]": those
need the real number before going live. A word missing from the dictionary is listed in `unknown` and left as is.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from callai.devanagari import convert  # noqa: E402

SRC = ROOT / "out/ivr_kb/IVR_KB_Output/Candidate_Query_Response_Dataset.jsonl"
OUT = ROOT / "out/kb_replies_devanagari.jsonl"

rows = [json.loads(line) for line in SRC.open(encoding="utf-8")]
calls = Counter(r["Case ID"] for r in rows)
first = {}
for r in rows:
    if r["Recommended response (spoken)"] and r["Case ID"] not in first:
        first[r["Case ID"]] = r
cases = sorted(first, key=lambda c: -calls[c])

n_ph, unk = 0, Counter()
with OUT.open("w", encoding="utf-8") as fh:
    for c in cases:
        r = first[c]
        roman = " ".join(r["Recommended response (spoken)"].split())
        dev, ph, unknown = convert(roman)
        n_ph += ph
        unk.update(unknown)
        fh.write(json.dumps({"case": c, "category": r["Category"], "calls": calls[c], "roman": roman,
                             "devanagari": dev, "placeholder": ph, "unknown": unknown}, ensure_ascii=False) + "\n")
print(f"{len(cases)} replies written to {OUT}")
print(f"{n_ph} still contain the helpline/email placeholder (need the real contact before going live)")
print(f"words not in the dictionary: {sum(unk.values())} ({len(unk)} distinct) {unk.most_common(30)}")
