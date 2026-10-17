"""Show the result of the last call that live_call.py handled.

    python scripts/last_call.py              # the most recent call
    python scripts/last_call.py --n 5        # a one-line summary of the last five instead
    python scripts/last_call.py --json       # the raw record, for piping somewhere else

Reads data/live/live_results.jsonl, which live_call.py appends one line to per call.
"""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")      # models are cached; never wait on the network
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

LOG = ROOT / "data/live/live_results.jsonl"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=0, help="list this many recent calls instead of showing the last one")
ap.add_argument("--json", action="store_true", help="print the raw record")
ap.add_argument("--result", action="store_true", help="the label only, without the transcript")
ap.add_argument("--hinglish", action="store_true",
                help="romanise the transcript for display (the LLM rewords some lines: check against the original)")
a = ap.parse_args()

if not LOG.exists():
    print(f"No calls yet: {LOG} does not exist.")
    print("Record one first with:  python scripts/live_call.py --product otr")
    raise SystemExit(1)

rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").split(chr(10)) if line.strip()]
if not rows:
    print(f"No calls yet: {LOG} is empty.")
    raise SystemExit(1)

if a.n:
    print(f"last {min(a.n, len(rows))} of {len(rows)} calls")
    for r in rows[-a.n:]:
        s = r.get("segregation") or {}
        print(f"  {str(r.get('file', '?'))[:28]:30s} {str(r.get('duration_s', '')):>7s}s  "
              f"{str(s.get('sub_issue', '-'))[:38]:40s} conf {s.get('confidence', '-')}"
              + ("  REVIEW" if s.get("needs_review") else ""))
    raise SystemExit(0)

row = rows[-1]
if a.json:
    print(json.dumps(row, ensure_ascii=False, indent=1))
    raise SystemExit(0)

if a.result:                              # just the decision, for pasting into a ticket
    s = row.get("segregation") or {}
    w = 13
    for k, v in (("category", f"{s.get('issue_name')}  ({s.get('issue')})"),
                 ("sub-category", f"{s.get('sub_issue_name')}  ({s.get('sub_issue')})"),
                 ("confidence", f"{s.get('confidence')}   needs review: {s.get('needs_review')}"),
                 ("summary", s.get("summary")), ("evidence", s.get("evidence")), ("note", s.get("note"))):
        if v:
            print(f"{k:<{w}}: {v}")
    raise SystemExit(0)

from callai.hinglish import to_hinglish  # noqa: E402
from live_call import show  # noqa: E402  - same layout as the live run prints

if a.hinglish:                            # off by default: romanising loses words
    row = {**row, "dialogue": to_hinglish(row.get("dialogue") or "")}

show(row)
print(f"call {len(rows)} in {LOG}")
