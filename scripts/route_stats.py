"""Routing in a replayed round: does the agent's case match the tester's expected case?

    python scripts/route_stats.py 7 8
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for n in sys.argv[1:]:
    rows = [json.loads(x) for x in (ROOT / f"out/swarm/round_{n}/transcripts.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    first = every = moved = turns = 0
    for r in rows:
        want = set(re.findall(r"[A-Z]{2,5}-[A-Z0-9]+-\d{3}", r.get("expected_case", "")))
        cases = [t.get("kb_case") or "" for t in r["turns"]]
        first += cases[0] in want
        every += sum(c in want for c in cases)
        turns += len(cases)
        moved += sum(a != b for a, b in zip(cases, cases[1:]))
    print(f"round {n}: {len(rows)} calls | first turn on the expected case {first / len(rows):.0%} | "
          f"turns on it {every / turns:.0%} | case changes {moved} in {turns} turns")
