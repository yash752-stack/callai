"""Add every conversation a swarm tester created to the regression set, so later rounds replay all of them.

    python scripts/swarm_seed.py out/swarm_round1.json [more result files...]
Appends to out/swarm/regression.jsonl (one {id, area, expected_case, turns: [caller texts]} per line); a
conversation already in the set (same caller turns) is skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "out/swarm/regression.jsonl"
REG.parent.mkdir(parents=True, exist_ok=True)

have = set()
for f in (REG, ROOT / "out/swarm/realcalls.jsonl"):   # real callers are the test set: never seeded into training
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                have.add(tuple(json.loads(line)["turns"]))
n_new = 0
with REG.open("a", encoding="utf-8") as fh:
    for path in sys.argv[1:]:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d = d.get("result", d)
        tag = Path(path).stem
        for r in d.get("results", []):
            for k, cv in enumerate(r.get("conversations", [])):
                turns = tuple(t["caller"] for t in cv.get("turns", []) if t.get("caller"))
                if not turns or turns in have:
                    continue
                have.add(turns)
                fh.write(json.dumps({"id": f"{tag}-{r['area']}-{k}", "area": r["area"],
                                     "expected_case": cv.get("expected_case", ""), "turns": list(turns)},
                                    ensure_ascii=False) + "\n")
                n_new += 1
n_reg = sum(1 for x in REG.read_text(encoding="utf-8").splitlines() if x.strip())
print(f"added {n_new}; regression set now {n_reg} conversations")
