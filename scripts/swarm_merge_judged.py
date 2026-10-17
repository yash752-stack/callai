"""Put a round's judged slices together, once every slice is judged (by the external judge, JUDGE_RUNBOOK.md).

    python scripts/swarm_merge_judged.py --round 12
Reads out/swarm/round_N/slice_k.jsonl and out/swarm/round_N/judged/slice_k.json; when every slice has its judged
file, writes out/swarm_roundN.json in the format swarm_ingest.py reads and prints "complete". Otherwise prints
"incomplete: k, k, ..." and writes nothing. A judged file that is not valid JSON is moved aside (judged/bad/) so
the slice is judged again.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, required=True)
a = ap.parse_args()
d = ROOT / f"out/swarm/round_{a.round}"
slices = sorted(d.glob("slice_*.jsonl"), key=lambda p: int(p.stem.split("_")[1]))
results, missing = [], []
for s in slices:
    if not s.read_text(encoding="utf-8").strip():
        continue                                     # an empty slice needs no judge
    j = d / "judged" / f"{s.stem}.json"
    if not j.exists():
        missing.append(s.stem)
        continue
    try:
        r = json.loads(j.read_text(encoding="utf-8"))
        assert isinstance(r.get("conversations"), list) and r["conversations"]
    except Exception:                                # noqa: BLE001 - broken output: judge it again
        bad = d / "judged" / "bad"
        bad.mkdir(exist_ok=True)
        shutil.move(str(j), str(bad / j.name))
        missing.append(s.stem)
        continue
    results.append(r)
if missing:
    print("incomplete: " + ", ".join(missing))
    raise SystemExit(1)
turns = [t for r in results for c in r["conversations"] for t in c.get("turns", [])]
good = sum(t.get("verdict") == "good" for t in turns)
(ROOT / f"out/swarm_round{a.round}.json").write_text(json.dumps(
    {"result": {"round": a.round, "total": len(turns), "good": good, "results": results}}, ensure_ascii=False),
    encoding="utf-8")
print(f"complete: {len(results)} slices, {len(turns)} judged replies, {good} good")
