"""The agent's decision table: every judged situation -> the reply the judges approved.

    python scripts/build_flow_table.py        -> out/swarm/flow_table.jsonl

From every judged round (out/swarm_roundN.json + its cached grades): a reply marked "good" is kept as is; a reply
with a kb_line correction is replaced by the correction. Each row = what the caller said, what the agent had said
just before, the right reply, the case. A later round's verdict on the same situation wins. Real-caller
conversations (ids "real-") are never used: they stay an honest test. The agent answers from this table with no LLM
call when a new turn matches a row closely on both the caller's words and the previous agent line.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm(t: str) -> str:
    return " ".join(str(t).split()).strip()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


rows: dict[tuple, dict] = {}
files = sorted(ROOT.glob("out/swarm_round*.json"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
for f in files:
    rnd = int(re.sub(r"\D", "", f.stem))
    d = json.loads(f.read_text(encoding="utf-8"))
    d = d.get("result", d)
    convs = [cv for r in d.get("results", []) if r for cv in r.get("conversations", [])]
    convs += read_jsonl(ROOT / f"out/swarm/round_{rnd}/cached.jsonl")
    for cv in convs:
        if str(cv.get("id") or "").startswith("real-"):
            continue
        turns = cv.get("turns") or []
        for i, t in enumerate(turns):
            if not isinstance(t, dict) or not t.get("caller"):
                continue
            c = t.get("correction") or {}
            if t.get("verdict") == "good":
                reply, case = t.get("agent", ""), t.get("kb_case", "")
            elif c.get("type") == "kb_line" and c.get("text"):
                reply, case = c["text"], c.get("case", "")
            else:
                continue
            prev = turns[i - 1].get("agent", "") if i > 0 and isinstance(turns[i - 1], dict) else ""
            key = (norm(t["caller"]).lower(), norm(prev).lower())
            rows[key] = {"caller": norm(t["caller"]), "prev_agent": norm(prev), "reply": norm(reply), "case": case,
                         "round": rnd}
out = ROOT / "out/swarm/flow_table.jsonl"
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8")
print(f"{len(rows)} judged situations -> {out}")
