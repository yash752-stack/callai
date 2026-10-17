"""The rule check (agent_demo.known_by_rule) on the judged re-ask cases of a round (see reask_eval.py)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.argv = [sys.argv[0], "--round", sys.argv[1] if len(sys.argv) > 1 else "9"]
src = (ROOT / "scripts/reask_eval.py").read_text(encoding="utf-8")
ns: dict = {"__name__": "reask_rules", "__file__": str(ROOT / "scripts/reask_eval.py")}
exec(compile(src.split("if not a.variants:")[0], "reask_eval", "exec"), ns)
agent = (ROOT / "scripts/agent_demo.py").read_text(encoding="utf-8")
rules: dict = {"re": re}
exec(agent[agent.index("KNOWN_BY_RULE = ["):agent.index("def already_answered")], rules)
tp = fp = 0
for c in ns["cases"]:
    conv = c["messages"][1]["content"]
    callers = [ln[len("Caller: "):] for ln in conv.splitlines() if ln.startswith("Caller: ")]
    hit = rules["known_by_rule"]({"turns": [("Caller", x) for x in callers]}, c["q"])
    if hit and c["want"] == "yes":
        tp += 1
    elif hit:
        fp += 1
        print("  fair question dropped by the rule:", c["q"][:100])
n_yes = sum(c["want"] == "yes" for c in ns["cases"])
print(f"rule check: re-asks caught {tp}/{n_yes} | fair questions wrongly dropped {fp}/{len(ns['cases']) - n_yes}")
