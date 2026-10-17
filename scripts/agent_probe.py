"""Talk to the running helpline agent (scripts/agent_demo.py on :8102) and look up KB ground truth - for testers.

    python scripts/agent_probe.py --turns "Sir meri fee receipt nahi aa rahi" "Haan payment ho gaya tha"
        one conversation, one caller turn per argument; prints each turn as JSON:
        {"turn", "caller", "agent", "kb_case", "kb_case_name", "category", "sub_category"}
    python scripts/agent_probe.py --show-case PAY-RCPT-001      # a KB case: title, resolution, model dialogue
    python scripts/agent_probe.py --find receipt payment         # KB cases whose title/intent match ALL words
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8102"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

ap = argparse.ArgumentParser()
ap.add_argument("--turns", nargs="+")
ap.add_argument("--show-case")
ap.add_argument("--find", nargs="+")
ap.add_argument("--lines", help="the exact approved lines the agent can say for this case (copy corrections from here)")
a = ap.parse_args()

if a.lines:
    j = httpx.get(f"{API}/api/lines", params={"case": a.lines}, timeout=60).json()
    print(f"{a.lines}: {j['title']}")
    for i, x in enumerate(j["lines"], 1):
        print(f"  K{i}: {x}")
    print("KB-wide lines:")
    for i, x in enumerate(j["global"], 1):
        print(f"  G{i}: {x}")
    sys.exit(0)

if a.show_case or a.find:
    K = json.loads((ROOT / "out/ivr_kb/IVR_KB_Output/KB_Cases.json").read_text(encoding="utf-8"))
    if a.find:
        words = [w.lower() for w in a.find]
        for c in K:
            blob = f"{c['case_id']} {c['sub_category']} {c.get('intent', '')}".lower()
            if all(w in blob for w in words):
                print(f"{c['case_id']:20s} {c['sub_category']}")
    if a.show_case:
        c = next((x for x in K if x["case_id"] == a.show_case), None)
        if not c:
            sys.exit(f"no case {a.show_case}")
        print(json.dumps({k: c.get(k) for k in ("case_id", "category", "sub_category", "intent", "verified_resolution",
                                                "clarification_questions", "sample_dialogue", "do_not_say",
                                                "escalation_condition")}, ensure_ascii=False, indent=1))
    sys.exit(0)

c = httpx.Client(timeout=120)
sid = c.post(f"{API}/api/start").json()["sid"]
for i, t in enumerate(a.turns or [], 1):
    j = c.post(f"{API}/api/turn", params={"sid": sid}, json={"text": t}).json()
    lab = j.get("labels") or {}
    print(json.dumps({"turn": i, "caller": j.get("caller", t), "agent": j.get("agent"), "kb_case": lab.get("kb_case"),
                      "kb_case_name": lab.get("kb_case_name"), "category": lab.get("category"),
                      "sub_category": lab.get("sub_category")}, ensure_ascii=False))
