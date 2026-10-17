"""Case retrieval on the swarm regression set: does the first caller turn find the expected case?

Needs agent_demo running with CALLAI_CARDS_COMPARE=1 (both card indexes loaded).
    python scripts/route_eval.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
rows = [json.loads(x) for x in (ROOT / "out/swarm/regression.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
texts = [r["turns"][0] for r in rows]
want = [set(re.findall(r"[A-Z]{2,5}-[A-Z0-9]+-\d{3}", r.get("expected_case", ""))) for r in rows]
top = []
for i in range(0, len(texts), 20):
    top += httpx.post("http://127.0.0.1:8102/api/debug_route", json={"texts": texts[i:i + 20]}, timeout=300).json()["top"]
for ver in top[0]:
    n = sum(1 for w in want if w)
    h1 = sum(1 for t, w in zip(top, want) if w and t[ver][0] in w)
    h3 = sum(1 for t, w in zip(top, want) if w and set(t[ver][:3]) & w)
    h5 = sum(1 for t, w in zip(top, want) if w and set(t[ver][:5]) & w)
    print(f"{ver}: top1 {h1}/{n} ({h1 / n:.0%})  top3 {h3}/{n} ({h3 / n:.0%})  top5 {h5}/{n} ({h5 / n:.0%})")
