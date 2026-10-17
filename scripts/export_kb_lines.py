"""Every KB case's exact speakable lines (as the agent offers them) + facts, for the local judge.

    python scripts/export_kb_lines.py        (the agent must be running)   -> out/swarm/kb_lines.json
Re-run after each ingest: accepted drafted lines change the inventory.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
K = {c["case_id"]: c for c in json.loads((ROOT / "out/ivr_kb/IVR_KB_Output/KB_Cases.json").read_text(encoding="utf-8"))}
out, glob = {}, []
with httpx.Client(timeout=60) as c:
    for cid in K:
        j = c.get("http://127.0.0.1:8102/api/lines", params={"case": cid}).json()
        glob = j.get("global") or glob
        dns = K[cid].get("do_not_say") or []
        out[cid] = {"title": K[cid].get("sub_category", ""), "lines": j.get("lines") or [],
                    "facts": str(K[cid].get("verified_resolution", ""))[:700],
                    "do_not_say": "; ".join(map(str, dns if isinstance(dns, list) else [dns]))[:300]}
(ROOT / "out/swarm/kb_lines.json").write_text(json.dumps({"cases": out, "global": glob}, ensure_ascii=False), encoding="utf-8")
print(f"{len(out)} cases, {sum(len(v['lines']) for v in out.values())} lines, {len(glob)} KB-wide lines -> out/swarm/kb_lines.json")
