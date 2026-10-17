"""Turn the judges' quoted KB lines from earlier rounds into lessons, before judges wrote structured corrections.

Rounds 1-2 judges explained bad replies like "KB line exists: 'Password reset ka official tareeka ...'". Every
quote that maps to a real approved line of the right case (the running agent's /api/lines) becomes a lesson:
caller said X -> right reply Y (wrong reply Z).

    python scripts/swarm_bootstrap_lessons.py out/swarm_round1.json out/swarm_round2.json
"""
from __future__ import annotations

import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8102"
MEM = ROOT / "out/swarm/memory.jsonl"
QUOTE = re.compile(r"'([^']{20,400})'")
CASE_ID = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]+-\d{3}\b")
_lines: dict[str, list[str]] = {}


def norm(t: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())


def lines_of(case: str) -> list[str]:
    if case not in _lines:
        j = httpx.get(f"{API}/api/lines", params={"case": case}, timeout=60).json()
        _lines[case] = j["lines"] + j["global"]
    return _lines[case]


def map_quote(q: str, cases: list[str]) -> tuple[str, str] | None:
    nq = norm(q)
    best = (0.0, None, None)
    for c in cases:
        for ln in lines_of(c):
            nl = norm(ln)
            if len(nq) >= 15 and (nq in nl or nl in nq):
                return c, ln
            r = SequenceMatcher(None, nq, nl).ratio()
            if r > best[0]:
                best = (r, c, ln)
    return (best[1], best[2]) if best[0] >= 0.82 else None


seen = set()
if MEM.exists():
    for line in MEM.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            seen.add((norm(r["caller"]), norm(r["good_reply"])))
MEM.parent.mkdir(parents=True, exist_ok=True)
added = tried = 0
with MEM.open("a", encoding="utf-8") as fh:
    for path in sys.argv[1:]:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d = d.get("result", d)
        for r in d.get("results", []):
            for cv in r.get("conversations", []):
                cases = list(dict.fromkeys(CASE_ID.findall(cv.get("expected_case", "") + " " + cv.get("fix_hint", ""))))
                for i, t in enumerate(cv.get("turns", [])):
                    if t.get("verdict") == "good":
                        continue
                    cs = list(dict.fromkeys(cases + CASE_ID.findall(t.get("why", ""))))[:4]
                    if not cs:
                        continue
                    for q in QUOTE.findall(t.get("why", "")):
                        if norm(q) in norm(t.get("agent", "")):      # a quote of what the bot said, not the fix
                            continue
                        tried += 1
                        m = map_quote(q, cs)
                        if not m:
                            continue
                        case, good = m
                        key = (norm(t["caller"]), norm(good))
                        if key in seen or norm(good) in norm(t.get("agent", "")):
                            continue
                        seen.add(key)
                        prev = cv["turns"][i - 1]["agent"] if i > 0 else ""
                        fh.write(json.dumps({"case": case, "caller": t["caller"], "prev_agent": prev,
                                             "bad_reply": t.get("agent", ""), "good_reply": good,
                                             "why": t.get("why", "")[:300], "round": Path(path).stem},
                                            ensure_ascii=False) + "\n")
                        added += 1
                        break
print(f"quotes tried {tried}, lessons added {added}, memory now {len(seen)}")
