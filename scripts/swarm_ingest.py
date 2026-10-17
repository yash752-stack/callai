"""Learn from a judged round: score it, store the corrections as lessons, add checked new lines.

    python scripts/swarm_ingest.py --round 3 --result <workflow output file>

For every reply the judges did not mark "good" they give the right reply:
  kb_line  - an existing approved line (checked against the running agent's /api/approved);
  new_line - a line drafted strictly from a KB fact, accepted only if the quoted fact appears word for word in
             that KB case and every number in the line appears in the fact; stored in
             products/otr/kb_extra_lines.json as "ai-drafted" (pending ops review).
Accepted corrections become lessons in out/swarm/memory.jsonl (caller said X -> right reply Y, wrong reply Z).
The score goes to out/swarm/scoreboard.md. Restart the agent afterwards so it loads the new lines and lessons.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8102"
EXTRA = ROOT / "products/otr/kb_extra_lines.json"
MEM = ROOT / "out/swarm/memory.jsonl"
BOARD = ROOT / "out/swarm/scoreboard.md"
ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--result", required=True)
a = ap.parse_args()

d = json.loads(Path(a.result).read_text(encoding="utf-8"))
d = d.get("result", d)
K = {c["case_id"]: c for c in json.loads((ROOT / "out/ivr_kb/IVR_KB_Output/KB_Cases.json").read_text(encoding="utf-8"))}
NUM = re.compile(r"\d[\d,./-]*")


def norm(t: str) -> str:
    return " ".join(str(t).split()).lower()


def fact_ok(case: str, fact: str, line: str) -> bool:
    if case not in K or len(fact.split()) < 4:
        return False
    blob = norm(json.dumps(K[case], ensure_ascii=False).replace("\\n", " "))
    if norm(fact).strip(" .\"'") not in blob:
        return False
    return all(n.strip(".,") in fact for n in NUM.findall(line))


convs = [cv for r in d.get("results", []) for cv in r.get("conversations", [])]
import hashlib  # noqa: E402

CACHE = ROOT / "out/swarm/verdicts.json"
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
tx_file = ROOT / f"out/swarm/round_{a.round}/transcripts.jsonl"
tx = {}
if tx_file.exists():
    for x in tx_file.read_text(encoding="utf-8").splitlines():
        if x.strip():
            r_ = json.loads(x)
            tx[r_["id"]] = r_["turns"]
for cv in convs:
    real = tx.get(cv.get("id") or "")
    if not real or len(real) != len(cv["turns"]):   # key on the replay's own text, not the judge's retyping
        continue
    for i, tt in enumerate(cv["turns"]):
        h = hashlib.sha1(json.dumps([(x["caller"], x["agent"]) for x in real[:i + 1]],
                                    ensure_ascii=False).encode()).hexdigest()
        cache[f"{cv['id']}#{i}#{h[:16]}"] = {"verdict": tt["verdict"], "why": tt.get("why", "")}
CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
kept = ROOT / f"out/swarm/round_{a.round}/cached.jsonl"
kept_convs = [json.loads(x) for x in kept.read_text(encoding="utf-8").splitlines() if x.strip()] if kept.exists() else []
def is_real(cv: dict) -> bool:
    """Real callers (scripts/build_realcalls.py) are measured only: no lessons, no lines from them."""
    return str(cv.get("id") or "").startswith("real-")


verdicts = Counter(t["verdict"] for cv in convs + kept_convs if not is_real(cv) for t in cv["turns"])
real_v = Counter(t["verdict"] for cv in convs + kept_convs if is_real(cv) for t in cv["turns"])
total = sum(verdicts.values())
corr = [(cv, i, t) for cv in convs if not is_real(cv) for i, t in enumerate(cv["turns"])
        if t.get("verdict") != "good" and (t.get("correction") or {}).get("text")]

extra = json.loads(EXTRA.read_text(encoding="utf-8")) if EXTRA.exists() else {}
kb_texts = [t["correction"]["text"] for _, _, t in corr if t["correction"].get("type") != "new_line"]
ok_kb = httpx.post(f"{API}/api/approved", json={"texts": kb_texts}, timeout=120).json()["approved"] if kb_texts else []
ok_map = dict(zip(kb_texts, ok_kb))

MEM.parent.mkdir(parents=True, exist_ok=True)
seen = set()
if MEM.exists():
    for line in MEM.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            seen.add((norm(r["caller"]), norm(r["good_reply"])))
stats = Counter()
with MEM.open("a", encoding="utf-8") as fh:
    for cv, i, t in corr:
        c = t["correction"]
        text = " ".join(str(c["text"]).split())
        case = c.get("case") or cv.get("expected_case", "")
        if c.get("type") == "new_line":
            if not fact_ok(case, c.get("kb_fact", ""), text):
                stats["new line rejected (fact not found word for word / number not in fact)"] += 1
                continue
            lst = extra.setdefault(case, [])
            if all(norm(x["text"]) != norm(text) for x in lst):
                lst.append({"text": text, "fact": c["kb_fact"], "status": "ai-drafted", "round": a.round})
                stats["new line accepted"] += 1
        elif not ok_map.get(c["text"]):
            stats["kb line rejected (not an approved line)"] += 1
            continue
        key = (norm(t["caller"]), norm(text))
        if key in seen:
            stats["lesson already known"] += 1
            continue
        seen.add(key)
        prev = cv["turns"][i - 1]["agent"] if i > 0 else ""
        fh.write(json.dumps({"case": case, "caller": t["caller"], "prev_agent": prev, "bad_reply": t["agent"],
                             "good_reply": text, "why": t.get("why", ""), "round": a.round}, ensure_ascii=False) + "\n")
        stats["lesson stored"] += 1
EXTRA.write_text(json.dumps(extra, ensure_ascii=False, indent=1), encoding="utf-8")

line = (f"| {a.round} | {total} | {verdicts['good']} ({100 * verdicts['good'] / max(1, total):.0f}%) | {verdicts['weak']} | "
        f"{verdicts['wrong']} | {verdicts['lame']} | {stats['lesson stored']} | {stats['new line accepted']} |")
if not BOARD.exists():
    BOARD.write_text("| round | replies | good | weak | wrong | lame | lessons added | new lines |\n"
                     "|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
rt = sum(real_v.values())
real_line = (f"| {a.round} real callers | {rt} | {real_v['good']} ({100 * real_v['good'] / max(1, rt):.0f}%) | {real_v['weak']} | "
             f"{real_v['wrong']} | {real_v['lame']} | - | - |") if rt else ""
with BOARD.open("a", encoding="utf-8") as fh:
    fh.write(line + "\n" + (real_line + "\n" if real_line else ""))
print(line)
if real_line:
    print(real_line)
for k, v in stats.items():
    print(f"  {k}: {v}")
