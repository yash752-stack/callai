"""A responsive helpline assistant grounded in the IVR knowledge base.

The caller's own words pick the case, not our classification labels. 14,838 verbatim candidate
queries are indexed; an utterance retrieves the nearest ones, their case wins by vote, and the reply
is the KB's own recommended spoken response — phrased by the LLM but never invented.

    python scripts/kb_bot.py --build                       # index once (~15 min on CPU, cached)
    python scripts/kb_bot.py --ask "form submit nahi ho raha, paise kat gaye"
    python scripts/kb_bot.py --ask "..." --raw             # show the retrieved rows, no LLM

Routing through our 197 sub-issues loses information: "Registration Form Submission Error" sits as
close to a sign-in case as to a save-and-continue one. The caller's sentence does not.

Safety rules, taken from the KB rather than invented: a case the KB marked HUMAN REVIEW REQUIRED is
never answered as fact, escalation conditions are passed to the model, and `do_not_say` is enforced.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402

KB = ROOT / "out/ivr_kb/IVR_KB_Output"
INDEX = ROOT / "models/kb_bot_index.npz"
META = ROOT / "models/kb_bot_rows.json"

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--ask")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--raw", action="store_true", help="show retrieval only, no LLM call")
a = ap.parse_args()


def load_rows() -> list[dict]:
    rows = []
    for line in (KB / "Candidate_Query_Response_Dataset.jsonl").read_text(encoding="utf-8").split(chr(10)):
        if not line.strip():
            continue
        r = json.loads(line)
        q = (r.get("Candidate query") or "").strip()
        if len(q.split()) < 3:                      # fragments like "Ji" retrieve noise
            continue
        rows.append({"q": q, "case": r.get("Case ID", ""), "intent": r.get("AI intent (normalised)", ""),
                     "clarify": r.get("Clarification question", ""), "reply": r.get("Recommended response (spoken)", ""),
                     "escalate": r.get("Escalation", ""), "review": (r.get("Human review required") or "").strip(),
                     "category": r.get("Category", "")})
    return rows


if a.build or not INDEX.exists():
    rows = load_rows()
    uniq: dict[str, dict] = {}
    for r in rows:                                   # many rows repeat a query verbatim
        uniq.setdefault(r["q"], r)
    items = list(uniq.values())
    print(f"{len(rows)} rows, {len(items)} distinct queries; embedding (one-off, cached)...", flush=True)
    emb = np.asarray(ExamplePool([r["q"] for r in items], [r["case"] for r in items], [""] * len(items)).emb,
                     dtype=np.float32)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INDEX, emb=emb)
    META.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(f"indexed {len(items)} queries -> {INDEX}", flush=True)
    if not a.ask:
        raise SystemExit(0)

emb = np.load(INDEX)["emb"]
items = json.loads(META.read_text(encoding="utf-8"))
cases = {c["case_id"]: c for c in json.loads((KB / "KB_Cases.json").read_text(encoding="utf-8"))}

if not a.ask:
    raise SystemExit("nothing asked; use --ask \"...\"")

pool = ExamplePool([a.ask], ["x"], [""])
q = np.asarray(pool.emb, dtype=np.float32)[0]
sims = emb @ q
top = np.argsort(-sims)[: a.k]
vote = Counter()
for i in top:
    vote[items[int(i)]["case"]] += float(sims[int(i)])
case_id, score = vote.most_common(1)[0]
hits = [items[int(i)] for i in top if items[int(i)]["case"] == case_id]
best = hits[0] if hits else items[int(top[0])]
c = cases.get(case_id, {})

print(f"caller: {a.ask}")
print(f"case  : {case_id}  ({c.get('sub_category', best['intent'])})   score {score:.2f}")
print(f"nearest: " + " | ".join(items[int(i)]["q"][:45] for i in top[:3]))
if a.raw:
    print()
    print("clarify:", best["clarify"])
    print("reply  :", best["reply"][:500])
    print("escalate:", best["escalate"][:200])
    raise SystemExit(0)


def txt(v):
    if isinstance(v, list):
        return " ".join(txt(x) for x in v)
    if isinstance(v, dict):
        return " ".join(txt(x) for x in v.values())
    return str(v or "")


gap = txt(c.get("knowledge_gap"))
blocks = [f"CASE: {c.get('sub_category', '')}",
          f"VERIFIED RESOLUTION: {txt(c.get('verified_resolution'))}",
          f"ASK FIRST (if useful): {best['clarify']}",
          f"APPROVED SPOKEN REPLY: {best['reply']}"]
if txt(c.get("do_not_say")):
    blocks.append(f"DO NOT SAY: {txt(c.get('do_not_say'))}")
if best["escalate"]:
    blocks.append(f"ESCALATE WHEN: {best['escalate']}")
if gap or best["review"]:
    blocks.append(f"NOT CONFIRMED, do not state as fact: {(gap or best['review'])[:300]}")

SYSTEM = ("You are the helpline assistant for the UPESSC myOTR portal, speaking on the phone to a candidate. "
          "Reply in natural spoken Hinglish, polite and short - what a good agent says in 15-25 seconds. "
          "Ground the reply ONLY on the material below. Never invent a phone number, an email, a date, a fee or "
          "a rule. If something is marked not confirmed, say you will check and call back rather than stating it. "
          "If a clarification question is given and the caller has not already answered it, ask that first. "
          "No bullet points or headings: spoken sentences only.")

from callai.llm import make_llm  # noqa: E402

llm = make_llm("llama")
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": (chr(10) * 2).join(blocks) + f"{chr(10)}{chr(10)}Caller said: {a.ask}{chr(10)}Reply now."}]
print()
print("assistant:", llm.chat_batch([msgs], max_new_tokens=200)[0].strip())
