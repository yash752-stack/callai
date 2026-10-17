"""How well does the "already answered?" check catch re-asks? Labels come from a judged round.

    python scripts/reask_eval.py --round 9 [--variants]

Every already_answered call of the round is in out/swarm/llm_log.jsonl (round 9 code on). When the check said
"no", the question was spoken and the judges saw it: a turn whose "why" says it asks for something the caller
already gave is a missed re-ask (want "yes"); a "good" turn that spoke the question is a fair question (want
"no"). --variants re-asks the local LLM with other prompt wordings on exactly those cases and prints recall
(re-asks caught) and false alarms (fair questions dropped) for each.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--variants", action="store_true")
a = ap.parse_args()

REASK = re.compile(r"re-?ask|already (gave|given|said|told|named|stated|answered|confirmed|mentioned)|asks? (again|for .{0,40} again)|"
                   r"again for|just (said|gave|told|answered)|had (said|given|told|named)", re.I)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


res = json.loads((ROOT / f"out/swarm_round{a.round}.json").read_text(encoding="utf-8"))
res = res.get("result", res)
judged = {cv.get("id"): cv for r in res.get("results", []) if r for cv in r.get("conversations", [])}
tx = {r["sid"]: r for r in read_jsonl(ROOT / f"out/swarm/round_{a.round}/transcripts.jsonl") if r.get("sid")}
cases = []
for r in read_jsonl(ROOT / "out/swarm/llm_log.jsonl"):
    if r["tag"] != "already_answered" or r["sid"] not in tx:
        continue
    conv = tx[r["sid"]]
    i = (r["turn"] - 2) // 2
    jc = judged.get(conv["id"])
    if not jc or i >= len(jc["turns"]) or i >= len(conv["turns"]):
        continue
    q = re.search(r'The agent is about to ask: "(.*)"', r["messages"][1]["content"])
    if not q or '"no"' not in r["out"]:
        continue
    q = q.group(1)
    if q.strip() not in conv["turns"][i]["agent"]:
        continue                                     # the question was dropped later for another reason
    t = jc["turns"][i]
    if t.get("verdict") != "good" and REASK.search(t.get("why", "")):
        cases.append({"want": "yes", "messages": r["messages"], "q": q, "why": t.get("why", "")})
    elif t.get("verdict") == "good":
        cases.append({"want": "no", "messages": r["messages"], "q": q})
n_yes = sum(c["want"] == "yes" for c in cases)
print(f"round {a.round}: {len(cases)} spoken questions the check let through: {n_yes} judged re-asks, "
      f"{len(cases) - n_yes} judged fair")
for c in [c for c in cases if c["want"] == "yes"][:3]:
    print(" re-ask:", c["q"][:90], "|", c["why"][:140])
if not a.variants:
    raise SystemExit
YES_NO = {"type": "object", "additionalProperties": False, "required": ["answer"],
          "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}}}
QUOTE = {"type": "object", "additionalProperties": False, "required": ["answered"],
         "properties": {"answered": {"type": "string", "enum": ["yes", "no"]}, }}


def ask(msgs: list[dict], schema: dict) -> str:
    body = {"model": "local", "messages": msgs, "max_tokens": 24, "temperature": 0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}}}
    return httpx.post("http://127.0.0.1:8080/v1/chat/completions", json=body, timeout=120).json()["choices"][0]["message"]["content"]


def conv_of(c: dict) -> str:
    return c["messages"][1]["content"].split("\n\nThe agent is about to ask")[0]


VARIANTS = {
    "current": lambda c: c["messages"],
    "info-needed": lambda c: [
        {"role": "system", "content": "You check a phone call between a helpline agent and a caller. Answer yes or no."},
        {"role": "user", "content": conv_of(c) + f"\n\nThe agent wants to ask: \"{c['q']}\"\nFirst think what information this "
         "question asks for. Then check every Caller line above. If ANY caller line already gives that information, "
         "even partly or in other words (a time like '20 minute', 'kat gaya', 'lock nahi kiya', an exam name, a "
         "date, 'try kiya'), the answer is yes. Is the information already given? Answer yes or no."}],
    "agent-would-annoy": lambda c: [
        {"role": "system", "content": "You are a strict call-quality reviewer. Answer yes or no."},
        {"role": "user", "content": conv_of(c) + f"\n\nNext the agent says: \"{c['q']}\"\nWould the caller feel the agent is asking "
         "for something they ALREADY said or already answered in this call? Answer yes or no."}],
}
for name, build in VARIANTS.items():
    tp = fn = fp = tn = 0
    for c in cases:
        out = ask(build(c), YES_NO)
        said_yes = '"yes"' in out
        if c["want"] == "yes":
            tp += said_yes; fn += not said_yes
        else:
            fp += said_yes; tn += not said_yes
    print(f"{name:18s} re-asks caught {tp}/{tp + fn} | fair questions wrongly dropped {fp}/{fp + tn}")
