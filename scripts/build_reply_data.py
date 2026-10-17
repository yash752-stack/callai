"""Training data for the reply model: what a good agent says next, given the KB case and the conversation so far.

Built automatically from the portal's Gemini transcripts (8,082 OTR calls) and the KB:
  - each call's case is retrieved from the caller's own opening words, exactly as kb_bot.py does live;
  - every agent turn that answers a caller turn becomes one example (prompt = callai/reply_prompt.py);
  - agent turns are dropped when they carry personal numbers or e-mails, or a promise the KB forbids
    (wait times, "kal try karo"): the model must not learn the agents' mistakes or the candidates' data;
  - the KB's own model dialogues (sample_dialogue, one per case) are added several times over: they are the
    gold standard for staying on the facts.

    python scripts/build_reply_data.py
Writes kaggle/reply_ft_data/{train,test}.jsonl, one {"messages": [...], "src": ...} per line.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.reply_prompt import EMAIL, NUM, messages  # noqa: E402
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--max-call-examples", type=int, default=24000)
ap.add_argument("--gold-repeat", type=int, default=6)
ap.add_argument("--min-score", type=float, default=2.5, help="kNN vote below this: no reliable KB case")
ap.add_argument("--out", default="kaggle/reply_ft_data")
a = ap.parse_args()
rng = random.Random(7)

KB = ROOT / "out/ivr_kb/IVR_KB_Output"
emb = np.load(ROOT / "models/kb_bot_index.npz")["emb"]
items = json.loads((ROOT / "models/kb_bot_rows.json").read_text(encoding="utf-8"))
cases = {c["case_id"]: c for c in json.loads((KB / "KB_Cases.json").read_text(encoding="utf-8"))}
first_row = {}
for it in items:
    first_row.setdefault(it["case"], it)

FORBID = re.compile(r"\bghant[ae]\b|\bkal\s+(tak|try)|\b(ek|do|teen|chaar|char|2|3|24|48)\s+din\b|\b(24|48)\s*hours?\b"
                    r"|helpline\s+number\s+hai|\bcall\s+kar\s+lena\b", re.I)


def turns(dialogue: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in dialogue.split("\n"):
        m = re.match(r"^\s*(CANDIDATE|AGENT|CALLER)\s*:\s*(.*)$", line.strip())
        if not m or not m[2].strip():
            continue
        spk = "Agent" if m[1] == "AGENT" else "Caller"
        if out and out[-1][0] == spk:
            out[-1] = (spk, out[-1][1] + " " + m[2].strip())
        else:
            out.append((spk, m[2].strip()))
    return out


calls = [json.loads(line) for line in (ROOT / "data/otr/portal_latest_transcripts.jsonl").open(encoding="utf-8")]
parsed, queries = [], []
for c in calls:
    t = turns(c.get("dialogue", ""))
    words: list[str] = []
    for s, x in t:
        if s == "Caller" and len(x.split()) >= 4:
            words += x.split()
        if len(words) >= 30:
            break
    if len(t) < 3 or not words:
        continue
    parsed.append((c["file"], t))
    queries.append(" ".join(words)[:400])
print(f"{len(parsed):,} calls with a usable dialogue; retrieving each call's KB case...", flush=True)

q = np.asarray(ExamplePool(queries, ["x"] * len(queries), [""] * len(queries)).emb, dtype=np.float32)
case_of, scores = [], []
for i in range(len(q)):
    sims = emb @ q[i]
    top = np.argsort(-sims)[:8]
    vote = Counter()
    for j in top:
        vote[items[int(j)]["case"]] += float(sims[int(j)])
    cid, sc = vote.most_common(1)[0]
    case_of.append(cid if sc >= a.min_score else None)
    scores.append(sc)
print(f"KB case found for {sum(c is not None for c in case_of):,} calls (vote score median {np.median(scores):.2f})")

test_calls = set(rng.sample(range(len(parsed)), k=max(50, len(parsed) // 33)))
train, test = [], []
kept = Counter()
for i, (f, t) in enumerate(parsed):
    cid = case_of[i]
    case, row = cases.get(cid) if cid else None, first_row.get(cid) if cid else None
    for j in range(1, len(t)):
        spk, text = t[j]
        if spk != "Agent" or t[j - 1][0] != "Caller":
            continue
        if len(text.split()) < 5:
            kept["too short"] += 1
            continue
        if NUM.search(text) or EMAIL.search(text):
            kept["personal number/email"] += 1
            continue
        if FORBID.search(text):
            kept["forbidden promise"] += 1
            continue
        kept["kept"] += 1
        ex = {"messages": messages(case, row, t[:j]) + [{"role": "assistant", "content": text}], "src": "call"}
        (test if i in test_calls else train).append(ex)
print("agent turns:", dict(kept))
rng.shuffle(train)
train = train[:a.max_call_examples]

gold, gold_test = [], []
held_cases = set(rng.sample(sorted(cases), k=max(10, len(cases) // 10)))
for cid, c in cases.items():
    dia = c.get("sample_dialogue") or []
    hist: list[tuple[str, str]] = []
    for d in dia:
        spk = "Agent" if str(d.get("speaker", "")).lower() in ("ai", "agent") else "Caller"
        text = str(d.get("text", "")).strip()
        if spk == "Agent" and hist and hist[-1][0] == "Caller" and text:
            ex = {"messages": messages(c, first_row.get(cid), hist) + [{"role": "assistant", "content": text}],
                  "src": "kb"}
            (gold_test if cid in held_cases else gold).append(ex)
        hist.append((spk, text))
train += gold * a.gold_repeat
rng.shuffle(train)
test = rng.sample(test, k=min(400, len(test))) + gold_test

out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
for name, rows in (("train", train), ("test", test)):
    with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
chars = sum(len(m["content"]) for r in train for m in r["messages"])
print(f"train: {len(train):,} examples ({len(gold):,} KB gold x{a.gold_repeat}), ~{chars / 3.2 / 1e6:.1f}M tokens")
print(f"test : {len(test):,} examples ({len(gold_test)} KB gold from {len(held_cases)} held-out cases)")
print(f"wrote {out}")
