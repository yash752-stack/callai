"""A real-caller test set for the swarm rounds: what real candidates said on 100 of the 300 human-labelled test
calls, replayed through the agent and judged like the rest — for MEASURING only (never lessons, lines or
training data: swarm_ingest.py and build_chooser_data.py skip ids starting with "real-").

    python scripts/build_realcalls.py [--n 100]

Each call's speakers are told apart by what they say (the agent says "bataiye", "boliye", "helpline"; the caller
says "sir", "mera", "maine"). The caller's first substantive turn (the problem) and the next substantive one
(a follow-up) become a two-turn conversation. Writes out/swarm/realcalls.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()

AGENT = re.compile(r"\b(bataiye|bataye|batayiye|boliye|bolie|kahiye|helpline|kaise\s+madad|how\s+(may|can)\s+i\s+help|"
                   r"aapki\s+kya\s+(samasya|problem)|kya\s+problem\s+hai|aapka\s+otr\s+(id|number))\b", re.I)
CALLER = re.compile(r"\b(sir|madam|mam|ma'am|mera|meri|maine|mujhe|hamara|hamari|humne)\b", re.I)
GREETING = re.compile(r"^\W*(hello|helo|hallo|haan|han|ji|haan\s+ji|good\s+(morning|afternoon|evening)|namaste|"
                      r"namaskar|sir|madam|hello\s+sir|ok|okay|achha|theek\s+hai)\W*$", re.I)


def turns_of(dialogue: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for ln in dialogue.splitlines():
        if ":" not in ln:
            continue
        sp, text = ln.split(":", 1)
        sp, text = sp.strip(), re.sub(r"\[[^\]]*\]", " ", text).strip()
        if sp == "SYSTEM" or not text:
            continue
        if out and out[-1][0] == sp:
            out[-1] = (sp, out[-1][1] + " " + text)
        else:
            out.append((sp, text))
    return out


def caller_turns(dialogue: str) -> list[str]:
    t = turns_of(dialogue)
    score: dict[str, int] = {}
    for sp, text in t:
        score[sp] = score.get(sp, 0) + len(CALLER.findall(text)) - 3 * len(AGENT.findall(text))
    if len(score) < 2:
        return []
    caller = max(score, key=score.get)
    said = [" ".join(x.split()) for sp, x in t if sp == caller]
    said = [x for x in said if not GREETING.match(x) and len(x.split()) >= 5]
    return [x[:400] for x in said]


labels = {r["file"]: r for r in csv.DictReader((ROOT / "data/otr/test_labels_human300.csv").open(encoding="utf-8-sig"))}
rows = [json.loads(x) for x in (ROOT / "data/otr/test_transcripts.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
random.seed(5)
random.shuffle(rows)
out = []
for r in rows:
    said = caller_turns(r.get("dialogue", ""))
    first = next((x for x in said if len(x.split()) >= 8), None)
    if not first:
        continue
    turns = [first] + [x for x in said[said.index(first) + 1:]][:1]
    lab = labels.get(r["file"], {})
    out.append({"id": f"real-{r['file'][:12]}", "area": "real-caller",
                "expected_case": f"unknown: real call; a human labelled it '{lab.get('sub_issue', '?')}' ({lab.get('note', '')[:80]})",
                "turns": turns})
    if len(out) >= a.n:
        break
(ROOT / "out/swarm/realcalls.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
print(f"{len(out)} real-caller conversations, {sum(len(x['turns']) for x in out)} turns -> out/swarm/realcalls.jsonl")
