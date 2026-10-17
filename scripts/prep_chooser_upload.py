"""Make the chooser training files match the prompt the agent uses NOW, then put them in kaggle/chooser_data/.

    python scripts/prep_chooser_upload.py

Round 8 asked the chooser with a different rule about lines said earlier ("may be chosen again"); round 9 went
back to "never choose a line already said". Each logged prompt gets the current PICK_SYSTEM and the current
"Already said" line, and an example whose right answer is a line already said is dropped (it would teach the
opposite of the rule). Calls the agent no longer makes (same_problem) are dropped too.
"""
from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle/chooser_data"
src = (ROOT / "scripts/agent_demo.py").read_text(encoding="utf-8")
m = re.search(r"^PICK_SYSTEM = (\(.*?\))\n", src, re.S | re.M)
PICK_SYSTEM = ast.literal_eval(m.group(1))
OLD_SAID = re.compile(r"\n\nSaid earlier by the agent \(choose again ONLY if it is exactly the answer to the caller's new "
                      r"message\): (?P<a>[^\n]*)\nIn the agent's last reply \(cannot be chosen now\): (?P<b>[^\n]*)")
NEW_SAID = re.compile(r"\n\nAlready said by the agent \(never choose again\): (?P<a>[^\n]*)")


def ids(t: str) -> set[str]:
    return set(re.findall(r"\b[KGMR]\d+\b", t))


def fix(msgs: list[dict]) -> tuple[list[dict], set[str]]:
    """The prompt in today's wording, and the ids it says were already said."""
    system, user = msgs[0]["content"], msgs[1]["content"]
    said: set[str] = set()
    m1 = OLD_SAID.search(user)
    if m1:
        said = ids(m1.group("a")) | ids(m1.group("b"))
        user = user[:m1.start()] + "\n\nAlready said by the agent (never choose again): " + \
            (", ".join(sorted(said, key=lambda x: (x[0], int(x[1:])))) or "nothing") + user[m1.end():]
    elif (m2 := NEW_SAID.search(user)):
        said = ids(m2.group("a"))
    if system.startswith("You are the brain of a polite"):
        system = PICK_SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": user}] + msgs[2:], said


def lines_of(answer: str) -> set[str]:
    m = re.search(r"lines\W*:?(.*)$", answer, re.I | re.S)
    return ids(m.group(1) if m else answer)


OUT.mkdir(parents=True, exist_ok=True)
n_in = n_out = 0
with (OUT / "chooser_data.jsonl").open("w", encoding="utf-8") as fh:
    for line in (ROOT / "out/swarm/chooser_data.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        n_in += 1
        r = json.loads(line)
        if r.get("task") == "same_problem":
            continue
        if r.get("task") in (None, "pick"):
            r["messages"], said = fix(r["messages"])
            if lines_of(r["messages"][-1]["content"]) & said:
                continue
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_out += 1
p_in = p_out = 0
with (OUT / "chooser_pairs.jsonl").open("w", encoding="utf-8") as fh:
    for line in (ROOT / "out/swarm/chooser_pairs.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p_in += 1
        r = json.loads(line)
        r["prompt"], said = fix(r["prompt"])
        if lines_of(r["chosen"][0]["content"]) & said:
            continue
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        p_out += 1
print(f"examples {n_out}/{n_in}, preference pairs {p_out}/{p_in} -> {OUT}")
if not (OUT / "dataset-metadata.json").exists():
    (OUT / "dataset-metadata.json").write_text(json.dumps({"title": "callai-chooser-data", "id": "yash752/callai-chooser-data",
                                                          "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
