"""Training data for the 4B line chooser, from judged swarm rounds.

    python scripts/build_chooser_data.py --rounds 8 9 [--out out/swarm/chooser_data.jsonl]

Every choice of kb_llm_turn is logged in out/swarm/pick_log.jsonl (the exact prompt, the choosable ids and their
lines, the ids finally spoken). The judges graded every reply of the round: a "good" reply teaches the ids that
were spoken; any other reply with a kb_line correction teaches the ids whose lines make up the corrected reply,
when all of them were choosable at that turn. The answer keeps the model's own WANTS/KNOWN note and puts the
right ids on the LINES line - the format the agent asks for.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, nargs="+", required=True)
ap.add_argument("--out", default=str(ROOT / "out/swarm/chooser_data.jsonl"))
ap.add_argument("--pairs", default=str(ROOT / "out/swarm/chooser_pairs.jsonl"))
a = ap.parse_args()


def sentences(t: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.?!।])\s+", str(t)) if x.strip()]


def norm(t: str) -> str:
    return " ".join(str(t).split()).strip()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


rows = read_jsonl(ROOT / "out/swarm/pick_log.jsonl")
groups: dict[str, dict[int, tuple[int, dict]]] = defaultdict(dict)   # sid -> turn -> (row number, row)
for n, r in enumerate(rows):
    groups[r["sid"]][r["turn"]] = (n, r)
by_first: dict[tuple, list[str]] = defaultdict(list)                 # (turn, caller) of a group's rows -> sids
for sid, g in groups.items():
    for t, (_, r) in g.items():
        by_first[(t, norm(r["caller"]))].append(sid)


def find_group(turns: list[dict], sid: str | None, used: set) -> tuple[str | None, dict | None]:
    """The logged session of a judged conversation: by sid, else the latest session whose logged caller turns
    are exactly this conversation's (caller turn i is logged as turn 2i+2: greeting, then caller/agent pairs)."""
    if sid:
        return sid, groups.get(sid)
    want = {2 * i + 2: norm(t["caller"]) for i, t in enumerate(turns)}
    cands = {s for t, c in want.items() for s in by_first.get((t, c), [])}
    ok = [s for s in cands if s not in used and all(want.get(t) == norm(r["caller"]) for t, (_, r) in groups[s].items())]
    if not ok:
        return None, None
    s = max(ok, key=lambda x: min(n for n, _ in groups[x].values()))
    used.add(s)
    return s, groups[s]


PREF = {"K": 0, "R": 1, "G": 2, "M": 3}


def corrected_ids(inv: dict[str, str], text: str) -> list[str] | None:
    """The choosable ids whose lines spell the corrected reply exactly (case lines before lessons)."""
    want = [norm(x) for x in sentences(text)]
    done: set[str] = set()
    ids: list[str] = []
    for w in want:
        if w in done:
            continue
        fits = [k for k, t in inv.items() if (ss := [norm(x) for x in sentences(t)]) and ss[0] == w
                and all(x in want for x in ss)]
        if not fits:
            return None
        k = min(fits, key=lambda x: (PREF.get(x[0], 9), len(inv[x])))
        ids.append(k)
        done |= {norm(x) for x in sentences(inv[k])}
    return ids or None


def ids_of(pick: str) -> list[str]:
    m = re.search(r"lines\W*:?(.*)$", pick, re.I | re.S)
    return list(dict.fromkeys(re.findall(r"\b[KGMR]\d+\b", m.group(1) if m else pick)))


def answer(pick: str, ids: list[str]) -> str:
    w = re.search(r"wants\W*:?\s*(.*)", pick, re.I)
    k = re.search(r"known\W*:?\s*(.*)", pick, re.I)
    head = ""
    if w and k:
        head = f"WANTS: {w.group(1).splitlines()[0].strip()}\nKNOWN: {k.group(1).splitlines()[0].strip()}\n"
    return head + "LINES: " + ", ".join(ids)


stats = Counter()
out = []
pairs = []   # judged-wrong choice vs the right one, for DPO: the wrong answer is pushed down
truth: dict[tuple, tuple] = {}   # (sid, logged turn) -> (the judged right case, round, conversation, turn)
used: set = set()
for rnd in a.rounds:
    res = json.loads((ROOT / f"out/swarm_round{rnd}.json").read_text(encoding="utf-8"))
    res = res.get("result", res)
    convs = [cv for r in res.get("results", []) if r for cv in r.get("conversations", [])]
    convs += read_jsonl(ROOT / f"out/swarm/round_{rnd}/cached.jsonl")
    tx = {r["id"]: r for r in read_jsonl(ROOT / f"out/swarm/round_{rnd}/transcripts.jsonl")}
    for cv in convs:
        turns = cv.get("turns") or []
        if not turns or not isinstance(turns[0], dict):
            continue
        if not cv.get("id"):                        # explorers' conversations: named by their opening line
            cv["id"] = "x-" + re.sub(r"\W+", "-", norm(turns[0].get("caller", "")).lower())[:60]
        if cv["id"].startswith("real-"):            # real callers are the test, never training data
            continue
        real = tx.get(cv["id"])
        sid, g = find_group(real["turns"] if real else turns, (real or {}).get("sid"), used)
        if not g:
            stats["conversation not found in the pick log"] += 1
            continue
        for i, t in enumerate(turns):
            c = t.get("correction") or {}
            right = (t.get("kb_case") or (real["turns"][i].get("kb_case") if real and i < len(real["turns"]) else "")
                     if t.get("verdict") == "good" else c.get("case", ""))
            if right:
                truth[(sid, 2 * i + 2)] = (right, rnd, cv["id"], i)
            hit = g.get(2 * i + 2)
            if not hit:
                stats["turn answered without the chooser (rule)"] += 1
                continue
            row = hit[1]
            v = t.get("verdict")
            if v == "good":
                ids = row["chosen"]
            else:
                c = t.get("correction") or {}
                ids = corrected_ids(row["inventory"], c.get("text", "")) if c.get("type") == "kb_line" else None
                if not ids:
                    stats[f"{v}: correction not choosable then"] += 1
                    continue
            prompt = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
            out.append({"messages": prompt + [{"role": "assistant", "content": answer(row.get("pick", ""), ids)}],
                        "round": rnd, "conv": cv.get("id"), "turn": i, "verdict": v,
                        "changed": v != "good" and ids != row["chosen"]})
            stats[f"{v}: example"] += 1
            # what the model itself answered, when it differs from the right ids (a judged-bad reply, or a pick
            # the agent's own filters had to overrule): the rejected side of a preference pair
            bad = ids_of(row.get("pick", "")) if v == "good" else (ids_of(row.get("pick", "")) or row["chosen"])
            if bad and bad != ids:
                pairs.append({"prompt": prompt, "chosen": [{"role": "assistant", "content": answer(row.get("pick", ""), ids)}],
                              "rejected": [{"role": "assistant", "content": answer(row.get("pick", ""), bad)}],
                              "round": rnd, "conv": cv.get("id"), "turn": i, "verdict": v})
                stats[f"{v}: preference pair"] += 1
# the other calls of the same turns (logged from round 9): routing and the "same problem?" check, labelled with
# the case the judges say was right for that turn
for r in read_jsonl(ROOT / "out/swarm/llm_log.jsonl"):
    hit = truth.get((r["sid"], r["turn"]))
    if not hit or r["tag"] not in ("route", "same_problem"):
        continue
    right, rnd, conv, i = hit
    if r["tag"] == "same_problem":
        ans = json.dumps({"answer": "yes" if right == r.get("case") else "no"})
    else:
        enum = (((r.get("schema") or {}).get("properties") or {}).get("case") or {}).get("enum") or []
        if right not in enum:
            stats["route: right case was not among the candidates"] += 1
            continue
        ans = json.dumps({"case": right})
    try:
        said = json.loads(r.get("out") or "")
    except ValueError:
        said = None
    out.append({"messages": r["messages"] + [{"role": "assistant", "content": ans}], "round": rnd, "conv": conv,
                "turn": i, "verdict": "", "task": r["tag"], "changed": said != json.loads(ans)})
    stats[f"{r['tag']}: example"] += 1
Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
Path(a.pairs).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pairs), encoding="utf-8")
print(f"{len(out)} examples -> {a.out}; {len(pairs)} preference pairs -> {a.pairs}")
for k, v in sorted(stats.items()):
    print(f"  {k}: {v}")
