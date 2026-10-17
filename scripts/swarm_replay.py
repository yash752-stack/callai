"""Replay the whole regression set through the running agent and save the transcripts for the judges.

    python scripts/swarm_replay.py --round 3 [--workers 3] [--slices 6]
Reads out/swarm/regression.jsonl (+ --extra sets), talks to the agent on :8102 (one fresh conversation per entry,
several at once), writes out/swarm/round_<N>/transcripts.jsonl and slice_<k>.jsonl files, one per judge.
Every finished conversation is appended to round_<N>/partial.jsonl at once, and a rerun of the same round skips
those: a replay that is stopped (time limit, sleep, a crash) resumes where it was. The last line of the output
starts with "replayed" when the round is complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8102"
ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--slices", type=int, default=6)
ap.add_argument("--extra", nargs="*", default=["out/swarm/realcalls.jsonl"],
                help="more conversation sets replayed and judged with the regression set (real callers: measured only)")
ap.add_argument("--only-extra", action="store_true",
                help="replay only the --extra sets, not the regression set (the big-model bot check: real callers)")
a = ap.parse_args()

reg = [] if a.only_extra else [json.loads(x) for x in (ROOT / "out/swarm/regression.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
for f in a.extra:
    if (ROOT / f).exists():
        reg += [json.loads(x) for x in (ROOT / f).read_text(encoding="utf-8").splitlines() if x.strip()]
out = ROOT / f"out/swarm/round_{a.round}"
out.mkdir(parents=True, exist_ok=True)
PART = out / "partial.jsonl"
LOCK = threading.Lock()


def key(i: int, conv: dict) -> str:
    return f"{i}:{conv.get('id', '')}"


def replay(conv: dict) -> dict:
    c = httpx.Client(timeout=300)
    sid = c.post(f"{API}/api/start").json()["sid"]
    turns = []
    for t in conv["turns"]:
        j = c.post(f"{API}/api/turn", params={"sid": sid}, json={"text": t}).json()
        lab = j.get("labels") or {}
        turns.append({"caller": t, "agent": j.get("agent", ""), "kb_case": lab.get("kb_case") or "",
                      "source": j.get("source", "")})
    return {**conv, "turns": turns, "sid": sid}   # sid links each turn to out/swarm/pick_log.jsonl


done: dict[str, dict] = {}
if PART.exists():
    for x in PART.read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            done[r.pop("_key")] = r
todo = [(i, c) for i, c in enumerate(reg) if key(i, c) not in done]
print(f"{len(done)} conversations already replayed, {len(todo)} to go", flush=True)


def run(item: tuple[int, dict]) -> None:
    i, conv = item
    try:
        r = replay(conv)
    except Exception as e:  # noqa: BLE001 - a later rerun of the round retries it
        print(f"conversation {i} failed: {e!r}", flush=True)
        return
    with LOCK:
        done[key(i, conv)] = r
        with PART.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**r, "_key": key(i, conv)}, ensure_ascii=False) + "\n")
        if len(done) % 25 == 0:
            print(f"{len(done)}/{len(reg)} conversations", flush=True)


t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(run, todo))
missing = [i for i, c in enumerate(reg) if key(i, c) not in done]
if missing:
    tries = out / "incomplete_runs.txt"                  # a conversation that always fails must not stall the loop
    n_inc = (int(tries.read_text()) if tries.exists() else 0) + 1
    tries.write_text(str(n_inc))
    if n_inc < 3:
        print(f"INCOMPLETE: {len(missing)} conversations failed; rerun the same command to retry them", flush=True)
        raise SystemExit(1)
    print(f"{len(missing)} conversations still failing after {n_inc} runs: the round goes on without them", flush=True)
res = [done[key(i, c)] for i, c in enumerate(reg) if key(i, c) in done]
with (out / "transcripts.jsonl").open("w", encoding="utf-8") as fh:
    for r in res:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

CACHE = ROOT / "out/swarm/verdicts.json"
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def turn_key(cid: str, turns: list, i: int) -> str:
    h = hashlib.sha1(json.dumps([(t["caller"], t["agent"]) for t in turns[:i + 1]], ensure_ascii=False).encode()).hexdigest()
    return f"{cid}#{i}#{h[:16]}"


judge, cached = [], []
for r in res:
    keys = [turn_key(r["id"], r["turns"], i) for i in range(len(r["turns"]))]
    if all(k in cache for k in keys):            # nothing changed since it was graded: keep the grades
        cached.append({**r, "turns": [{**t, **cache[k]} for t, k in zip(r["turns"], keys)]})
    else:
        judge.append(r)
with (out / "cached.jsonl").open("w", encoding="utf-8") as fh:
    for r in cached:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(cached)} conversations unchanged since graded (grades kept), {len(judge)} to judge")
for k in range(a.slices):
    part = judge[k::a.slices]
    with (out / f"slice_{k}.jsonl").open("w", encoding="utf-8") as fh:
        for r in part:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
n_turns = sum(len(r["turns"]) for r in res)
print(f"replayed {len(res)} conversations, {n_turns} agent replies in {(time.time() - t0) / 60:.1f} min (this run) -> {out}")
