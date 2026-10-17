"""Speaker labels from the local LLM (llama-server on :8080): it reads the whole call, numbered line by line
(our ASR segments, romanized), and says who speaks each line. Scored against the portal's Gemini roles on the
held-out test calls, next to the text classifier (callai/turns.py).

    python scripts/llm_turns.py --n 300
Log: out/llm_turns.log; per-call labels: out/llm_turns.jsonl; summary appended to out/progress.log.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from turn_data import label_units, load_calls, units_of  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import TurnLabeller  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--chunk", type=int, default=40)
ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
a = ap.parse_args()

SYSTEM = """You label who is speaking in a phone call to the UP OTR helpline (One Time Registration for the
teacher-eligibility exam). Two people talk: CANDIDATE = the caller, who asks about their own form, payment,
documents or exam and often says "sir"/"ma'am", "mera form", "maine"; AGENT = the helpline staff, who greet,
say "ji bataiye", ask for details and explain what to do. SYSTEM = a recorded announcement, rare.
The lines come from a speech recogniser: a line can be cut mid-sentence and the same person often speaks
several lines in a row. Questions are usually answered by the other person.
Return exactly one label per numbered line, in order: C = CANDIDATE, A = AGENT, S = SYSTEM."""
LOG = ROOT / "out/llm_turns.log"
MAP = {"C": "CANDIDATE", "A": "AGENT", "S": "SYSTEM"}


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%H:%M:%S ") + msg + chr(10))
    print(msg, flush=True)


http = httpx.Client(timeout=240)


def ask(lines: list[str]) -> list[str] | None:
    n = len(lines)
    body = "\n".join(f"{i + 1}. {t[:300]}" for i, t in enumerate(lines))
    schema = {"type": "object", "properties": {"labels": {"type": "array", "items": {"type": "string", "enum": ["C", "A", "S"]},
                                                           "minItems": n, "maxItems": n}},
              "required": ["labels"], "additionalProperties": False}
    req = {"model": "local", "temperature": 0, "max_tokens": 8 * n + 40,
           "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Call ({n} lines):\n{body}"}],
           "response_format": {"type": "json_schema", "json_schema": {"name": "labels", "schema": schema, "strict": True}}}
    for attempt in range(2):
        try:
            r = http.post(a.url, json=req)
            r.raise_for_status()
            lab = json.loads(r.json()["choices"][0]["message"]["content"])["labels"]
            return [MAP.get(x, "CANDIDATE") for x in lab][:n] if len(lab) >= n else None
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(5)
    log(f"  request failed: {type(err).__name__}: {str(err)[:120]}")
    return None


def label_call(units) -> list[str] | None:
    texts = [u["text"] for u in units]
    out = []
    for s in range(0, len(texts), a.chunk):
        part = ask(texts[s:s + a.chunk])
        if part is None:
            return None
        out += part
    return out


LOG.write_text("", encoding="utf-8")
R = Romanizer.load()
TL = TurnLabeller.load(romanizer=R)
portal, ours, test_ids = load_calls()
calls = [f for f in sorted(test_ids) if f in ours and f in portal][: a.n]
log(f"LLM speaker labels on {len(calls)} held-out calls")
res = {"llm": [0, 0], "classifier": [0, 0], "ceiling": [0, 0]}
fails = 0
t0 = time.time()
outf = (ROOT / "out/llm_turns.jsonl").open("w", encoding="utf-8")


def work(f):
    segs = [s for s in (ours[f].get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
    if not segs:
        return f, None, None, None
    units = units_of(segs, R, False)
    lab, pairs = label_units(units, portal[f])
    return f, units, pairs, label_call(units)


with ThreadPoolExecutor(2) as ex:
    for k, (f, units, pairs, llm) in enumerate(ex.map(work, calls), 1):
        if units is None:
            continue
        if llm is None:
            fails += 1
            if fails >= 5 and fails > k // 3:
                log("too many failed requests - stopping (llama-server may be wedged)")
                break
            continue
        clf = TL.roles([{"start": u["start"], "end": u["end"], "text": u["text"]} for u in units], [u["text"] for u in units])
        best = {}
        for u in set(i for i, _ in pairs):
            c = {}
            for i, r in pairs:
                if i == u:
                    c[r] = c.get(r, 0) + 1
            best[u] = max(c, key=c.get)
        for i, r in pairs:
            res["llm"][0] += llm[i] == r
            res["classifier"][0] += clf[i] == r
            res["ceiling"][0] += best[i] == r
            for key in res:
                res[key][1] += 1
        outf.write(json.dumps({"file": f, "llm": llm, "classifier": clf}) + chr(10))
        outf.flush()
        if k % 10 == 0:
            log(f"{k}/{len(calls)} calls  llm {res['llm'][0] / max(1, res['llm'][1]):.3f}  classifier "
                f"{res['classifier'][0] / max(1, res['classifier'][1]):.3f}  ({time.time() - t0:.0f}s, failed {fails})")
summary = (f"LLM speaker labels, {k} held-out calls: {res['llm'][0] / max(1, res['llm'][1]):.1%} of words get Gemini's "
           f"speaker vs text classifier {res['classifier'][0] / max(1, res['classifier'][1]):.1%} "
           f"(ceiling {res['ceiling'][0] / max(1, res['ceiling'][1]):.1%}); {time.time() - t0:.0f}s, {fails} failed.")
log(summary)
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + summary + chr(10))
