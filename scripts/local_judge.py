"""Local judge: grade a replayed round's pending slices with a local LLM - no Claude tokens, so rounds never stop.

    python scripts/local_judge.py --round 16 [--endpoint http://127.0.0.1:8090/v1] [--model local]

Works with any OpenAI-compatible server (llama-server, Ollama). One call per conversation; the answer is forced
into a JSON schema whose corrections can only be EXACT approved line ids of the KB (out/swarm/kb_lines.json, from
scripts/export_kb_lines.py), so the judge cannot invent a reply. Writes out/swarm/round_N/judged/slice_K.json in
the same format as the Claude judges (JUDGE_RUNBOOK.md), so swarm_merge_judged.py / swarm_ingest.py are unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--endpoint", default="http://127.0.0.1:8090/v1")
ap.add_argument("--model", default="local")
ap.add_argument("--slices", type=int, nargs="*", help="only these slice numbers (testing)")
ap.add_argument("--out", default="judged", help="output folder inside the round (calibration: judged_local)")
a = ap.parse_args()

KB = json.loads((ROOT / "out/swarm/kb_lines.json").read_text(encoding="utf-8"))
CASES, GLOBAL = KB["cases"], KB["global"]
CASE_ID = re.compile(r"[A-Z]{2,5}-[A-Z0-9]+-\d{3}")
SYSTEM = (
    "You are a strict QA judge for a Hindi/Hinglish phone helpline bot (UPESSC myOTR exam-registration portal). The "
    "bot may only speak approved knowledge-base (KB) lines. Grade EVERY bot reply, judging what a good human agent "
    "would say at that moment:\n"
    "good = right topic AND directly useful for what the caller just said, consistent with the KB facts\n"
    "weak = right topic but does not answer what was asked (asks for a detail already given, an unrelated line of the "
    "right case, skips the question, half of a two-part question)\n"
    "wrong = wrong case/topic, or contradicts the KB facts\n"
    "lame = generic filler, repeats itself, or ignores the caller\n"
    "For every reply that is NOT good, give in 'fix' the 1 or 2 line ids (from the KB lines shown) the bot should "
    "have said instead; use a KB-wide line (G...) if no case line fits. 'why' = at most 15 words.")


def lines_for(cases: list[str]) -> tuple[str, dict[str, tuple[str, str]]]:
    """The KB block of the prompt and the id -> (case, line) map the schema allows."""
    ids: dict[str, tuple[str, str]] = {}
    parts = []
    for c in cases:
        k = CASES[c]
        block = [f"[{c}] {k['title']}", f"Facts: {k['facts']}"]
        if k.get("do_not_say"):
            block.append(f"Never say: {k['do_not_say']}")
        for i, line in enumerate(k["lines"], 1):
            ids[f"{c}#{i}"] = (c, line)
            block.append(f"{c}#{i}: {line}")
        parts.append("\n".join(block))
    g = []
    for i, line in enumerate(GLOBAL, 1):
        ids[f"G{i}"] = ("", line)
        g.append(f"G{i}: {line}")
    return "KB CASES:\n" + "\n\n".join(parts) + "\n\nKB-WIDE LINES:\n" + "\n".join(g), ids


def judge(cv: dict, client: httpx.Client) -> list[dict] | None:
    turns = cv["turns"]
    cases = [t.get("kb_case") for t in turns if t.get("kb_case") in CASES]
    cases += [c for c in CASE_ID.findall(cv.get("expected_case", "")) if c in CASES]
    cases = list(dict.fromkeys(cases))[:4]
    kb, ids = lines_for(cases)
    conv = "\n".join(f"Turn {i}\nCaller: {t['caller']}\nBot: {t['agent']}" for i, t in enumerate(turns, 1))
    schema = {"type": "object", "additionalProperties": False, "required": ["turns"],
              "properties": {"turns": {"type": "array", "minItems": len(turns), "maxItems": len(turns), "items": {
                  "type": "object", "additionalProperties": False, "required": ["verdict", "why", "fix"],
                  "properties": {"verdict": {"type": "string", "enum": ["good", "weak", "wrong", "lame"]},
                                 "why": {"type": "string", "maxLength": 140},
                                 "fix": {"type": "array", "maxItems": 2, "items": {"type": "string", "enum": list(ids)}}}}}}}
    body = {"model": a.model, "temperature": 0, "max_tokens": 160 * len(turns) + 120,
            "chat_template_kwargs": {"enable_thinking": False},   # Qwen3: no <think> before the JSON
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"{kb}\n\nCONVERSATION (the tester expected: "
                                                     f"{cv.get('expected_case', '?')}):\n{conv}\n\nGrade every bot reply."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "grades", "schema": schema, "strict": True}}}
    for attempt in range(2):
        try:
            r = client.post(f"{a.endpoint}/chat/completions", json=body)
            r.raise_for_status()
            got = json.loads(r.json()["choices"][0]["message"]["content"])["turns"]
            break
        except Exception as e:  # noqa: BLE001 - a broken answer: once more, then skip this conversation
            print(f"  {cv.get('id')}: attempt {attempt + 1} failed: {e!r}"[:200], flush=True)
            got = None
    if not got or len(got) != len(turns):
        return None
    out = []
    for t, g in zip(turns, got):
        row = {"caller": t["caller"], "agent": t["agent"], "kb_case": t.get("kb_case", ""), "verdict": g["verdict"],
               "why": " ".join(str(g.get("why", "")).split())}
        fix = [x for x in g.get("fix", []) if x in ids]
        if g["verdict"] != "good" and fix:
            case = next((ids[x][0] for x in fix if ids[x][0]), t.get("kb_case") or (cases[0] if cases else ""))
            row["correction"] = {"type": "kb_line", "case": case, "text": " ".join(ids[x][1] for x in fix)}
        out.append(row)
    return out


d = ROOT / f"out/swarm/round_{a.round}"
(d / a.out).mkdir(exist_ok=True)
t0 = time.time()
with httpx.Client(timeout=900) as client:
    for sf in sorted(d.glob("slice_*.jsonl"), key=lambda p: int(p.stem.split("_")[1])):
        jf = d / a.out / f"{sf.stem}.json"
        convs = [json.loads(x) for x in sf.read_text(encoding="utf-8").splitlines() if x.strip()]
        if jf.exists() or not convs or (a.slices and int(sf.stem.split("_")[1]) not in a.slices):
            continue
        done = []
        for cv in convs:
            g = judge(cv, client)
            if g:
                done.append({"id": cv.get("id"), "expected_case": cv.get("expected_case", ""), "turns": g,
                             "problem": "", "fix_hint": ""})
        if done:
            jf.write_text(json.dumps({"area": f"local judge ({a.model}) round {a.round} {sf.stem}", "conversations": done,
                                      "top_issues": [], "summary": "graded by the local judge"}, ensure_ascii=False),
                          encoding="utf-8")
        else:   # nothing judged: after two such phases the slice is set aside so the round can still be merged
            ff = d / a.out / f"{sf.stem}.fails"
            n_fail = (int(ff.read_text()) if ff.exists() else 0) + 1
            ff.write_text(str(n_fail))
            if n_fail >= 2:
                sf.rename(sf.parent / (sf.name + ".unjudged"))
                print(f"{sf.stem}: nothing judged in {n_fail} phases, set aside", flush=True)
        good = sum(t["verdict"] == "good" for c in done for t in c["turns"])
        n = sum(len(c["turns"]) for c in done)
        print(f"{sf.stem}: {len(done)}/{len(convs)} conversations, {good}/{n} good, {(time.time() - t0) / 60:.0f} min", flush=True)
print("local judging finished", flush=True)
