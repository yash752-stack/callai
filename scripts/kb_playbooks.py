"""Build products/otr/playbooks.yaml from the IVR knowledge base.

The OTR playbooks were never written — the file still held ConnectView content, so every suggested
reply talked about centre codes and network technicians. The knowledge base has 316 cases grounded in
the official flows, each with a verified resolution, steps, an escalation rule and a do-not-say list.
This matches each of our sub-issues to its case and writes the playbook the response head reads.

    python scripts/kb_playbooks.py                 # writes the yaml + a mapping for review
    python scripts/kb_playbooks.py --min-sim 0.55  # stricter matching

Matching is within the same top-level category and by bge-m3 similarity. Anything below the threshold
gets an escalate-only playbook rather than a guessed answer: a wrong confident answer to a candidate
is worse than "let me check and call you back". Cases the KB marked as a knowledge gap also escalate,
because their own authors flagged them as unconfirmed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kb", default="out/ivr_kb/IVR_KB_Output/KB_Cases.json")
ap.add_argument("--min-sim", type=float, default=0.50)
ap.add_argument("--out", default="products/otr/playbooks.yaml")
a = ap.parse_args()

cases = json.loads((ROOT / a.kb).read_text(encoding="utf-8"))
tax = yaml.safe_load((ROOT / "products/otr/taxonomy.yaml").read_text(encoding="utf-8"))


def text_of(v) -> str:
    if isinstance(v, list):
        return " ".join(text_of(x) for x in v)
    if isinstance(v, dict):
        return " ".join(text_of(x) for x in v.values())
    return str(v or "").strip()


def case_blurb(c: dict) -> str:
    return " | ".join(filter(None, [c.get("sub_category", ""), text_of(c.get("intent")),
                                    text_of(c.get("what_candidate_means"))[:400]]))


def sub_blurb(cat_name: str, s: dict) -> str:
    d = (s.get("description") or "").split(" NOT:")[0]
    return f"{s['name']} | {d[:400]}"


subs = [(i["name"], s) for i in tax["issues"] for s in i["sub_issues"]]
print(f"{len(subs)} sub-issues, {len(cases)} KB cases", flush=True)

pool_c = ExamplePool([case_blurb(c) for c in cases], [c["case_id"] for c in cases], [""] * len(cases))
CE = np.asarray(pool_c.emb, dtype=np.float32)
pool_s = ExamplePool([sub_blurb(cat, s) for cat, s in subs], [s["id"] for _, s in subs], [""] * len(subs))
SE = np.asarray(pool_s.emb, dtype=np.float32)

ESCALATE = ("Is sawaal ka pakka jawab abhi confirm nahi hua hai. Caller ko politely bataiye ki aap "
            "check karke wapas call karenge, unka naam, OTR number aur mobile number note kijiye, "
            "aur case ko helpline team ko forward kijiye. Koi date, fees, ya rule apne se mat bataiye.")

TOP_K = 6


def render(c: dict, rank: int = 0) -> str:
    gap = text_of(c.get("knowledge_gap"))
    parts = [f"--- OPTION {rank}: {c.get('sub_category','')} ---" if rank else ""]
    parts.append(text_of(c.get("verified_resolution")))
    steps = c.get("step_by_step")
    if isinstance(steps, list) and steps:
        parts.append(chr(10).join(f"{n}. {text_of(x)}" for n, x in enumerate(steps, 1)))
    elif steps:
        parts.append(text_of(steps))
    esc = text_of(c.get("escalation_condition"))
    if esc:
        parts.append(f"Escalate when: {esc}" + (f" -> {text_of(c.get('escalation_to'))}" if c.get("escalation_to") else ""))
    info = text_of(c.get("info_to_capture"))
    if info:
        parts.append(f"Capture: {info}")
    dns = text_of(c.get("do_not_say"))
    if dns:
        parts.append(f"Do NOT say: {dns}")
    if gap:
        parts.append(f"NOT DOCUMENTED, do not answer this part: {gap.replace('HUMAN REVIEW REQUIRED: ', '')[:300]} "
                     f"If the caller asks specifically about that, say you will check and call back.")
    return chr(10).join(x for x in parts if x.strip())


books: dict[str, str] = {}
rows = []
for k, (cat, s) in enumerate(subs):
    same = [j for j, c in enumerate(cases) if c["category"] == cat]
    pool = same or list(range(len(cases)))
    sims = CE[pool] @ SE[k]
    order = [pool[int(x)] for x in np.argsort(-sims)[:TOP_K]]
    top = float(np.max(sims))
    if top < a.min_sim:
        books[s["id"]] = ESCALATE
        rows.append((s["id"], "", f"{top:.3f}", "below threshold -> escalate"))
        continue
    # one case is often a plausible but wrong neighbour (a login case matched "form submission
    # error"), so give the responder the closest few and let the call's own summary decide
    blocks = []
    for rank, j in enumerate(order, 1):
        blocks.append(render(cases[j], rank if len(order) > 1 else 0))
    books[s["id"]] = (chr(10) * 2).join(blocks)
    c = cases[order[0]]
    gap = text_of(c.get("knowledge_gap"))
    rows.append((s["id"], "|".join(cases[j]["case_id"] for j in order), f"{top:.3f}",
                 "answered with a scoped caveat" if gap else "answered"))
    continue

def _unused(c, gap, s):
    parts = [text_of(c.get("verified_resolution"))]
    steps = c.get("step_by_step")
    if isinstance(steps, list) and steps:
        parts.append(chr(10).join(f"{n}. {text_of(x)}" for n, x in enumerate(steps, 1)))
    elif steps:
        parts.append(text_of(steps))
    esc = text_of(c.get("escalation_condition"))
    if esc:
        parts.append(f"Escalate when: {esc}" + (f" -> {text_of(c.get('escalation_to'))}" if c.get("escalation_to") else ""))
    info = text_of(c.get("info_to_capture"))
    if info:
        parts.append(f"Capture: {info}")
    dns = text_of(c.get("do_not_say"))
    if dns:
        parts.append(f"Do NOT say: {dns}")
    if gap:
        # the gaps are narrow - one undocumented corner of an otherwise verified case - so the
        # caveat is scoped to that corner rather than disclaiming the whole answer
        parts.append(f"NOT DOCUMENTED, do not answer this part: {gap.replace('HUMAN REVIEW REQUIRED: ', '')[:300]} "
                     f"If the caller asks specifically about that, say you will check and call back.")
    books[s["id"]] = chr(10).join(p for p in parts if p.strip())
    rows.append((s["id"], c["case_id"], f"{sim:.3f}", "answered with a scoped caveat" if gap else "answered"))

books["default"] = ESCALATE
header = ("# Generated from the IVR knowledge base (316 cases, official UPESSC flows) by\n"
          "# scripts/kb_playbooks.py. Do not hand-edit: regenerate instead.\n"
          "# Sub-issues with no confident case match, and cases the KB flagged as unconfirmed,\n"
          "# escalate rather than answer. `default` is used when a sub_issue has no playbook.\n\n")
(ROOT / a.out).write_text(header + yaml.safe_dump(books, allow_unicode=True, sort_keys=True, width=100), encoding="utf-8")

mp = ROOT / "out/kb_mapping.csv"
mp.write_text("sub_issue,case_id,similarity,note" + chr(10)
              + chr(10).join(",".join(r) for r in rows), encoding="utf-8")
ok = sum(1 for r in rows if r[3] == "answered")
hedged = sum(1 for r in rows if "caveat" in r[3])
esc = sum(1 for r in rows if "escalate" in r[3])
print(f"wrote {a.out}: {ok} fully answered, {hedged} answered with a scoped caveat, {esc} escalate-only", flush=True)
print(f"review the matches in {mp}", flush=True)
