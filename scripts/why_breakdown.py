"""What the judges complained about, by kind, for one or more rounds (test set vs real callers).

    python scripts/why_breakdown.py 9 10
A bad reply can count in several kinds (its "why" mentions several problems).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = {
    "re-asks a given detail": r"re-?ask|already (gave|given|said|told|named|stated|answered|confirmed|mentioned)|asks? (again|for .{0,40} again)|just (said|gave|told)",
    "drops a 2nd question / half answer": r"second (question|half|part)|two[- ]part|half (an )?answer|both (halves|questions|parts)|ignores the .{0,30}(question|part)|skips the .{0,30}(question|part)|only (one|half)",
    "wrong case / topic": r"wrong case|neighbou?ring case|unrelated case|different case|belongs to [A-Z]{2,5}-|another case|routed? to|look-?alike|keyword",
    "wrong exam's rule": r"(assistant teacher|pgt|assistant professor|special tet|atp|\bap\b)[^.]{0,40}(rule|line|date|fee)[^.]{0,30}(to|for) (an? )?(assistant teacher|pgt|assistant professor|special tet|atp|\bap\b)|wrong exam|other exam",
    "guessed case on a vague opener": r"vague|opener|no problem (stated|said)|not (yet )?(stated|said) (the|a|what)|guess(ed|es)?|half[- ]finished|unfinished|fragment",
    "escalation timing / missing": r"escalat",
    "filler / generic line": r"filler|generic|g[3-6]\b|'?ji,? samajh gaya|empathy[- ]only|aur koi sawaal",
    "repeats itself": r"repeat|word for word|verbatim|again the same|loop",
    "misses a KB fact it has": r"leaves out|omits|misses|without the|kb (has|gives|says)|in the kb|f-[a-z]{2,4}-\d",
    "speech-recognition garble": r"garble|asr|transcription|mis-?heard",
}
for rnd in sys.argv[1:]:
    d = json.loads((ROOT / f"out/swarm_round{rnd}.json").read_text(encoding="utf-8"))
    d = d.get("result", d)
    for label, pick in (("test set", lambda i: not i.startswith("real-")), ("real callers", lambda i: i.startswith("real-"))):
        bad = [t for r in d.get("results", []) if r for cv in r.get("conversations", []) if pick(str(cv.get("id") or ""))
               for t in cv.get("turns", []) if t.get("verdict") != "good"]
        c = Counter(k for t in bad for k, rx in KINDS.items() if re.search(rx, t.get("why", ""), re.I))
        print(f"round {rnd} {label}: {len(bad)} bad replies")
        for k, n in c.most_common():
            print(f"   {n:4d} ({n / max(1, len(bad)):.0%})  {k}")
