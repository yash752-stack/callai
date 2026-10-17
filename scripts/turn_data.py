"""Shared data for the speaker-turn work: portal (Gemini) words with their roles, our ASR segments romanized,
and the alignment that says which portal role each of our segments (or sentences) carries.

    from turn_data import load_calls, label_units
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from importlib import util as _u
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import seg_words  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
_src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(_src[: _src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

PORTAL = ["data/otr/test_transcripts.jsonl", "data/otr/pool_transcripts.jsonl",
          "data/otr/pool_full_transcripts.jsonl", "data/otr/unlabelled_transcripts.jsonl",
          "data/otr/portal_latest_transcripts.jsonl"]   # 1 Oct export: last, so the portal's latest text wins
OURS = ["data/otr/asr_test_tx.jsonl", "data/otr/asr_pool_tx.jsonl", "data/otr/asr_other_tx.jsonl",
        "data/otr/asr_other2_tx.jsonl"]
ROLE_OF = {"A": "CANDIDATE", "CANDIDATE": "CANDIDATE", "CALLER": "CANDIDATE", "B": "AGENT", "AGENT": "AGENT",
           "SYSTEM": "SYSTEM", "IVR": "SYSTEM"}
TAG = re.compile(r"^\s*([A-Za-z]+)\s*:\s*")
SENT = re.compile(r"(?<=[.?!])\s+")


def jl(p):
    path = ROOT / p
    if not path.exists():
        return {}
    return {json.loads(l)["file"].replace(".wav", ""): json.loads(l)
            for l in path.read_text(encoding="utf-8").split(chr(10)) if l.strip()}


def portal_words(dialogue: str) -> list[tuple[str, str]]:
    out, role = [], "CANDIDATE"
    for line in (dialogue or "").split(chr(10)):
        m = TAG.match(line)
        if m and m.group(1).upper() in ROLE_OF:
            role, line = ROLE_OF[m.group(1).upper()], line[m.end():]
        out += [(w, role) for w in seg_words(line)]
    return out


def load_calls():
    portal, ours = {}, {}
    for p in PORTAL:
        portal.update({k: v["dialogue"] for k, v in jl(p).items()})
    for p in OURS:
        ours.update(jl(p))
    test_ids = set(jl(PORTAL[0]))
    return portal, ours, test_ids


def units_of(segs: list[dict], R: Romanizer, split_sentences: bool):
    """-> list of units: dict(seg=index, start, end, text). With split_sentences, a segment's romanized text is
    cut at sentence punctuation into several units that share the segment's timing."""
    units = []
    for i, s in enumerate(segs):
        t = R.text(s.get("text", "")).strip()
        parts = [p for p in SENT.split(t) if p.strip()] if split_sentences else [t]
        for p in parts or [t]:
            units.append({"seg": i, "start": float(s.get("start", 0)), "end": float(s.get("end", 0)), "text": p})
    return units


def label_units(units: list[dict], portal_dialogue: str):
    """Majority portal role per unit (None if nothing aligned) and the aligned (unit, role) word pairs."""
    o_words, o_unit = [], []
    for i, u in enumerate(units):
        for w in seg_words(u["text"]):
            o_words.append(w)
            o_unit.append(i)
    g = portal_words(portal_dialogue)
    if not o_words or not g:
        return [None] * len(units), []
    out = jiwer.process_words(" ".join(ac.phon(w) for w, _ in g), " ".join(ac.phon(w) for w in o_words))
    votes = [Counter() for _ in units]
    pairs = []
    for ch in out.alignments[0]:
        if ch.type in ("equal", "substitute"):
            for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                votes[o_unit[j]][g[i][1]] += 1
                pairs.append((o_unit[j], g[i][1]))
    return [v.most_common(1)[0][0] if v else None for v in votes], pairs
