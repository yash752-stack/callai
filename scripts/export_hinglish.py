"""Write a Gemini-style transcript (Hinglish, CANDIDATE:/AGENT: turns) for every call we transcribed, and score
it against the portal's Gemini text (literal WER, the same scorer as build_lexicon.py).

    python scripts/export_hinglish.py
Output: data/otr/hinglish_transcripts.jsonl  {file, set, dialogue, dialogue_deva}
Log:    out/export_hinglish.log; a summary line is appended to out/progress.log.
Test calls are held out from the lexicon and the turn model; every other call was used to train them, so its
score is in-sample and reported separately.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from importlib import util as _u
from pathlib import Path

import os

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import VoiceTurnLabeller  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

OURS = {"test": "data/otr/asr_test_tx.jsonl", "pool": "data/otr/asr_pool_tx.jsonl",
        "other": "data/otr/asr_other_tx.jsonl", "other2": "data/otr/asr_other2_tx.jsonl"}
PORTAL = ["data/otr/test_transcripts.jsonl", "data/otr/pool_transcripts.jsonl",
          "data/otr/pool_full_transcripts.jsonl", "data/otr/unlabelled_transcripts.jsonl"]
LOG = ROOT / "out/export_hinglish.log"


def jl(p):
    path = ROOT / p
    if not path.exists():
        return {}
    return {json.loads(l)["file"].replace(".wav", ""): json.loads(l) for l in path.read_text(encoding="utf-8").split(chr(10)) if l.strip()}


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%H:%M:%S ") + msg + chr(10))
    print(msg, flush=True)


LOG.write_text("", encoding="utf-8")
R = Romanizer.load()
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
VT = VoiceTurnLabeller.load(romanizer=R)
n_voice = 0
portal = {}
for p in PORTAL:
    portal.update({k: v["dialogue"] for k, v in jl(p).items()})
rows = []
for name, p in OURS.items():
    for f, r in jl(p).items():
        rows.append((name, f, r))
log(f"calls to export: {len(rows)}")
out_path = ROOT / "data/otr/hinglish_transcripts.jsonl"
wer = {"test": [], "train": []}
t0 = time.time()
with out_path.open("w", encoding="utf-8") as fh:
    for n, (name, f, r) in enumerate(rows, 1):
        segs = r.get("segments") or []
        if segs:
            text, used_voice = VT.transcript(segs, f)
            n_voice += used_voice
        else:
            text = R.text(r.get("dialogue", ""))
        fh.write(json.dumps({"file": f, "set": name, "dialogue": text, "dialogue_deva": r.get("dialogue", "")},
                            ensure_ascii=False) + chr(10))
        if f in portal:
            ref, hyp = ac.norm(portal[f]), ac.norm(text)
            if ref.split():
                wer["test" if name == "test" else "train"].append(jiwer.wer(ref, hyp) if hyp.split() else 1.0)
        if n % 250 == 0 or n == len(rows):
            log(f"exported {n}/{len(rows)}  ({time.time() - t0:.0f}s)")
summary = (f"Gemini-style transcripts written for {len(rows)} calls -> {out_path.relative_to(ROOT)}. "
           f"Words differing from Gemini: held-out {np.mean(wer['test']):.1%} on {len(wer['test'])} calls, "
           f"training calls {np.mean(wer['train']):.1%} on {len(wer['train'])} (in-sample). "
           f"Speaker turns from voice + words for {n_voice} calls, words only for {len(rows) - n_voice}.")
log(summary)
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + summary + chr(10))
