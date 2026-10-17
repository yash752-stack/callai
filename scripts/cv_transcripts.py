"""ConnectView: Hinglish transcripts in the same style as OTR, with speaker roles and call direction, for every call.

Recordings are stereo and channel A is the control room (CCR): in the transcripts A carries 304 of the 334 lines
with control-room questions (present count, call back on extension N, "control room se ... baat kar rahi hoon"),
so A -> "CCR", B -> "CENTRE". Text is romanized with the OTR romanizer (callai/romanize.py).
Call direction (GSSSB brief: CCR -> Centre / Centre -> CCR), from two cues:
  answer   the centre saying hello first means it answered, so the control room called (a control-room hello
           first is NOT evidence: reading disagreements showed the CCR greets first on calls it places);
  intro    a side introducing itself in the first lines ("control room se bol/baat ...", "centre ... se bol ...")
           is the caller.
Both agree -> high confidence; one cue -> medium; conflict or none -> the answer cue, low confidence.
Cross-checked against the LLM's own "caller" field where a classification run exists.

    python scripts/cv_transcripts.py
Writes data/transcripts/connectview_hinglish.jsonl {file, dialogue, direction, direction_confidence,
duration_s} and out/cv_transcripts.txt; appends a line to out/progress.log.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.romanize import Romanizer  # noqa: E402

GREET = re.compile("हेलो|हैलो|हलो|हेल्लो|नमस्ते|नमस्कार|प्रणाम|\\bhello\\b|\\bhallo\\b", re.I)
INTRO_CCR = re.compile("कंट्रोल ?रूम से|कमांड कंट्रोल|सीसीआर से|control room se", re.I)
INTRO_CEN = re.compile("(सेंटर|केंद्र|स्कूल|विद्यालय|कॉलेज)[^।]{0,40}से (बोल|बात)|(सेंटर|केंद्र) नंबर", re.I)
ROLE = {"A": "CCR", "B": "CENTRE"}


def direction(lines):
    ans = None
    for ch, body in lines[:6]:
        if GREET.search(body):
            ans = ch
            break
    intro = None
    for ch, body in lines[:4]:
        if ch == "A" and INTRO_CCR.search(body):
            intro = "A"
            break
        if ch == "B" and INTRO_CEN.search(body):
            intro = "B"
            break
    # the control room often says hello first on calls it places, so only a CENTRE greeting-first is evidence
    by_answer = "CCR -> Centre" if ans == "B" else None
    by_intro = None if intro is None else ("CCR -> Centre" if intro == "A" else "Centre -> CCR")
    if by_answer and by_intro:
        return (by_answer, "high") if by_answer == by_intro else (by_intro, "low")
    if by_answer or by_intro:
        return by_answer or by_intro, "medium"
    return "unclear", "none"


def main():
    R = Romanizer.load()
    rows = [json.loads(l) for l in (ROOT / "data/transcripts/connectview_all_asr.jsonl").read_text(encoding="utf-8").split(chr(10)) if l.strip()]
    out, dirs, conf = [], Counter(), Counter()
    for r in rows:
        f = str(r["file"]).replace(".wav", "")
        lines = []
        for line in (r.get("dialogue") or "").split(chr(10)):
            if len(line) > 2 and line[1] == ":" and line[0] in ROLE:
                lines.append((line[0], line[2:].strip()))
        d, c = direction(lines)
        dirs[d] += 1
        conf[c] += 1
        roman = [f"{ROLE[ch]}: {R.text(body).strip()}" for ch, body in lines if body.strip()]
        merged = []
        for line in roman:
            role, _, txt = line.partition(": ")
            if not txt:
                continue
            if merged and merged[-1][0] == role:
                merged[-1][1] += " " + txt
            else:
                merged.append([role, txt])
        out.append({"file": f, "duration_s": r.get("duration_s"), "direction": d, "direction_confidence": c,
                    "dialogue": chr(10).join(f"{role}: {txt}" for role, txt in merged)})
    dst = ROOT / "data/transcripts/connectview_hinglish.jsonl"
    with dst.open("w", encoding="utf-8") as fh:
        for o in out:
            fh.write(json.dumps(o, ensure_ascii=False) + chr(10))
    lines = [f"ConnectView Hinglish transcripts: {len(out)} calls -> {dst.relative_to(ROOT)}",
             "direction: " + ", ".join(f"{k} {v}" for k, v in dirs.most_common()),
             "confidence: " + ", ".join(f"{k} {v}" for k, v in conf.most_common())]
    # cross-check against the LLM's caller field from classification runs on sets A and B
    llm = {}
    for p in sorted((ROOT / "out").glob("exp_qwen14b_retrieval6_*/results.csv")) + sorted((ROOT / "out").glob("exp_qwen14b_reason_*/results.csv")):
        try:
            df = pd.read_csv(p, dtype=str).fillna("")
        except Exception:
            continue
        if "caller" not in df.columns:
            continue
        for fid, cl in zip(df.file.str.replace(".wav", "", regex=False), df.caller):
            if cl in ("control_room", "centre"):
                llm.setdefault(fid, "CCR -> Centre" if cl == "control_room" else "Centre -> CCR")
    by = {o["file"]: o for o in out}
    both = [(by[f]["direction"], llm[f], by[f]["direction_confidence"]) for f in llm if f in by and by[f]["direction"] != "unclear"]
    if both:
        agree = sum(1 for a, b, _ in both if a == b) / len(both)
        hi = [(a, b) for a, b, c in both if c == "high"]
        lines.append(f"agreement with the LLM's caller field: {agree:.0%} of {len(both)} calls"
                     + (f" (high-confidence calls {sum(1 for a, b in hi if a == b) / len(hi):.0%} of {len(hi)})" if hi else ""))
    txt = chr(10).join(lines)
    (ROOT / "out/cv_transcripts.txt").write_text(txt + chr(10), encoding="utf-8")
    print(txt)
    with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + " | ".join(lines) + chr(10))


if __name__ == "__main__":
    main()
