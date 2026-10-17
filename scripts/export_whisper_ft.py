"""Gemini-style transcripts (CANDIDATE:/AGENT:/SYSTEM: turns) from the fine-tuned Whisper's window text.

The fine-tuned model writes one block of text per window (<= 28 s, several speakers). Speakers come from our timed
ASR segments: each segment gets a role from the voice + words labeller (callai.turns.VoiceTurnLabeller); the
fine-tuned words are aligned to the segments' romanized words (phonetic keys, as in build_asr_ft_data.py), each
word takes the role of the segment it aligns to (unaligned words take their neighbour's), and consecutive words
with the same role become one turn. Calls without our segments get the text without speaker tags.

Scores against the portal's Gemini text: literal WER (tags stripped, same scorer as export_hinglish.py) and word
role agreement (fine-tuned words aligned to Gemini's words; share of aligned words with the same speaker).

    python scripts/export_whisper_ft.py [--src data/otr/asr_all_whisperft_tx.jsonl] [--out ...] [--proxy]
--proxy  sanity check without the fine-tune: uses our own romanized segment text as the "fine-tuned" text, so the
         role agreement should match the voice labeller's own score (~0.82 on held-out calls).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
from turn_data import ROLE_OF, TAG, load_calls  # noqa: E402
from callai.loops import collapse_loops  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import VoiceTurnLabeller, seg_words  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "data/otr/asr_all_whisperft_tx.jsonl"))
ap.add_argument("--out", default=str(ROOT / "data/otr/hinglish_transcripts_whisperft.jsonl"))
ap.add_argument("--proxy", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--no-progress-log", action="store_true")
a = ap.parse_args()


def align_map(src_words, tgt_words):
    """For each src word, the index of the tgt word it aligns to (equal/substitute), else None."""
    m = [None] * len(src_words)
    if not src_words or not tgt_words:
        return m
    out = jiwer.process_words(" ".join(ac.phon(w) or "x" for w in src_words), " ".join(ac.phon(w) or "x" for w in tgt_words))
    for ch in out.alignments[0]:
        if ch.type in ("equal", "substitute"):
            for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                m[i] = j
    return m


def fill(seq):
    """None -> previous value (or the next known one at the start)."""
    last = None
    out = []
    for v in seq:
        last = v if v is not None else last
        out.append(last)
    first = next((v for v in out if v is not None), None)
    return [first if v is None else v for v in out]


def gemini_roles(dialogue):
    words, roles = [], []
    for line in (dialogue or "").split(chr(10)):
        m = TAG.match(line)
        role = ROLE_OF.get(m.group(1).upper()) if m else None
        body = line[m.end():] if m else line
        for w in seg_words(body):
            words.append(w)
            roles.append(role)
    return words, roles


R = Romanizer.load()
VT = VoiceTurnLabeller.load(romanizer=R)
portal, ours, test_ids = load_calls()
if a.proxy:
    rows = []
    for f in sorted(test_ids):
        if f in ours:
            segs = [s for s in (ours[f].get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
            rows.append({"file": f, "set": "test", "dialogue": " ".join(R.text(s["text"]) for s in segs)})
else:
    rows = [json.loads(l) for l in Path(a.src).read_text(encoding="utf-8").split(chr(10)) if l.strip()]
if a.limit:
    rows = rows[: a.limit]
wer = {"test": [], "train": []}
agree = {"test": [0, 0], "train": [0, 0]}
n_turns = 0
with open(a.out if not a.proxy else os.devnull, "w", encoding="utf-8") as fh:
    for r in rows:
        f = str(r["file"]).replace(".wav", "")
        wins = r.get("windows") or []
        # decoder loops collapsed per window (callai/loops.py: 28.4% -> 24.5% vs Gemini on held-out); raw text stays in src
        text = " ".join(collapse_loops(w[2]) for w in wins if len(w) > 2 and str(w[2]).strip()) if wins else (r.get("dialogue") or "")
        toks = text.split()
        segs = [s for s in (ours.get(f, {}).get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
        tok_role = [None] * len(toks)
        if segs and toks:
            texts = [R.text(s["text"]).strip() for s in segs]
            roles = VT.roles(segs, texts, VT.embeddings(f, len(segs)))
            o_words, o_seg = [], []
            for i, t in enumerate(texts):
                for w in seg_words(t):
                    o_words.append(w)
                    o_seg.append(i)
            f_words, f_tok = [], []
            for ti, t in enumerate(toks):
                for w in seg_words(t):
                    f_words.append(w)
                    f_tok.append(ti)
            m = fill([o_seg[j] if j is not None else None for j in align_map(f_words, o_words)])
            for wi, si in enumerate(m):
                if si is not None and tok_role[f_tok[wi]] is None:
                    tok_role[f_tok[wi]] = roles[si]
            tok_role = fill(tok_role)
        if any(tok_role):
            lines = []
            for t, role in zip(toks, tok_role):
                if lines and lines[-1][0] == role:
                    lines[-1][1].append(t)
                else:
                    lines.append([role, [t]])
            dialogue = chr(10).join(f"{role}: {' '.join(ws)}" for role, ws in lines)
            n_turns += 1
        else:
            dialogue = text
        fh.write(json.dumps({"file": f, "set": r.get("set", ""), "dialogue": dialogue, "asr": "whisper-ft"},
                            ensure_ascii=False) + chr(10))
        if f in portal:
            key = "test" if f in test_ids else "train"
            ref, hyp = ac.norm(portal[f]), ac.norm(dialogue)
            if ref.split():
                wer[key].append(jiwer.wer(ref, hyp) if hyp.split() else 1.0)
            if any(tok_role):
                gw, gr = gemini_roles(portal[f])
                fw, fr = [], []
                for t, role in zip(toks, tok_role):
                    for w in seg_words(t):
                        fw.append(w)
                        fr.append(role)
                for i, j in enumerate(align_map(fw, gw)):
                    if j is not None and gr[j]:
                        agree[key][0] += fr[i] == gr[j]
                        agree[key][1] += 1
summary = (f"{'PROXY (our own text) ' if a.proxy else ''}Whisper-ft Gemini-style transcripts: {len(rows)} calls, turns for {n_turns}. "
           + " | ".join(f"{k}: WER {np.mean(v):.1%} on {len(v)} calls, speaker agreement "
                        f"{agree[k][0] / max(1, agree[k][1]):.3f}" for k, v in wer.items() if v))
print(summary)
if not a.proxy and not a.no_progress_log:
    with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + summary + chr(10))
