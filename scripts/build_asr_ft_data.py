"""Training data for an ASR fine-tune toward the portal's Gemini transcripts: audio windows with Gemini text.

Our ASR gives segment timings; Gemini gives the text we want to reproduce but no timings. For each call:
our segments are romanized and word-aligned to the Gemini words (phonetic keys); every Gemini word inherits the
segment of the word it aligned to (words we missed inherit the preceding aligned word's segment); the call is cut
into windows of at most 28 s, only at pauses of 0.8 s or more (cut in the middle of the pause), so short quiet
words between segments stay inside a window. A window is kept when at least half of its Gemini words matched
our ASR phonetically (a guard against misaligned text). Test calls are excluded (they are the evaluation set);
their windows are written separately, without text, for inference.

    python scripts/build_asr_ft_data.py
Writes kaggle/asr_ft_data/{train_windows.csv, test_windows.csv, dataset-metadata.json} and logs to
out/build_asr_ft_data.log.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from turn_data import TAG, ROLE_OF, ac, load_calls  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402
from callai.turns import seg_words  # noqa: E402
from callai.windows import windows_for as overlapped  # noqa: E402
import argparse  # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument('--overlap', type=float, default=0.0,
                 help='seconds each window extends past its seams; must match inference (run_asr --overlap)')
_ap.add_argument('--out', default='kaggle/asr_ft_data')
ARGS = _ap.parse_args()

OUT = ROOT / ARGS.out
MAX_WIN, MIN_CUT_GAP, PAD = 28.0, 0.8, 0.3
LOG = ROOT / "out/build_asr_ft_data.log"


def log(m):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%H:%M:%S ") + m + chr(10))
    print(m, flush=True)


def gemini_tokens(dialogue: str):
    """Original Gemini tokens (with their punctuation), each with its normalized words for alignment."""
    toks = []
    for line in (dialogue or "").split(chr(10)):
        m = TAG.match(line)
        if m and m.group(1).upper() in ROLE_OF:
            line = line[m.end():]
        for t in line.split():
            toks.append((t, seg_words(t)))
    return toks


def windows_for(segs):
    """Cut points only at pauses >= MIN_CUT_GAP; windows <= MAX_WIN. -> list of (start, end, [seg indices])."""
    wins, cur = [], []
    for i, s in enumerate(segs):
        if cur:
            w_start = float(segs[cur[0]]["start"])
            gap = float(s["start"]) - float(segs[cur[-1]]["end"])
            if float(s["end"]) - w_start > MAX_WIN or (gap >= MIN_CUT_GAP and float(s["end"]) - w_start > 12.0):
                wins.append(cur)
                cur = []
        cur.append(i)
    if cur:
        wins.append(cur)
    out = []
    for k, idx in enumerate(wins):
        a = float(segs[idx[0]]["start"])
        b = float(segs[idx[-1]]["end"])
        prev_end = float(segs[wins[k - 1][-1]]["end"]) if k else 0.0
        next_start = float(segs[wins[k + 1][0]]["start"]) if k + 1 < len(wins) else b + PAD
        a = max(0.0, max(prev_end, a - PAD) if k else a - PAD)
        b = min(next_start, b + PAD) if k + 1 < len(wins) else b + PAD
        if b - a > 30.0:
            b = a + 30.0
        out.append((round(a, 2), round(b, 2), idx))
    return out


LOG.write_text("", encoding="utf-8")
R = Romanizer.load()
portal, ours, test_ids = load_calls()
urls = {}
with open(ROOT / "kaggle/asr_input/otr_recordings.csv", encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        urls[r["file"]] = r["url"]
OUT.mkdir(parents=True, exist_ok=True)
train_rows, test_rows = [], []
kept = dropped = 0
calls = [f for f in ours if f in urls]
log(f"calls with our segments and an audio URL: {len(calls)} (test {sum(1 for f in calls if f in test_ids)})")
for n, f in enumerate(calls, 1):
    segs = [s for s in (ours[f].get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
    if not segs:
        continue
    wins = windows_for(segs)
    if ARGS.overlap:
        ext = overlapped([{"start": float(x["start"]), "end": float(x["end"])} for x in segs], ARGS.overlap)
        assert len(ext) == len(wins), f"{f}: cutter mismatch {len(ext)} vs {len(wins)}"
        wins = [(lo, hi, idx) for (lo, hi), (_, _, idx) in zip(ext, wins)]
    if f in test_ids:
        test_rows += [{"file": f, "url": urls[f], "start": a, "end": b, "win": k} for k, (a, b, _) in enumerate(wins)]
        continue
    if f not in portal:
        continue
    # align Gemini words to our segment words
    o_words, o_seg = [], []
    for i, s in enumerate(segs):
        for w in seg_words(R.text(s["text"])):
            o_words.append(w)
            o_seg.append(i)
    g = gemini_tokens(portal[f])
    g_words, g_tok = [], []
    for ti, (t, ws) in enumerate(g):
        for w in ws:
            g_words.append(w)
            g_tok.append(ti)
    if not o_words or not g_words:
        continue
    out = jiwer.process_words(" ".join(ac.phon(w) for w in g_words), " ".join(ac.phon(w) for w in o_words))
    seg_of = [None] * len(g_words)
    hit = [False] * len(g_words)
    for ch in out.alignments[0]:
        if ch.type in ("equal", "substitute"):
            for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                seg_of[i] = o_seg[j]
                hit[i] = ch.type == "equal"
    last = None
    for i in range(len(g_words)):             # missed words inherit the preceding aligned word's segment
        if seg_of[i] is None:
            seg_of[i] = last
        last = seg_of[i]
    first = next((s for s in seg_of if s is not None), 0)
    seg_of = [first if s is None else s for s in seg_of]
    per_win = {}
    if ARGS.overlap:
        # each Gemini word gets a time, interpolated across the words assigned to its segment, and joins
        # every window whose (overlapping) bounds contain it: a word on a seam is in both targets
        by_seg = {}
        for i, sg in enumerate(seg_of):
            by_seg.setdefault(sg, []).append(i)
        t_of = [0.0] * len(g_words)
        for sg, members in by_seg.items():
            s0, s1 = float(segs[sg]["start"]), float(segs[sg]["end"])
            for r, i in enumerate(members):
                t_of[i] = s0 + (s1 - s0) * (r + 0.5) / len(members)
        for k, (lo, hi, _) in enumerate(wins):
            per_win[k] = [i for i in range(len(g_words)) if lo <= t_of[i] <= hi]
    else:
        win_of_seg = {}
        for k, (_, _, idx) in enumerate(wins):
            for i in idx:
                win_of_seg[i] = k
        for i, sg in enumerate(seg_of):
            per_win.setdefault(win_of_seg[sg], []).append(i)
    for k, (a, b, _) in enumerate(wins):
        gi = per_win.get(k, [])
        if len(gi) < 3:
            dropped += 1
            continue
        if sum(hit[i] for i in gi) / len(gi) < 0.5:
            dropped += 1
            continue
        toks, seen = [], set()
        for i in gi:                            # back to the original Gemini tokens, in order, once each
            t = g_tok[i]
            if t not in seen:
                seen.add(t)
                toks.append(g[t][0])
        train_rows.append({"file": f, "url": urls[f], "start": a, "end": b, "text": " ".join(toks)})
        kept += 1
    if n % 500 == 0:
        log(f"{n}/{len(calls)} calls | windows kept {kept} dropped {dropped}")
for name, rows, cols in (("train_windows.csv", train_rows, ["file", "url", "start", "end", "text"]),
                         ("test_windows.csv", test_rows, ["file", "url", "start", "end", "win"])):
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
hours = sum(r["end"] - r["start"] for r in train_rows) / 3600
(OUT / "dataset-metadata.json").write_text(json.dumps({"title": "callai-asr-ft-windows", "id": "yash752/callai-asr-ft-windows",
                                                       "licenses": [{"name": "CC0-1.0"}]}, indent=1), encoding="utf-8")
summary = (f"ASR fine-tune data: {kept} training windows ({hours:.0f} h of audio, {len(set(r['file'] for r in train_rows))} calls), "
           f"{dropped} windows dropped by the alignment guard; {len(test_rows)} test windows from "
           f"{len(set(r['file'] for r in test_rows))} held-out calls.")
log(summary)
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + "  " + summary + chr(10))
