"""Learn how the portal (Gemini) spells what our ASR writes in Devanagari, from calls where we hold both,
then score the romanizer on held-out calls by LITERAL word error rate against the portal text.

    python scripts/build_lexicon.py            # align train pairs (cached), learn, evaluate ablations
    python scripts/build_lexicon.py --reuse    # reuse out/lexicon_events.json (fast re-selection)

Alignment: every word of both transcripts gets a phonetic key (our words rule-romanized first) and the key
sequences are aligned with jiwer. From the alignments we learn, for each Devanagari word of ours:
  map     its most frequent portal spelling (kept if frequent and either similar or clearly dominant);
  bigram  a different spelling when the previous word changes the portal's choice (clear majority only);
  expand  a word the portal writes right after it that we did not (kept only if that happens most times);
  drop    the word itself, when most of its occurrences have no counterpart in the portal text.
Thresholds are fixed up front (no tuning on the test calls). Writes models/romanize_lexicon.json and
out/romanize_eval.txt.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter, defaultdict
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.romanize import LEXICON, Romanizer, has_devanagari, letters_of, rule_word  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]   # asr_compare parses argv at import
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--min-count", type=int, default=2)
ap.add_argument("--min-share", type=float, default=0.2)
ap.add_argument("--min-sim", type=float, default=0.45)
ap.add_argument("--loose-count", type=int, default=5)
ap.add_argument("--loose-share", type=float, default=0.5)
ap.add_argument("--bigram-count", type=int, default=5)
ap.add_argument("--bigram-share", type=float, default=0.6)
ap.add_argument("--expand-count", type=int, default=10)
ap.add_argument("--expand-share", type=float, default=0.6)
ap.add_argument("--drop-count", type=int, default=20)
ap.add_argument("--drop-share", type=float, default=0.6)
ap.add_argument("--reuse", action="store_true")
a = ap.parse_args()

TRAIN = [("data/otr/pool_transcripts.jsonl", "data/otr/asr_pool_tx.jsonl"),
         ("data/otr/pool_full_transcripts.jsonl", "data/otr/asr_other_tx.jsonl"),
         ("data/otr/unlabelled_transcripts.jsonl", "data/otr/asr_other_tx.jsonl"),
         ("data/otr/pool_full_transcripts.jsonl", "data/otr/asr_other2_tx.jsonl"),
         ("data/otr/unlabelled_transcripts.jsonl", "data/otr/asr_other2_tx.jsonl")]
TEST = ("data/otr/test_transcripts.jsonl", "data/otr/asr_test_tx.jsonl")
EVENTS = ROOT / "out/lexicon_events.json"
SPK = re.compile(r"^\s*(?:[A-B]|AGENT|CANDIDATE|CALLER)\s*[:\-]\s*", re.I | re.M)
CLEAN = re.compile(r"[^\w" + chr(0x900) + "-" + chr(0x963) + chr(0x966) + "-" + chr(0x97F) + "]+")
TAB = chr(9)


def read(p):
    path = ROOT / p
    if not path.exists():
        return {}
    return {json.loads(l)["file"].replace(".wav", ""): json.loads(l)["dialogue"]
            for l in path.read_text(encoding="utf-8").split(chr(10)) if l.strip()}


def toks(text: str, lower: bool) -> list[str]:
    """Words as the scorer sees them, except that apostrophe words (ma'am) stay whole."""
    t = SPK.sub(" ", text or "").replace("।", " ").replace("॥", " ")
    out = []
    for w in t.split():
        w = w.strip(chr(39))
        if chr(39) in w and lower:
            w = chr(39).join(x for x in (CLEAN.sub("", y) for y in w.split(chr(39))) if x)
        else:
            w = CLEAN.sub("", w)
        if w:
            out.append(w.lower() if lower else w)
    return out


def key(w: str) -> str:
    return ac.phon(rule_word(w) if has_devanagari(w) else w.lower().replace(chr(39), ""))


def collect(files, portal, ours):
    """Alignment events over the training calls."""
    ev = {"map": defaultdict(Counter), "bigram": defaultdict(Counter), "next_del": defaultdict(Counter),
          "next_key": defaultdict(Counter), "ins": Counter(), "occ": Counter()}
    for f in files:
        g, o = toks(portal[f], True), toks(ours[f], False)
        if not g or not o:
            continue
        ok = [key(w) for w in o]
        out = jiwer.process_words(" ".join(key(w) for w in g), " ".join(ok))
        chunks = out.alignments[0]
        for j, w in enumerate(o):
            if has_devanagari(w):
                ev["occ"][w] += 1
                ev["next_key"][w][ok[j + 1] if j + 1 < len(o) else ""] += 1
        for ci, ch in enumerate(chunks):
            if ch.type in ("equal", "substitute"):
                for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                    if not has_devanagari(o[j]):
                        continue
                    ev["map"][o[j]][g[i]] += 1
                    if j > 0 and has_devanagari(o[j - 1]):
                        ev["bigram"][o[j - 1] + TAB + o[j]][g[i]] += 1
                    last = (i == ch.ref_end_idx - 1)
                    if last and ci + 1 < len(chunks) and chunks[ci + 1].type == "delete":
                        ev["next_del"][o[j]][g[chunks[ci + 1].ref_start_idx]] += 1
            elif ch.type == "insert":
                for j in range(ch.hyp_start_idx, ch.hyp_end_idx):
                    if has_devanagari(o[j]):
                        ev["ins"][o[j]] += 1
    return ev


test_ids = set(read(TEST[0]))
portal, ours = {}, {}
for pp, op in TRAIN:
    p_, o_ = read(pp), read(op)
    for f in p_:
        if f in o_ and f not in test_ids:
            portal[f], ours[f] = p_[f], o_[f]
files = sorted(portal)
if a.reuse and EVENTS.exists():
    raw = json.loads(EVENTS.read_text(encoding="utf-8"))
    ev = {k: (Counter(v) if k in ("ins", "occ") else defaultdict(Counter, {x: Counter(y) for x, y in v.items()}))
          for k, v in raw.items()}
else:
    ev = collect(files, portal, ours)
    EVENTS.write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
print(f"train calls {len(files)} | Devanagari words seen {len(ev['occ'])}", flush=True)

lex = {}
for d, c in ev["map"].items():
    g, k = c.most_common(1)[0]
    tot = sum(c.values())
    sim = difflib.SequenceMatcher(None, rule_word(d), g.replace(chr(39), "")).ratio()
    if k >= a.min_count and k / tot >= a.min_share and not letters_of(d) and \
            (sim >= a.min_sim or key(d) == key(g) or (k >= a.loose_count and k / tot >= a.loose_share)):
        lex[d] = g
big = {}
for pd_, c in ev["bigram"].items():
    g, k = c.most_common(1)[0]
    d = pd_.split(TAB)[1]
    if k >= a.bigram_count and k / sum(c.values()) >= a.bigram_share and g != lex.get(d) and d in lex:
        big[pd_] = g
exp = {}
for d, c in ev["next_del"].items():
    w, k = c.most_common(1)[0]
    denom = ev["occ"][d] - ev["next_key"][d].get(key(w), 0)   # occurrences where we did not already write it
    if k >= a.expand_count and denom > 0 and k / denom >= a.expand_share:
        exp[d] = w
drop = sorted(d for d, n in ev["occ"].items() if n >= a.drop_count and ev["ins"][d] / n >= a.drop_share)
LEXICON.parent.mkdir(parents=True, exist_ok=True)
LEXICON.write_text(json.dumps({"map": lex, "bigram": big, "expand": exp, "drop": drop, "train_calls": len(files),
                               "params": vars(a)}, ensure_ascii=False, indent=0), encoding="utf-8")
print(f"map {len(lex)} | bigram {len(big)} | expand {len(exp)} | drop {len(drop)} -> {LEXICON}", flush=True)
print("expand:", list(exp.items())[:15])
print("drop:", drop[:30])

# ---- held-out evaluation: literal WER against the portal text
tp, to = read(TEST[0]), read(TEST[1])
tfiles = [f for f in tp if f in to and tp[f].strip() and to[f].strip()]
variants = {"itrans (baseline)": None, "rules": Romanizer(), "map": Romanizer(lex),
            "map+bigram": Romanizer(lex, big), "map+expand": Romanizer(lex, expand=exp),
            "map+drop": Romanizer(lex, drop=drop), "all": Romanizer(lex, big, exp, drop)}
res = {k: [] for k in variants}
corp = {k: ([], []) for k in variants}
for f in tfiles:
    ref = ac.norm(tp[f])
    if not ref.split():
        continue
    for k, R in variants.items():
        h = ac.norm(to[f]) if R is None else ac.norm(R.text(to[f]))
        res[k].append(jiwer.wer(ref, h) if h.split() else 1.0)
        corp[k][0].append(ref)
        corp[k][1].append(h)
lines = [f"held-out test calls: {len(res['all'])}   literal WER vs portal text (fillers removed); train calls {len(files)}"]
for k, v in res.items():
    lines.append(f"  {k:<18s} mean {np.mean(v):.3f}   median {np.median(v):.3f}   corpus {jiwer.wer(corp[k][0], corp[k][1]):.3f}")
out = jiwer.process_words(corp["all"][0], corp["all"][1])
T = out.hits + out.substitutions + out.deletions
lines.append(f"all: hits {out.hits / T:.1%}  substitutions {out.substitutions / T:.1%}  "
             f"deletions {out.deletions / T:.1%}  insertions {out.insertions / T:.1%}")
txt = chr(10).join(lines)
print(txt)
(ROOT / "out/romanize_eval.txt").write_text(txt, encoding="utf-8")
