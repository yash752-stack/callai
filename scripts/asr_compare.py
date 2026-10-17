"""Compare transcript quality: our ASR (Qwen3-ASR) vs the portal's (Gemini) on the same calls.

There is no ground truth, so a third model is the referee: whichever candidate agrees more with an
independent transcription of the same audio is the better one. Devanagari is transliterated to Latin
first, so the two scripts are comparable word by word.

    python scripts/asr_compare.py --n 30          # referee N calls with faster-whisper
    python scripts/asr_compare.py --agreement     # our-vs-portal agreement only, no referee
"""
import argparse
import json
import re
import sys
from pathlib import Path

import jiwer
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30, help="calls to transcribe with the referee model")
ap.add_argument("--agreement", action="store_true", help="skip the referee, just report our-vs-portal agreement")
a = ap.parse_args()

SPEAKER = re.compile(r"^\s*(?:[A-B]|AGENT|CANDIDATE|CALLER)\s*[:\-]\s*", re.I | re.M)
PUNCT = re.compile(r"[^\w\sऀ-ॿ]+")
DOUBLE = re.compile(r"(.)" + chr(92) + "1+")   # collapse doubled letters: helloo -> helo
FILLER = {"hello", "haan", "ha", "ji", "hmm", "han", "acha", "ok", "okay", "yeah", "yes", "hm"}


def phon(word: str) -> str:
    """Collapse Hinglish spelling conventions (the portal romanises, our ASR writes Devanagari that we
    transliterate), so a word-level comparison measures content rather than orthography."""
    import jellyfish

    w = re.sub(DOUBLE, lambda m: m.group(1), word)
    for src, dst in (("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("ai", "e"), ("au", "o"),
                     ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("ph", "f"), ("th", "t"), ("dh", "d"),
                     ("kh", "k"), ("gh", "g"), ("ch", "c"), ("sh", "s"), ("bh", "b"), ("jh", "j")):
        w = w.replace(src, dst)
    stem = w                                    # keep a non-empty fallback: a word that reduces to
    w = re.sub(r"[aeiou]+$", "", w) or stem     # nothing (pure vowels) would otherwise vanish from the
    try:                                        # token stream and shift every later index
        code = (jellyfish.metaphone(w) or w).replace("X", "S")  # metaphone sends sh/ti to X unevenly
                                                                # across the two spellings
    except Exception:  # noqa: BLE001
        code = w
    return code or w or stem


def norm(t: str, phonetic: bool = False) -> str:
    t = SPEAKER.sub(" ", t or "")
    if re.search(r"[ऀ-ॿ]", t):
        t = t.replace(chr(0x911), chr(0x913)).replace(chr(0x949), chr(0x94B))   # ITRANS has no
        t = transliterate(t, sanscript.DEVANAGARI, sanscript.ITRANS)            # ऑ/ॉ and leaves
        # them as Devanagari, so "ऑप्शन" never matched "option"; map them onto ओ/ो first.
        # ITRANS: anusvara is M, chandrabindu is .N - without the .N the punctuation strip splits
        # "hU.N" into "hu" + "n", which is where the phantom "-> n" substitutions came from
        t = t.replace(".N", "n").replace(".n", "n").replace(".m", "n")
        t = t.replace("M", "n").replace("~N", "n").replace("~n", "n")
    # "ma'am" splits on its apostrophe into "ma" + "am" while the portal often writes "mam": the same
    # word scored as a substitution plus a phantom insertion. Fold every spelling to one token before
    # punctuation is stripped. Same class of fix as the chandrabindu one: orthography, not hearing.
    t = re.sub(r"\b(?:ma['’]?a?m|madam|maam)\b", "maam", t, flags=re.I)
    t = PUNCT.sub(" ", t.lower())
    t = re.sub(r"\s+", " ", t).strip()
    words = [w for w in t.split() if w not in FILLER]
    return " ".join(phon(w) for w in words) if phonetic else " ".join(words)


def read(p):
    return {json.loads(l)["file"].replace(".wav", ""): json.loads(l)["dialogue"] for l in Path(p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


portal = read(ROOT / "data/otr/test_transcripts.jsonl")
ours = read(ROOT / "data/otr/asr_test_transcripts.jsonl")
common = [f for f in portal if f in ours and len(portal[f].split()) > 20 and len(ours[f].split()) > 20]
print(f"{len(common)} test calls have both transcripts", flush=True)

for ph in (False, True):
    pairs = [(norm(portal[f], ph), norm(ours[f], ph)) for f in common]
    wer = jiwer.wer([p for p, _ in pairs], [o for _, o in pairs])
    print(f"our ASR vs portal (Gemini) as reference, {'phonetic' if ph else 'literal'} words: WER {wer:.3f}  (disagreement, neither is truth)", flush=True)
pairs = [(norm(portal[f]), norm(ours[f])) for f in common]
wp = sum(len(p.split()) for p, _ in pairs)
wo = sum(len(o.split()) for _, o in pairs)
print(f"content words: portal {wp}, ours {wo}  ({wo / wp:.2f}x)", flush=True)
if a.agreement:
    sys.exit(0)

from callai import audio as A  # noqa: E402
from callai.asr import WhisperASR  # noqa: E402

REC = ROOT / "data/otr/recordings_test"
sample = [f for f in common if (REC / f"{f}.wav").exists()][: a.n]
print(f"referee: faster-whisper on {len(sample)} calls (Hindi-tuned local model)", flush=True)
ref_model = WhisperASR(model=str(ROOT / "models/whisper-hindi-large-v2-ct2"), device="cpu", compute_type="int8")
rows = []
for i, f in enumerate(sample, 1):
    try:
        res = ref_model.transcribe(A.load(REC / f"{f}.wav"))
        ref_raw = res.text if hasattr(res, "text") else str(res)
        ref = norm(ref_raw, True)
    except Exception as e:  # noqa: BLE001
        print(f"  {f}: referee failed {e}", flush=True)
        continue
    if len(ref.split()) < 15:
        continue
    # The referee runs on the CPU without long-form chunking, so it returns only part of a 5-minute
    # call. Raw WER against a short reference is dominated by insertions (it read >1.0 for both
    # transcripts, which measures length mismatch, not errors). Two length-robust metrics instead:
    #   recall  - what share of the words the referee actually heard appear in the transcript
    #   prefix  - WER over the first len(referee) words only, where the two are comparable
    rw = norm(ref_raw, True).split()
    def recall(hyp):
        h = {}
        for w in norm(hyp, True).split():
            h[w] = h.get(w, 0) + 1
        hit = 0
        for w in rw:
            if h.get(w, 0) > 0:
                h[w] -= 1
                hit += 1
        return hit / max(len(rw), 1)
    def prefix_wer(hyp):
        return jiwer.wer(" ".join(rw), " ".join(norm(hyp, True).split()[:len(rw)]))
    rows.append((f, len(rw), recall(portal[f]), recall(ours[f]), prefix_wer(portal[f]), prefix_wer(ours[f]),
                 ref_raw.replace(chr(10), " ")))
    if i % 5 == 0:
        print(f"  {i}/{len(sample)}", flush=True)
if rows:
    import statistics as st
    pr, orr = st.mean(r[2] for r in rows), st.mean(r[3] for r in rows)
    pw, ow = st.mean(r[4] for r in rows), st.mean(r[5] for r in rows)
    print(f"\nreferee heard {sum(r[1] for r in rows)} words across {len(rows)} calls", flush=True)
    print(f"recall of the referee's words:  portal/Gemini {pr:.3f}   ours {orr:.3f}", flush=True)
    print(f"WER over the comparable prefix: portal/Gemini {pw:.3f}   ours {ow:.3f}", flush=True)
    print(f"ours has higher recall on {sum(1 for r in rows if r[3] > r[2])} of {len(rows)} calls", flush=True)
    print(f"ours has lower prefix WER on {sum(1 for r in rows if r[5] < r[4])} of {len(rows)} calls", flush=True)
    import csv as _csv
    with (ROOT / "out/asr_referee.csv").open("w", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["file", "referee_words", "recall_portal", "recall_ours", "prefixwer_portal", "prefixwer_ours", "referee_text"])
        w.writerows(rows)
    print("wrote out/asr_referee.csv", flush=True)
