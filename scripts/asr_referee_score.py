"""Re-score the referee comparison from the saved referee output.

The first pass stringified the whole ASRResult object, so the reference text carried Python repr
tokens (ASRResult, segments, channel, start, backend, floats) that neither transcript could ever
match. The real transcript is the segments' text fields; pull them out and score again.

    python scripts/asr_referee_score.py
"""
import json
import re
import sys
from importlib import util as _u
from pathlib import Path

import jiwer
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)

SEG = re.compile("text=" + chr(39) + "([^" + chr(39) + "]*)" + chr(39))
rd = lambda p: {json.loads(l)["file"]: json.loads(l)["dialogue"]
                for l in (ROOT / p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}
portal, ours = rd("data/otr/test_transcripts.jsonl"), rd("data/otr/asr_test_tx.jsonl")
ref = pd.read_csv(ROOT / "out/asr_referee.csv", dtype=str).fillna("")


def recall(rw, hw):
    h = {}
    for w in hw:
        h[w] = h.get(w, 0) + 1
    hit = 0
    for w in rw:
        if h.get(w, 0) > 0:
            h[w] -= 1
            hit += 1
    return hit / max(len(rw), 1)


rows = []
for r in ref.itertuples():
    segs = SEG.findall(r.referee_text)
    text = " ".join(segs)
    rw = ac.norm(text, True).split()
    if len(rw) < 15:
        continue
    pw, ow = ac.norm(portal[r.file], True).split(), ac.norm(ours[r.file], True).split()
    rows.append((r.file, len(rw), recall(rw, pw), recall(rw, ow),
                 jiwer.wer(" ".join(rw), " ".join(pw[: len(rw)])), jiwer.wer(" ".join(rw), " ".join(ow[: len(rw)]))))

import statistics as st
n = len(rows)
print(f"{n} calls usable, referee heard {sum(r[1] for r in rows)} words (repr tokens removed)")
print(f"recall of the referee's words:  gemini {st.mean(r[2] for r in rows):.3f}   ours {st.mean(r[3] for r in rows):.3f}")
print(f"WER over the comparable prefix: gemini {st.mean(r[4] for r in rows):.3f}   ours {st.mean(r[5] for r in rows):.3f}")
print(f"ours higher recall on {sum(1 for r in rows if r[3] > r[2])}/{n}; lower prefix WER on {sum(1 for r in rows if r[5] < r[4])}/{n}")
pd.DataFrame(rows, columns=["file", "referee_words", "recall_gemini", "recall_ours", "prefixwer_gemini", "prefixwer_ours"]).to_csv(ROOT / "out/asr_referee_scored.csv", index=False)
print("wrote out/asr_referee_scored.csv")
