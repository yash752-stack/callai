"""Score the Kaggle Whisper fine-tune (yash752/callai-otr-whisper-ft) three ways on the held-out test calls.

(a) literal word error rate vs the portal's Gemini text (same scorer as export_hinglish.py / score_chunktest.py);
(b) faithfulness to the audio: recall of an independent referee ASR's words (whisper-hindi-large-v2, saved in
    out/asr_referee.csv for 30 held-out calls) and WER over the comparable prefix (as scripts/asr_referee_score.py);
(c) the same numbers for our current transcripts (Qwen3-ASR + romanizer) and for Gemini itself, as controls.
If (a) improves while (b) falls, the fine-tune is learning Gemini's habits rather than the audio.

    python scripts/score_whisper_ft.py [--pred out/kaggle_whisper_ft/test_predictions.csv]
Writes out/whisper_ft_eval.txt and data/otr/asr_test_whisperft_tx.jsonl; appends a line to out/progress.log.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from datetime import datetime
from importlib import util as _u
from pathlib import Path

import jiwer
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.loops import collapse_loops  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default=str(ROOT / "out/kaggle_whisper_ft/test_predictions.csv"))
ap.add_argument("--dry", action="store_true", help="print only; write nothing")
a = ap.parse_args()

DEVA = re.compile("[" + chr(0x0900) + "-" + chr(0x097F) + "]")
SEG = re.compile("text=" + chr(39) + "([^" + chr(39) + "]*)" + chr(39))


def jl(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").split(chr(10)):
        if line.strip():
            r = json.loads(line)
            out[str(r["file"]).replace(".wav", "")] = r
    return out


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


R = Romanizer.load()
portal = {k: v["dialogue"] for k, v in jl(ROOT / "data/otr/test_transcripts.jsonl").items()}
ours = {k: R.text(v.get("dialogue", "")) for k, v in jl(ROOT / "data/otr/asr_test_tx.jsonl").items()}
pred = pd.read_csv(a.pred, dtype={"file": str}).fillna("")
ft, ftc = {}, {}
for f, g in pred.sort_values(["file", "win"]).groupby("file"):
    t = " ".join(str(x) for x in g.text if str(x).strip())
    ft[f] = R.text(t) if DEVA.search(t) else t
    tc = " ".join(collapse_loops(str(x)) for x in g.text if str(x).strip())   # loops collapsed per window
    ftc[f] = R.text(tc) if DEVA.search(tc) else tc
with (ROOT / "data/otr/asr_test_whisperft_tx.jsonl").open("w", encoding="utf-8") if not a.dry else open(__import__("os").devnull, "w", encoding="utf-8") as fh:
    for f, t in ft.items():
        fh.write(json.dumps({"file": f, "dialogue": t, "asr_backend": "whisper-ft"}, ensure_ascii=False) + chr(10))

common = sorted(set(ft) & set(ours) & set(portal))
lines = [f"Whisper fine-tune toward Gemini: {len(common)} held-out calls with fine-tune, current and Gemini text.", ""]
lines.append("(a) vs Gemini text (lower is better)")
lines.append(f"  {'system':34s} {'WER':>6s} {'subst':>6s} {'missed':>7s} {'extra':>6s}")
res = {}
for name, sysd in (("current: Qwen3-ASR + romanizer", ours), ("Whisper-turbo fine-tuned", ft),
                   ("fine-tuned + loop collapse", ftc)):
    w, S, D, I, N = [], 0, 0, 0, 0
    for f in common:
        ref, hyp = ac.norm(portal[f]), ac.norm(sysd[f])
        if not ref.split():
            continue
        o = jiwer.process_words(ref, hyp if hyp.split() else "x")
        w.append(o.wer)
        S, D, I, N = S + o.substitutions, D + o.deletions, I + o.insertions, N + len(ref.split())
    res[name] = st.mean(w)
    lines.append(f"  {name:34s} {st.mean(w):6.1%} {S / N:6.1%} {D / N:7.1%} {I / N:6.1%}")
share = sum(1 for f in common if DEVA.search(" ".join(pred[pred.file == f].text.astype(str))))
lines.append(f"  fine-tune windows still in Devanagari (romanized before scoring): {share} of {len(common)} calls")

lines.append("")
lines.append("(b) faithfulness to the audio: independent referee ASR (whisper-hindi-large-v2), held-out calls")
ref = pd.read_csv(ROOT / "out/asr_referee.csv", dtype=str).fillna("")
rows = []
for r in ref.itertuples():
    if r.file not in ft or r.file not in portal or r.file not in ours:
        continue
    rw = ac.norm(" ".join(SEG.findall(r.referee_text)), True).split()
    if len(rw) < 15:
        continue
    sysw = {k: ac.norm(v, True).split() for k, v in (("gemini", portal[r.file]), ("current", ours[r.file]), ("finetuned", ft[r.file]),
                                                      ("collapsed", ftc[r.file]))}
    rows.append({"file": r.file, "n": len(rw),
                 **{f"recall_{k}": recall(rw, v) for k, v in sysw.items()},
                 **{f"prefixwer_{k}": jiwer.wer(" ".join(rw), " ".join(v[: len(rw)]) or "x") for k, v in sysw.items()}})
df = pd.DataFrame(rows)
if len(df):
    lines.append(f"  {len(df)} calls, referee heard {int(df.n.sum())} words")
    lines.append(f"  {'system':34s} {'recall':>7s} {'prefix WER':>11s}")
    for k, name in (("gemini", "Gemini (portal)"), ("current", "current: Qwen3-ASR + romanizer"), ("finetuned", "Whisper-turbo fine-tuned"),
                    ("collapsed", "fine-tuned + loop collapse")):
        lines.append(f"  {name:34s} {df[f'recall_{k}'].mean():7.3f} {df[f'prefixwer_{k}'].mean():11.3f}")
    lines.append(f"  fine-tune recall above current on {(df.recall_finetuned > df.recall_current).sum()}/{len(df)} calls")
    if not a.dry:
        df.to_csv(ROOT / "out/whisper_ft_referee.csv", index=False)
verdict = ""
if len(df):
    da = res["Whisper-turbo fine-tuned"] - res["current: Qwen3-ASR + romanizer"]
    db = df.recall_finetuned.mean() - df.recall_current.mean()
    if da < 0 and db >= -0.01:
        verdict = "closer to Gemini AND at least as faithful to the audio: a genuine win."
    elif da < 0:
        verdict = "closer to Gemini BUT less faithful to the audio: it is learning Gemini's habits, not the audio."
    else:
        verdict = "not closer to Gemini than the current transcripts."
    lines.append("")
    lines.append(f"Verdict: {verdict} (WER change {da:+.1%}, referee recall change {db:+.3f})")
txt = chr(10).join(lines)
print(txt)
if a.dry:
    raise SystemExit(0)
(ROOT / "out/whisper_ft_eval.txt").write_text(txt + chr(10), encoding="utf-8")
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + f"  Whisper fine-tune scored on {len(common)} held-out calls: "
             + ", ".join(f"{k} {v:.1%}" for k, v in res.items()) + " words differ from Gemini. " + verdict + chr(10))
