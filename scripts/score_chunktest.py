"""Score the Kaggle chunking test (gentle vs whole-call Qwen3-ASR) against the portal's Gemini transcripts on the
same held-out test calls, next to our current transcripts (default Silero chunking). Same scorer as
export_hinglish.py: romanize, ac.norm (no speaker tags, punctuation, fillers), literal word error rate per call.

    python scripts/score_chunktest.py
Writes data/otr/asr_test_{gentle,whole}_tx.jsonl and out/chunktest_eval.txt; appends a line to out/progress.log.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.romanize import Romanizer  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv


def jl(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").split(chr(10)):
        if line.strip():
            r = json.loads(line)
            out[str(r["file"]).replace(".wav", "")] = r
    return out


R = Romanizer.load()
portal = {k: v["dialogue"] for k, v in jl(ROOT / "data/otr/test_transcripts.jsonl").items()}
variants = {"current (default chunks)": jl(ROOT / "data/otr/asr_test_tx.jsonl")}
for mode in ("gentle", "whole"):
    rows = jl(ROOT / f"out/kaggle_chunktest/asr/{mode}/transcripts.jsonl")
    with (ROOT / f"data/otr/asr_test_{mode}_tx.jsonl").open("w", encoding="utf-8") as fh:
        for f, r in rows.items():
            r = {k: v for k, v in r.items() if k != "path"}
            r["file"] = f
            fh.write(json.dumps(r, ensure_ascii=False) + chr(10))
    variants[f"{mode} chunks" if mode == "gentle" else "whole call"] = rows
common = sorted(set.intersection(*(set(v) for v in variants.values())) & set(portal))
common = [f for f in common if all(not variants[k][f].get("error") for k in variants)]
lines = [f"Chunking test: {len(common)} held-out calls with all three transcripts and a Gemini reference.", ""]
lines.append(f"{'variant':26s} {'WER':>6s} {'subst':>6s} {'missed':>7s} {'extra':>6s} {'segments/call':>14s} {'ASR s/call':>11s}")
res = {}
for name, rows in variants.items():
    w, S, D, I, N, nseg, secs = [], 0, 0, 0, 0, [], []
    for f in common:
        r = rows[f]
        ref, hyp = ac.norm(portal[f]), ac.norm(R.text(r.get("dialogue", "")))
        if not ref.split():
            continue
        o = jiwer.process_words(ref, hyp if hyp.split() else "x")
        w.append(o.wer)
        S += o.substitutions
        D += o.deletions
        I += o.insertions
        N += len(ref.split())
        nseg.append(len(r.get("segments") or []))
        secs.append(float(r.get("asr_seconds") or 0))
    res[name] = np.mean(w)
    lines.append(f"{name:26s} {np.mean(w):6.1%} {S / N:6.1%} {D / N:7.1%} {I / N:6.1%} {np.median(nseg):14.0f} {np.mean(secs):11.1f}")
lines.append("")
lines.append("WER = mean per-call literal word error rate vs Gemini after romanization (lower is better); subst/missed/extra "
             "are shares of Gemini's words. ASR s/call: current = earlier Kaggle run, gentle/whole = this run (one T4 each).")
txt = chr(10).join(lines)
(ROOT / "out/chunktest_eval.txt").write_text(txt + chr(10), encoding="utf-8")
print(txt)
best = min(res, key=res.get)
with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
    fh.write(datetime.now().strftime("%d %b %H:%M") + "  Chunking test scored on " + str(len(common)) + " held-out calls: "
             + ", ".join(f"{k} {v:.1%}" for k, v in res.items()) + f" words differ from Gemini (best: {best})." + chr(10))
