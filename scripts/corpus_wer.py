"""Word error against the portal's Gemini text across every call we hold both for.

Scores the rented-GPU fine-tune output (loops collapsed, as served) against the portal transcripts,
and the previous Qwen+romanizer transcripts as the control, on the same call set.

    python scripts/corpus_wer.py
"""
import json
import sys
from importlib import util as _u
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_argv, sys.argv = sys.argv, [sys.argv[0], "--agreement"]
src = (ROOT / "scripts/asr_compare.py").read_text(encoding="utf-8")
ac = _u.module_from_spec(_u.spec_from_file_location("ac", ROOT / "scripts/asr_compare.py"))
exec(compile(src[: src.index("common = ")], "asr_compare", "exec"), ac.__dict__)
sys.argv = _argv
from callai.loops import collapse_loops  # noqa: E402
from callai.romanize import Romanizer  # noqa: E402

R = Romanizer.load()
jl = lambda p: {str(json.loads(l)["file"]).replace(".wav", ""): json.loads(l)
                for l in (ROOT / p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}

portal = {}
for p in ("data/otr/test_transcripts.jsonl", "data/otr/pool_transcripts.jsonl", "data/otr/pool_full_transcripts.jsonl"):
    portal.update({k: v["dialogue"] for k, v in jl(p).items()})
prev = {}
for p in ("data/otr/asr_test_tx.jsonl", "data/otr/asr_pool_tx.jsonl", "data/otr/asr_other_tx.jsonl", "data/otr/asr_other2_tx.jsonl"):
    if (ROOT / p).exists():
        prev.update({k: v.get("dialogue", "") for k, v in jl(p).items()})
ft = {}
for k, v in jl(sys.argv[1] if len(sys.argv) > 1 else "data/otr/asr_all_whisperft_tx.jsonl").items():
    ft[k] = " ".join(collapse_loops(w[2]) for w in (v.get("windows") or []) if (w[2] or "").strip())

common = [f for f in portal if f in ft and portal[f].strip() and ft[f].strip()]
both = [f for f in common if f in prev and prev[f].strip()]
print(f"{len(common)} calls with a portal transcript and a fine-tuned one; {len(both)} also have the previous transcript", flush=True)


def wer(hyp_map, files):
    out = []
    for f in files:
        h = hyp_map[f]
        h = R.text(h) if __import__("re").search("[" + chr(0x900) + "-" + chr(0x97F) + "]", h) else h
        out.append(jiwer.wer(ac.norm(portal[f]), ac.norm(h)))
    return float(np.mean(out)), float(np.median(out))


m, md = wer(prev, both)
print(f"previous  (Qwen3-ASR + romanizer) : WER {m:.3f}  median {md:.3f}   on {len(both)} calls", flush=True)
m2, md2 = wer(ft, both)
print(f"fine-tuned (Whisper, loops collapsed): WER {m2:.3f}  median {md2:.3f}   on the same calls", flush=True)
m3, md3 = wer(ft, common)
print(f"fine-tuned across all {len(common)} calls: WER {m3:.3f}  median {md3:.3f}", flush=True)
print(f"improvement: {m - m2:+.3f} mean ({(m - m2) / m:.0%} relative)", flush=True)
