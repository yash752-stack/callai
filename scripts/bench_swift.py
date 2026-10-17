"""Does a Hinglish Whisper (Oriserve Whisper-Hindi2Hinglish-Swift, CT2 at models/hinglish-swift-ct2) get closer
to the portal's Gemini text than our Qwen3-ASR + romanizer? Literal WER on the first N held-out test calls.

    python scripts/bench_swift.py --n 30
"""
import argparse
import json
import sys
import time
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

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--model", default=str(ROOT / "models/hinglish-swift-ct2"))
ap.add_argument("--lang", default="en")
a = ap.parse_args()


def read(p):
    return {json.loads(l)["file"].replace(".wav", ""): json.loads(l)["dialogue"]
            for l in (ROOT / p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


portal, ours = read("data/otr/test_transcripts.jsonl"), read("data/otr/asr_test_tx.jsonl")
wavs = sorted(p for p in (ROOT / "data/otr/recordings_test").glob("*.wav") if p.stem in portal and p.stem in ours)[: a.n]
from faster_whisper import WhisperModel  # noqa: E402

m = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=12)
R = Romanizer.load()
rows, t0 = [], time.time()
for w in wavs:
    segs, info = m.transcribe(str(w), language=a.lang, task="transcribe", vad_filter=True, beam_size=5)
    hyp = " ".join(s.text for s in segs)
    ref = ac.norm(portal[w.stem])
    rows.append((w.stem, jiwer.wer(ref, ac.norm(hyp)), jiwer.wer(ref, ac.norm(R.text(ours[w.stem]))), hyp[:160]))
    print(f"{len(rows)}/{len(wavs)} swift {rows[-1][1]:.3f} ours {rows[-1][2]:.3f}  {time.time() - t0:.0f}s", flush=True)
sw, ou = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
out = [f"calls {len(rows)} | literal WER vs portal: swift mean {sw.mean():.3f} | ours (Qwen3-ASR + romanizer) mean {ou.mean():.3f}",
       f"swift better on {(sw < ou).sum()} of {len(rows)}", "samples:"] + [f"  {r[0]}: {r[3]}" for r in rows[:5]]
print(chr(10).join(out))
(ROOT / "out/bench_swift.txt").write_text(chr(10).join(out), encoding="utf-8")
