"""Transcribe the same recordings with several ASR set-ups and print them side by side.

    python scripts/asr_bench.py data/live/test01.wav data/recordings/0058*.wav \
        --asr whisper:large-v3-turbo --asr whisper:large-v3 --asr qwen:Qwen/Qwen3-ASR-1.7B \
        --asr whisper:models/hinglish-swift-ct2

Each --asr is <backend>:<model>; whisper models are faster-whisper names or a CTranslate2
folder. Timings are wall-clock per file on this machine. Judge the text by ear.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from callai import asr as ASR, audio as A, dialogue as D  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--asr", action="append", required=True, help="backend:model, repeatable")
    ap.add_argument("--out", default="out/asr_bench.json")
    ap.add_argument("--language", default=None, help="override language for whisper backends (e.g. hi, en, or auto)")
    a = ap.parse_args()

    auds = {f: A.load(f) for f in a.files}
    res: dict[str, dict[str, dict]] = {}
    for spec in a.asr:
        kind, _, model = spec.partition(":")
        kw = {"model": model} if model else {}
        if kind == "whisper" and a.language:
            kw["language"] = None if a.language == "auto" else a.language
        t0 = time.time()
        try:
            m = ASR.make_asr(kind, **kw)
        except Exception as e:
            print(f"[{spec}] failed to load: {e}")
            continue
        print(f"[{spec}] loaded in {time.time() - t0:.0f}s", flush=True)
        for f, aud in auds.items():
            r = m.transcribe(aud)
            res.setdefault(f, {})[spec] = {"dialogue": D.build(r), "seconds": round(r.seconds, 1),
                                          "words": D.word_count(r), "duration": round(aud.duration, 1)}
            print(f"  {Path(f).name[:20]:20s} {r.seconds:6.1f}s for {aud.duration:5.1f}s audio, {D.word_count(r)} words", flush=True)
        del m
        gc.collect()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for f, by in res.items():
        print("=" * 100)
        print(Path(f).name, "·", next(iter(by.values()))["duration"], "s")
        for spec, r in by.items():
            print(f"--- {spec}  ({r['seconds']}s, {r['words']} words)")
            print(r["dialogue"])
