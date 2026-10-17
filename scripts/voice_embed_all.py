"""Compute (and cache) voice fingerprints for every call whose audio is on disk and whose segments we hold.

    python scripts/voice_embed_all.py                 # all audio folders
    python scripts/voice_embed_all.py --dirs data/otr/recordings_pool
Log: out/voice_embed_all.log (progress every 100 calls).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.voices import CACHE, embed_call  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="0/1", help="i/n: this worker takes every n-th call starting at i")
ap.add_argument("--dirs", nargs="*", default=["data/otr/recordings_test", "data/otr/recordings_pool",
                                              "data/otr/recordings_other"])
a = ap.parse_args()
OURS = ["data/otr/asr_test_tx.jsonl", "data/otr/asr_pool_tx.jsonl", "data/otr/asr_other_tx.jsonl",
        "data/otr/asr_other2_tx.jsonl"]
LOG = ROOT / "out/voice_embed_all.log"


def log(m):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%H:%M:%S ") + m + chr(10))
    print(m, flush=True)


segs = {}
for p in OURS:
    path = ROOT / p
    if path.exists():
        for l in path.read_text(encoding="utf-8").split(chr(10)):
            if l.strip():
                r = json.loads(l)
                segs[r["file"].replace(".wav", "")] = [s for s in (r.get("segments") or []) if isinstance(s, dict)
                                                       and (s.get("text") or "").strip()]
todo = []
for d in a.dirs:
    for w in sorted((ROOT / d).glob("*.wav")) if (ROOT / d).exists() else []:
        if w.stem in segs and segs[w.stem] and not (CACHE / f"{w.stem}.npy").exists():
            todo.append(w)
si, sn = (int(x) for x in a.shard.split("/"))
todo = todo[si::sn]
LOG = ROOT / f"out/voice_embed_all_{si}of{sn}.log" if sn > 1 else LOG
log(f"calls to embed: {len(todo)}")
t0 = time.time()
for k, w in enumerate(todo, 1):
    try:
        embed_call(w, segs[w.stem], w.stem)
    except Exception as e:  # noqa: BLE001
        log(f"  {w.stem}: {type(e).__name__} {str(e)[:100]}")
    if k % 100 == 0 or k == len(todo):
        log(f"embedded {k}/{len(todo)}  ({time.time() - t0:.0f}s)")
