"""Run the pipeline over a folder of recordings.

    python scripts/run_batch.py data/recordings --product connectview --out data/out --limit 50
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from callai import Pipeline, PipelineConfig  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--product", default="connectview", help="folder name under products/")
    ap.add_argument("--asr", default="qwen", choices=["qwen", "route", "indic", "whisper"])
    ap.add_argument("--llm", default="llama", choices=["llama", "openai", "hf"])
    ap.add_argument("--out", default="data/out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--asr-only", action="store_true")
    a = ap.parse_args()

    paths = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a"))
    if a.limit:
        paths = paths[: a.limit]
    print(f"{len(paths)} recordings")
    pipe = Pipeline(PipelineConfig(product=a.product, asr=a.asr, llm=a.llm))
    rows = pipe.run_many(paths, out_dir=a.out, asr_only=a.asr_only)
    if not a.asr_only:
        c = Counter((r.get("segregation") or {}).get("sub_issue", "?") for r in rows)
        print("\nsub_issue counts:")
        for k, v in c.most_common():
            print(f"  {v:5d}  {k}")
        rev = sum(1 for r in rows if (r.get("segregation") or {}).get("needs_review"))
        print(f"\nneeds review: {rev}/{len(rows)}")
