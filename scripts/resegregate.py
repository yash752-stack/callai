"""Re-run only the LLM stage on transcripts from an earlier run (no audio, no ASR).

    python scripts/resegregate.py data/transcripts/connectview.jsonl --product connectview --out out/local9
    python scripts/resegregate.py ... --gold data/labels/connectview_gold.csv   # then score it

The transcripts file is what run_many writes as transcripts.jsonl. Use it every time the
taxonomy or the prompt changes: the ASR minutes are paid once.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from callai import Pipeline, PipelineConfig  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("transcripts")
    ap.add_argument("--product", default="connectview")
    ap.add_argument("--llm", default="llama", choices=["llama", "openai", "hf"])
    ap.add_argument("--out", default="out/resegregate")
    ap.add_argument("--gold", help="labels csv; runs scripts/eval.py afterwards")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["single", "reason", "two_stage", "rerank", "knn_hybrid", "ft"], help="override the product's classify_mode")
    ap.add_argument("--llm-model", help="llama.cpp server model name (informational) or hf model id")
    ap.add_argument("--examples", help="few-shot examples yaml (excerpt, sub_issue, why)")
    ap.add_argument("--votes", type=int, default=1, help="self-consistency samples per call")
    ap.add_argument("--no-fixes", action="store_true", help="classify the raw transcript (skip asr_fixes)")
    ap.add_argument("--retrieval", help="<transcripts.jsonl>,<labels.csv>,<k>: nearest labelled calls as examples")
    ap.add_argument("--no-answer", action="store_true", help="skip the OTR answer stage (classification only)")
    ap.add_argument("--focus", type=int, default=0, help="detail only sub-categories seen among N nearest labelled calls (needs --retrieval)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(a.transcripts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    backend = rows[0].get("asr_backend", "whisper")
    with (out / "transcripts.jsonl").open("w", encoding="utf-8") as f:  # run_many reuses these and never loads ASR
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} transcripts ({backend}) -> {out}")
    pipe = Pipeline(PipelineConfig(product=a.product, asr=backend, llm=a.llm, classify_mode=a.mode,
                                   examples=a.examples, votes=a.votes, asr_fixes="" if a.no_fixes else None,
                                   retrieval=a.retrieval, focus=a.focus, answer=False if a.no_answer else None))
    res = pipe.run_many([r.get("path", r["file"]) for r in rows], out_dir=out)
    print("\nsub_issue counts:")
    for k, v in Counter((r.get("segregation") or {}).get("sub_issue", "?") for r in res).most_common():
        print(f"  {v:5d}  {k}")
    print("needs review:", sum(1 for r in res if (r.get("segregation") or {}).get("needs_review")), "/", len(res))
    if a.gold:
        subprocess.run([sys.executable, str(Path(__file__).parent / "eval.py"), str(out / "results.csv"), a.gold], check=False)
