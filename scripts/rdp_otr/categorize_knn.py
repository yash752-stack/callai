"""Categories for the GPU box's transcripts, on the laptop, no LLM: the 3 nearest labelled calls (bge-m3 embeddings,
distance-weighted vote) from the pool carrying GEMINI's labels - on 300 held-out calls this matched Gemini as well as
the 4B did (category 80.7% vs 80.3%, sub-category 38.3% both).
    python scripts/rdp_otr/categorize_knn.py [--whisper out/rdp_otr/whisper.jsonl] [--calls out/rdp_otr/otr/calls.csv]
-> out/rdp_otr/otr_results.csv + .xlsx (same columns as the box output; merge_results.py joins it with the report).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402
from callai.taxonomy import Taxonomy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--whisper", default=str(ROOT / "out/rdp_otr/whisper.jsonl"))
ap.add_argument("--calls", default=str(ROOT / "out/rdp_otr/otr/calls.csv"))
ap.add_argument("--out", default=str(ROOT / "out/rdp_otr/otr_results.csv"))
ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()

tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
pool = ExamplePool.build(ROOT / "data/otr/pool_transcripts.jsonl", ROOT / "data/otr/pool_labels.csv")
tx: dict[str, dict] = {}
for line in Path(a.whisper).read_text(encoding="utf-8").splitlines():
    try:
        r = json.loads(line)
    except Exception:  # noqa: BLE001 - a half-written last line
        continue
    tx.setdefault(r["file"], r)
ids = [r["file"] for r in csv.DictReader(Path(a.calls).open(encoding="utf-8"))] if Path(a.calls).exists() else list(tx)
talk = [f for f in ids if f in tx and not tx[f].get("error") and len((tx[f].get("dialogue") or "").split()) > 3]
print(f"{len(ids)} calls, {len(tx)} transcribed, {len(talk)} with speech: embedding (cached per transcript)...", flush=True)
t0 = time.time()
for i in range(0, len(talk), 200):                       # in slices so progress shows and a stop loses little
    pool._cached_encode([tx[f]["dialogue"] for f in talk[i:i + 200]])
    print(f"  {min(i + 200, len(talk))}/{len(talk)} embedded, {(time.time() - t0) / 60:.1f} min", flush=True)

rows = []
for f in ids:
    t = tx.get(f)
    row = {"file": f, "duration_s": (t or {}).get("duration_s", ""), "words": len(((t or {}).get("dialogue") or "").split()),
           "category": "", "sub_category": "", "category_id": "", "sub_category_id": "", "confidence": "",
           "needs_review": "", "knn_label": "", "knn_unanimous": "", "summary": "", "status": "", "transcript": (t or {}).get("dialogue", "")}
    if f in talk:
        r = pool.knn(t["dialogue"], a.k)
        sub = r["label"]
        iss = tax.by_sub[sub][0].id if sub in tax.by_sub else ""
        cat_name, sub_name = tax.names(iss, sub) if iss else ("", sub)
        row.update(category=cat_name, sub_category=sub_name, category_id=iss, sub_category_id=sub,
                   confidence=round(r["sim"], 3), needs_review=not r["unanimous"], knn_label=sub,
                   knn_unanimous=r["unanimous"], status="ok")
    else:
        row["status"] = ("not transcribed" if t is None else f"transcription error: {t.get('error')}" if t.get("error")
                         else "no speech")
    rows.append(row)
out = Path(a.out)
with out.open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
pd.DataFrame(rows).to_excel(out.with_suffix(".xlsx"), index=False)
from collections import Counter  # noqa: E402
print("status:", dict(Counter(r["status"].split(":")[0] for r in rows)), "->", out, flush=True)
print("top categories:", Counter(r["category"] for r in rows if r["status"] == "ok").most_common(5), flush=True)
