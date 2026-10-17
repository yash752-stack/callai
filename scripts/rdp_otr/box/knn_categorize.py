"""Categories on the GPU box without an LLM (the cheap path): bge-m3 embeddings of every transcript, computed on the GPU
alongside the transcription as transcripts appear (cached per transcript), and the distance-weighted vote of the 3
nearest calls from the pool carrying GEMINI's labels - on 300 held-out calls this matched Gemini as well as our 4B
did (category 80.7% vs 80.3%, sub-category 38.3% both) at a few minutes of GPU instead of hours.
The results table is REWRITTEN AFTER EVERY PASS for all calls transcribed so far (atomic replace), so a box that
shuts down at any moment leaves complete, up-to-date results behind (run_fast.ps1 uploads them every 2 min).
    python box\\knn_categorize.py --work C:\\otr\\work --out C:\\otr\\out --calls C:\\otr\\calls.csv
-> <out>\\otr_results.csv (+ .xlsx at the end): one row per call in calls.csv; status ok / no speech / pending / errors.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
os.chdir(CODE)
from callai.retrieve import ExamplePool  # noqa: E402
from callai.taxonomy import Taxonomy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--calls", required=True)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--pool", default="data/otr/pool_transcripts.jsonl,data/otr/pool_labels.csv")
a = ap.parse_args()

work, out = Path(a.work), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
WH = work / "whisper.jsonl"
tax = Taxonomy.load(CODE / "products/otr/taxonomy.yaml")
tr, lb = a.pool.split(",")
pool = ExamplePool.build(tr, lb)                         # pool embeddings ship in the bundle cache: no model load
ids = [r["file"] for r in csv.DictReader(Path(a.calls).open(encoding="utf-8"))]
COLS = ["file", "duration_s", "words", "category", "sub_category", "category_id", "sub_category_id", "confidence",
        "needs_review", "knn_label", "knn_unanimous", "summary", "status", "transcript"]


def transcripts() -> dict:
    rows = {}
    if WH.exists():
        for line in WH.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001 - half-written last line
                continue
            rows.setdefault(r["file"], r)
    return rows


def speech(r: dict) -> bool:
    return not r.get("error") and len((r.get("dialogue") or "").split()) > 3


vecs: dict = {}
labels: dict = {}


def write_table(tx: dict, final: bool) -> dict:
    table = []
    for f in ids:
        t = tx.get(f)
        row = dict.fromkeys(COLS, "")
        row.update(file=f, duration_s=(t or {}).get("duration_s", ""), words=len(((t or {}).get("dialogue") or "").split()),
                   transcript=(t or {}).get("dialogue", ""))
        if f in labels:
            row.update(labels[f], status="ok")
        elif t is None:
            row["status"] = "not transcribed" if final else "pending"
        elif t.get("error"):
            row["status"] = f"transcription error: {t.get('error')}"
        else:
            row["status"] = "no speech"
        table.append(row)
    tmp = out / "otr_results.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(table)
    os.replace(tmp, out / "otr_results.csv")             # atomic: an upload never sees a half-written file
    if final:
        try:
            import pandas as pd
            pd.DataFrame(table, columns=COLS).to_excel(out / "otr_results.tmp.xlsx", index=False)
            os.replace(out / "otr_results.tmp.xlsx", out / "otr_results.xlsx")
        except Exception as e:  # noqa: BLE001 - the csv is the deliverable
            print(f"xlsx not written: {e!r}", flush=True)
    from collections import Counter
    return dict(Counter(r["status"].split(":")[0] for r in table))


t0 = time.time()
while True:
    finished = (work / "whisper.done").exists()          # read BEFORE the transcripts: nothing can be missed
    tx = transcripts()
    new = [f for f, r in tx.items() if f not in vecs and speech(r)]
    for i in range(0, len(new), 256):                    # embed on the GPU (cached per transcript)
        chunk = new[i:i + 256]
        for f, v in zip(chunk, pool._cached_encode([tx[f]["dialogue"] for f in chunk])):
            vecs[f] = v
    for f in new:                                         # the vote: milliseconds per call
        r = pool.knn(tx[f]["dialogue"], a.k, vec=vecs[f])
        sub = r["label"]
        iss = tax.by_sub[sub][0].id if sub in tax.by_sub else ""
        cat_name, sub_name = tax.names(iss, sub) if iss else ("", sub)
        labels[f] = dict(category=cat_name, sub_category=sub_name, category_id=iss, sub_category_id=sub,
                         confidence=round(r["sim"], 3), needs_review=not r["unanimous"], knn_label=sub,
                         knn_unanimous=r["unanimous"])
    if new or finished:
        counts = write_table(tx, final=finished)
        print(f"[knn] {len(labels)} calls categorized, {(time.time() - t0) / 60:.1f} min | {counts}", flush=True)
    if finished:
        break
    time.sleep(60)
print(f"[knn] done -> {out / 'otr_results.csv'}", flush=True)
