"""Stage 'llm' (starts during 'whisper'): our production categorizer - Qwen3-4B on llama-server, classify_mode
knn_hybrid, 6 nearest labelled calls as examples - on each chunk of fine-tuned-Whisper transcripts as soon as it
is transcribed. Per chunk: the transcripts' bge-m3 embeddings in one GPU batch (cached, so the categorizer never
embeds one by one), then CALLAI_LLM_PARALLEL requests at a time to the server's slots. Resumable per chunk.
At the end: <out>\\otr_results.csv + .xlsx (one row per call, calls without speech or with errors included).
    python box\\categorize.py --work C:\\otr\\work --out C:\\otr\\out [--chunk 300]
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
os.chdir(CODE)                                     # product files and the retrieval spec are relative to the code dir
from callai import Pipeline, PipelineConfig  # noqa: E402
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--calls", help="calls.csv: rows for every call in the final table, even without a transcript")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--chunk", type=int, default=300)
ap.add_argument("--retrieval", default=os.environ.get("OTR_RETRIEVAL", ""))
a = ap.parse_args()

work, out = Path(a.work), Path(a.out)
llm_dir = work / "llm"
llm_dir.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
WH = work / "whisper.jsonl"
pipe = Pipeline(PipelineConfig(product="otr", asr="whisper", llm="llama", classify_mode="knn_hybrid",
                               retrieval=a.retrieval, answer=False))
enc = ExamplePool.__new__(ExamplePool)             # only its cached encoder: fills out\emb_cache\rows on the GPU
enc._model_name, enc._model = "BAAI/bge-m3", None


def transcripts() -> list[dict]:
    rows, seen = [], set()
    if WH.exists():
        for line in WH.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001 - half-written last line
                continue
            if r["file"] not in seen:
                seen.add(r["file"])
                rows.append(r)
    return rows


def run_chunk(i: int, rows: list[dict]) -> None:
    cdir = llm_dir / f"chunk_{i:03d}"
    if (cdir / "results.csv").exists():
        return
    talk = [r for r in rows if not r.get("error") and len((r.get("dialogue") or "").split()) > 3]
    cdir.mkdir(parents=True, exist_ok=True)
    if talk:
        t0 = time.time()
        enc._cached_encode([r["dialogue"] for r in talk])
        t1 = time.time()
        with (cdir / "transcripts.jsonl").open("w", encoding="utf-8") as f:
            for r in talk:
                f.write(json.dumps({"file": r["file"], "duration_s": r.get("duration_s", 0), "words": len(r["dialogue"].split()),
                                    "dialogue": r["dialogue"], "asr_backend": "whisper"}, ensure_ascii=False) + "\n")
        pipe.run_many([r["file"] for r in talk], out_dir=cdir)
        print(f"[llm] chunk {i}: {len(talk)} calls, embeddings {t1 - t0:.0f} s, categories {time.time() - t1:.0f} s "
              f"({(time.time() - t1) / len(talk):.2f} s/call)", flush=True)
    else:
        (cdir / "results.csv").write_text("file\n", encoding="utf-8")


i = 0
while True:
    rows = transcripts()
    finished = (work / "whisper.done").exists()
    if len(rows) >= (i + 1) * a.chunk or (finished and len(rows) > i * a.chunk):
        run_chunk(i, rows[i * a.chunk:(i + 1) * a.chunk])
        i += 1
        continue
    if finished:
        break
    time.sleep(20)

# one table: every call in calls.csv, our transcript + category/sub-category, or why it has none
res = {}
for f in sorted(llm_dir.glob("chunk_*/results.csv")):
    for r in csv.DictReader(f.open(encoding="utf-8")):
        if r.get("file"):
            res[r["file"]] = r
tx = {r["file"]: r for r in transcripts()}
ids = [r["file"] for r in csv.DictReader(Path(a.calls).open(encoding="utf-8"))] if a.calls else list(tx)
if a.limit:
    ids = ids[:a.limit]
cols = ["file", "duration_s", "words", "category", "sub_category", "category_id", "sub_category_id", "confidence",
        "needs_review", "knn_label", "knn_unanimous", "summary", "status", "transcript"]
table = []
for f in ids:
    r, t = res.get(f, {}), tx.get(f, {})
    status = ("ok" if r.get("sub_issue") else "llm failed" if t and len((t.get("dialogue") or "").split()) > 3 and not t.get("error")
              else "no speech" if t and not t.get("error") else f"transcription error: {t.get('error')}" if t else "not transcribed")
    table.append({"file": f, "duration_s": t.get("duration_s", ""), "words": len((t.get("dialogue") or "").split()),
                  "category": r.get("issue_name", ""), "sub_category": r.get("sub_issue_name", ""),
                  "category_id": r.get("issue", ""), "sub_category_id": r.get("sub_issue", ""),
                  "confidence": r.get("confidence", ""), "needs_review": r.get("needs_review", ""),
                  "knn_label": r.get("knn_label", ""), "knn_unanimous": r.get("knn_unanimous", ""),
                  "summary": r.get("summary", ""), "status": status, "transcript": t.get("dialogue", "")})
with (out / "otr_results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(table)
try:
    import pandas as pd
    pd.DataFrame(table, columns=cols).to_excel(out / "otr_results.xlsx", index=False)
except Exception as e:  # noqa: BLE001 - the csv is the deliverable; the xlsx is a convenience
    print(f"xlsx not written: {e!r}", flush=True)
from collections import Counter  # noqa: E402
print("[llm] done:", dict(Counter(r["status"].split(":")[0] for r in table)), "->", out / "otr_results.csv", flush=True)
