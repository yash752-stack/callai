"""Intake service: a call recording arrives → transcript → segregation (→ OTR answer), stored.

Two ways a call can come in, both feeding one worker so the models stay loaded:

    python serve.py --product connectview --watch data/inbox        # drop files into a folder
    curl -F file=@call.wav http://127.0.0.1:8090/calls              # or POST them

    GET /calls/<id>      one call: status, transcript, segregation
    GET /calls?limit=50  latest calls
    GET /results.csv     everything processed so far (same columns as the batch run)

Needs the LLM server up first:  scripts\\llm_server.cmd
"""

from __future__ import annotations

import argparse
import csv
import json
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from callai import Pipeline, PipelineConfig
from callai.pipeline import write_results

AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
CSV_COLS = ["file", "duration_s", "words", "issue", "sub_issue", "issue_name", "sub_issue_name", "confidence",
            "needs_review", "resolved_on_call", "summary", "evidence", "note", "response", "dialogue", "error"]


class Store:
    """Rows in memory + appended to results.jsonl; results.csv rewritten from the jsonl on request."""

    def __init__(self, out_dir: Path):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, dict] = {}
        self.order: list[str] = []
        self.lock = threading.Lock()
        jl = self.dir / "results.jsonl"
        if jl.exists():
            for line in jl.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.rows[r["id"]] = r
                self.order.append(r["id"])

    def put(self, row: dict) -> None:
        with self.lock:
            if row["id"] not in self.rows:
                self.order.append(row["id"])
            self.rows[row["id"]] = row
            if row["status"] == "done" or row["status"] == "error":
                with (self.dir / "results.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def csv_path(self) -> Path:
        with self.lock:
            done = [r for i in self.order for r in [self.rows[i]] if r["status"] in ("done", "error")]
        write_results(done, self.dir)
        return self.dir / "results.csv"


def build(product: str, asr: str, llm: str, out_dir: Path, inbox: Path) -> tuple[FastAPI, "queue.Queue[str]"]:
    pipe = Pipeline(PipelineConfig(product=product, asr=asr, llm=llm))
    store = Store(out_dir)
    q: queue.Queue[str] = queue.Queue()
    inbox.mkdir(parents=True, exist_ok=True)

    def worker():
        while True:
            cid = q.get()
            row = store.rows[cid]
            row["status"] = "running"
            t0 = time.time()
            try:
                res = pipe.run_one(row["path"], out_dir=out_dir / "audio")
                res.pop("segments", None)
                row.update(res)
                row["status"] = "done"
            except Exception as e:  # one bad file must not stop the worker
                row["status"] = "error"
                row["error"] = f"{type(e).__name__}: {e}"
            row["seconds"] = round(time.time() - t0, 1)
            store.put(row)
            q.task_done()

    threading.Thread(target=worker, daemon=True, name="callai-worker").start()

    def enqueue(path: Path, source: str) -> dict:
        cid = uuid.uuid4().hex[:12]
        row = {"id": cid, "file": path.name, "path": str(path), "source": source, "status": "queued",
               "received": time.strftime("%Y-%m-%d %H:%M:%S")}
        store.put(row)
        q.put(cid)
        return row

    app = FastAPI(title=f"callai · {product}")

    @app.post("/calls")
    async def post_call(file: UploadFile = File(...)):
        ext = Path(file.filename or "call.wav").suffix.lower()
        if ext not in AUDIO_EXT:
            raise HTTPException(415, f"unsupported audio type {ext!r}")
        dest = inbox / f"{uuid.uuid4().hex[:8]}_{Path(file.filename).name}"
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        return enqueue(dest, "upload")

    @app.get("/calls/{cid}")
    def get_call(cid: str):
        if cid not in store.rows:
            raise HTTPException(404, "no such call")
        return {k: v for k, v in store.rows[cid].items() if k != "channels"}

    @app.get("/calls")
    def list_calls(limit: int = 50):
        ids = store.order[-limit:][::-1]
        keep = ("id", "file", "status", "received", "seconds", "duration_s", "words", "error")
        out = []
        for i in ids:
            r = store.rows[i]
            s = r.get("segregation") or {}
            out.append({**{k: r.get(k) for k in keep}, **{k: s.get(k) for k in ("issue", "sub_issue", "confidence", "needs_review", "summary")}})
        return out

    @app.get("/results.csv")
    def results_csv():
        return FileResponse(store.csv_path(), media_type="text/csv", filename="results.csv")

    @app.get("/health")
    def health():
        return {"product": product, "asr": asr, "llm": llm, "queued": q.qsize(), "processed": len(store.order)}

    @app.get("/")
    def root():  # a bare URL in the browser should explain itself, not 404
        return {
            "service": f"callai intake · {product}",
            "queued": q.qsize(), "processed": len(store.order),
            "endpoints": {
                "GET  /calls?limit=50": "latest calls with their labels",
                "GET  /calls/<id>": "one call: transcript, segregation, answer",
                "POST /calls  (multipart field 'file')": "upload a recording",
                "GET  /results.csv": "everything processed so far",
                "GET  /health": "status",
                "GET  /docs": "interactive API page",
            },
        }

    app.state.enqueue = enqueue
    app.state.seen = {Path(r["path"]).name for r in store.rows.values()}
    return app, q


def watch(app: FastAPI, folder: Path, every: float = 5.0) -> None:
    """Poll a folder; every new audio file is queued once (a file is 'new' until its size stops changing)."""
    sizes: dict[str, int] = {}

    def loop():
        while True:
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() not in AUDIO_EXT or p.name in app.state.seen:
                    continue
                size = p.stat().st_size
                if sizes.get(p.name) == size and size > 0:  # finished writing
                    app.state.seen.add(p.name)
                    app.state.enqueue(p, "watch")
                sizes[p.name] = size
            time.sleep(every)

    threading.Thread(target=loop, daemon=True, name="callai-watch").start()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", default="connectview")
    ap.add_argument("--asr", default="qwen", choices=["qwen", "route", "indic", "whisper"])
    ap.add_argument("--llm", default="llama", choices=["llama", "openai", "hf"])
    ap.add_argument("--out", default="data/out/live")
    ap.add_argument("--inbox", default="data/inbox", help="where uploads are saved")
    ap.add_argument("--watch", help="also queue every new audio file that appears in this folder")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    app, _ = build(a.product, a.asr, a.llm, Path(a.out), Path(a.inbox))
    if a.watch:
        watch(app, Path(a.watch))
        print(f"watching {a.watch}")
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="info")
