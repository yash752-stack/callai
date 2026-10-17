"""One command for a live test: listen to the call, then show the transcript and the label.

    python scripts/live_call.py                     # record until Enter, then process and print
    python scripts/live_call.py --name centre_042 --product otr
    python scripts/live_call.py --silence 20        # also stop by itself after 20 s of silence

If serve.py is running on :8090 the recording is sent there (models already loaded);
otherwise the pipeline runs in this process (needs only the LLM server on :8080).
Recordings go to data/live/, not the watched inbox, so nothing is processed twice.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")      # models are cached; never wait on the network
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse
import json
import sys
import time
from pathlib import Path

try:                                    # transcripts are Devanagari; the Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # console is cp1252
except Exception:                       # noqa: BLE001
    pass
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from record_call import record  # noqa: E402

SERVE = "http://127.0.0.1:8090"


def via_service(path: Path) -> dict | None:
    import httpx

    try:
        httpx.get(f"{SERVE}/health", timeout=2).raise_for_status()
    except Exception:
        return None
    with path.open("rb") as f:
        r = httpx.post(f"{SERVE}/calls", files={"file": (path.name, f, "audio/wav")}, timeout=60)
    r.raise_for_status()
    cid = r.json()["id"]
    print(f"sent to {SERVE} as {cid}, waiting", end="", flush=True)
    while True:
        time.sleep(3)
        row = httpx.get(f"{SERVE}/calls/{cid}", timeout=10).json()
        if row["status"] in ("done", "error"):
            print()
            return row
        print(".", end="", flush=True)


# the configuration that scored best on the 300 held-out calls: 0.900 category, 0.797 group, 0.545 exact
OTR_RECIPE = dict(classify_mode="knn_hybrid",
                  retrieval="data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6")


def in_process(path: Path, product: str, mode: str | None = None, retrieval: str | None = None,
               no_answer: bool = False) -> dict:
    from callai import Pipeline, PipelineConfig

    cfg = dict(OTR_RECIPE) if product == "otr" else {}
    if mode:
        cfg["classify_mode"] = mode
    if retrieval:
        cfg["retrieval"] = retrieval
    if no_answer:
        cfg["answer"] = False
    print(f"processing {path.name} with the {product} tree"
          + (f", mode {cfg.get('classify_mode')}" if cfg.get("classify_mode") else "")
          + " (loading the speech model, ~20 s)...", flush=True)
    pipe = Pipeline(PipelineConfig(product=product, **cfg))
    return pipe.run_one(path, out_dir="data/live/audio")


def show(row: dict) -> None:
    bar = "-" * 78
    print(f"\n{bar}\nTRANSCRIPT  ({row.get('duration_s')} s | {row.get('words')} words | A = this laptop, B = other party)\n{bar}")
    print(row.get("dialogue") or "(no speech recognised)")
    s = row.get("segregation") or {}
    print(f"\n{bar}\nRESULT\n{bar}")
    if row.get("error"):
        print("error:", row["error"])
    print(f"category     : {s.get('issue_name')}  ({s.get('issue')})")
    print(f"sub-category : {s.get('sub_issue_name')}  ({s.get('sub_issue')})")
    print(f"confidence   : {s.get('confidence')}   needs review: {s.get('needs_review')}")
    print(f"summary      : {s.get('summary')}")
    print(f"evidence     : {s.get('evidence')}")
    if s.get("note"):
        print(f"note         : {s['note']}")
    resp = row.get("response") or {}
    if resp.get("text"):
        print(f"\nANSWER (OTR)\n{bar}\n{resp['text']}")
    print(bar)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--product", default="connectview", help="used only when serve.py is not running")
    ap.add_argument("--mode", help="override the classification mode (otr defaults to the best-scoring knn_hybrid)")
    ap.add_argument("--retrieval", help="override <transcripts.jsonl>,<labels.csv>,<k> for the retrieved examples")
    ap.add_argument("--max-seconds", type=float, default=3600)
    ap.add_argument("--silence", type=float, default=0, help="stop by itself after this many seconds of silence")
    ap.add_argument("--no-answer", action="store_true",
                    help="classify only, no suggested reply (products/otr/playbooks.yaml is still ConnectView content)")
    ap.add_argument("--hinglish", action="store_true",
                    help="romanise the transcript for display (the LLM rewords some lines)")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--wav", help="skip recording: process this existing recording (in this process, with --product)")
    ap.add_argument("--last", action="store_true",
                    help="skip recording: process the newest .wav in data/live (what record_call.py just wrote)")
    a = ap.parse_args()
    if a.last and not a.wav:
        wavs = sorted(Path("data/live").glob("*.wav"), key=lambda f: f.stat().st_mtime)
        if not wavs:
            raise SystemExit("no recordings in data/live - record one first with scripts/record_call.py")
        a.wav = str(wavs[-1])
        print(f"processing the newest recording: {wavs[-1].name}", flush=True)
    if a.wav:
        wav = Path(a.wav)
        row = in_process(wav, a.product, a.mode, a.retrieval, a.no_answer)
    else:
        wav = record("data/live", a.name, a.max_seconds, not a.no_wait, a.silence)
        row = via_service(wav) or in_process(wav, a.product, a.mode, a.retrieval, a.no_answer)
    if a.hinglish:
        from callai.hinglish import to_hinglish
        show({**row, "dialogue": to_hinglish(row.get("dialogue") or "")})
    else:
        show(row)
    Path("data/live").mkdir(exist_ok=True)
    with (Path("data/live") / "live_results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({k: v for k, v in row.items() if k not in ("segments", "channels")}, ensure_ascii=False) + "\n")
