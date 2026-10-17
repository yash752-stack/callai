"""Fill the per-transcript embedding cache once: migrate the old whole-list caches, then embed
every transcript we have (pools, tests, unlabelled, ConnectView).  python scripts/warm_embeddings.py"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402

CACHE = ROOT / "out/emb_cache"
ROWS = CACHE / "rows"
ROWS.mkdir(parents=True, exist_ok=True)


def read_jsonl(p):
    return {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in Path(p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


def build_texts(transcripts, labels, confident_only=True, n=None):
    rows = read_jsonl(transcripts)
    g = pd.read_csv(labels, dtype=str).fillna("")
    if n:
        g = g.iloc[:n]
    if confident_only:
        g = g[g.confidence != "low"]
    return [rows.get(r.file, "") for _, r in g.iterrows() if len(rows.get(r.file, "").split()) > 3]


# 1. migrate: whole-list caches whose text list we can reconstruct
migrated = 0
cands = [("data/otr/pool_transcripts.jsonl", "data/otr/pool_labels.csv", None), ("data/otr/pool_transcripts.jsonl", "data/otr/pool_human_labels.csv", None),
         ("data/otr/pool_full_transcripts.jsonl", "data/otr/pool_full_labels.csv", 6857), ("data/otr/pool_full_transcripts.jsonl", "data/otr/pool_full_labels.csv", None),
         ("data/transcripts/connectview.jsonl", "data/labels/connectview_gold.csv", None), ("data/otr/pool_transcripts.jsonl", "data/otr/pool_human_labels_200.csv", None)]
for tr, lb, n in cands:
    if not (ROOT / tr).exists() or not (ROOT / lb).exists():
        continue
    texts = build_texts(ROOT / tr, ROOT / lb, True, n)
    key = hashlib.sha1((chr(10).join(texts) + "1024").encode("utf-8")).hexdigest()[:16]
    f = CACHE / f"{key}.npy"
    if f.exists():
        emb = np.load(f)
        if len(emb) == len(texts):
            for t, v in zip(texts, emb):
                out = ROWS / f"{ExamplePool._row_key(t)}.npy"
                if not out.exists():
                    np.save(out, np.asarray(v, dtype=np.float32))
                    migrated += 1
            print(f"migrated {len(texts)} rows from {f.name} ({lb}, n={n})", flush=True)
print("migrated rows:", migrated, "| cache rows now:", len(list(ROWS.glob('*.npy'))), flush=True)

# 2. embed everything else
texts = []
for p in ["data/otr/pool_full_transcripts.jsonl", "data/otr/pool_transcripts.jsonl", "data/otr/test_transcripts.jsonl", "data/otr/test100_transcripts.jsonl",
          "data/otr/unlabelled_transcripts.jsonl", "data/transcripts/connectview.jsonl", "out/heldout/transcripts.jsonl"]:
    if (ROOT / p).exists():
        texts += [t for t in read_jsonl(ROOT / p).values() if len(t.split()) > 3]
uniq = list(dict.fromkeys(texts))
todo = [t for t in uniq if not (ROWS / f"{ExamplePool._row_key(t)}.npy").exists()]
print(f"{len(uniq)} unique transcripts, {len(todo)} still to embed", flush=True)
t0 = time.time()
pool = ExamplePool.__new__(ExamplePool)
from sentence_transformers import SentenceTransformer  # noqa: E402

pool.model = SentenceTransformer("BAAI/bge-m3")
for i in range(0, len(todo), 200):
    pool._cached_encode(todo[i:i + 200])
    print(f"  {min(i + 200, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
print("done; cache rows:", len(list(ROWS.glob('*.npy'))), flush=True)
