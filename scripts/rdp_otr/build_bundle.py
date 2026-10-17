"""Build the GPU-box bundle for the OTR call batch: out/rdp_otr/otr/ (unpacks to C:\\otr) and out/rdp_otr/otr_bundle.tar.
    python scripts/rdp_otr/build_bundle.py --report <call-report.xlsx>
Contents: run_all.ps1 + box/ scripts, calls.csv (file,url,duration_s from the report), code/ (callai package, OTR
product files, the labelled retrieval pools + their cached bge-m3 embeddings), models/whisper_otr_ft (our fine-tuned
Whisper; the Qwen3-4B file and bge-m3 are downloaded on the box from Hugging Face, faster than RDP).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--report", required=True)
ap.add_argument("--out", default=str(ROOT / "out/rdp_otr"))
ap.add_argument("--no-tar", action="store_true")
a = ap.parse_args()

OUT = Path(a.out)
B = OUT / "otr"
for sub in ("box", "code"):
    shutil.rmtree(B / sub, ignore_errors=True)
(B / "box").mkdir(parents=True, exist_ok=True)

# calls.csv: one row per recording in the report (file id = the recording URL's file name, as everywhere else)
df = pd.read_excel(a.report, sheet_name=0, usecols=["Recording URL", "Call Duration (s)"])
df = df[df["Recording URL"].notna()]
df["url"] = df["Recording URL"].astype(str).str.strip()
df = df[df["url"] != ""]
df["file"] = df["url"].str.split("/").str[-1].str.split("?").str[0].str.rsplit(".", n=1).str[0]
df["duration_s"] = pd.to_numeric(df["Call Duration (s)"], errors="coerce").fillna(0).astype(int)
df = df.drop_duplicates("file")
df[["file", "url", "duration_s"]].to_csv(B / "calls.csv", index=False, encoding="utf-8")
print(f"calls.csv: {len(df)} recordings, {df.duration_s.sum() / 60:,.0f} min")

# box scripts
src = ROOT / "scripts/rdp_otr/box"
shutil.copy2(src / "run_all.ps1", B / "run_all.ps1")
for d in (B, OUT):                                           # the paste-able steps, inside the bundle and next to it
    shutil.copy2(ROOT / "scripts/rdp_otr/BOX_COMMANDS.txt", d / "BOX_COMMANDS.txt")
for f in ("download.py", "transcribe.py", "categorize.py"):
    shutil.copy2(src / f, B / "box" / f)

# code: the callai package + OTR product files + retrieval pools
C = B / "code"
shutil.copytree(ROOT / "callai", C / "callai", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
(C / "products/otr").mkdir(parents=True)
for f in (ROOT / "products/otr").iterdir():
    if f.suffix in (".yaml", ".json"):
        shutil.copy2(f, C / "products/otr" / f.name)
POOLS = [("data/otr/pool_transcripts.jsonl", "data/otr/pool_human_labels.csv"),
         ("data/otr/pool_transcripts.jsonl", "data/otr/pool_labels.csv"),
         ("data/otr/pool_full_transcripts.jsonl", "data/otr/pool_full_labels.csv")]
(C / "data/otr").mkdir(parents=True)
rows_dir = C / "out/emb_cache/rows"
rows_dir.mkdir(parents=True)
n_rows = 0
for tr, lb in POOLS:
    for f in (tr, lb):
        if not (C / f).exists():
            shutil.copy2(ROOT / f, C / f)
    pool = ExamplePool.build(ROOT / tr, ROOT / lb)          # all cached: no model load
    for t in pool.texts:
        k = ExamplePool._row_key(t)
        dst = rows_dir / f"{k}.npy"
        if not dst.exists():
            shutil.copy2(ExamplePool.CACHE_DIR / f"{k}.npy", dst)
            n_rows += 1
print(f"code: callai + products/otr + {len(POOLS)} pools, {n_rows} cached pool embeddings")

# our fine-tuned Whisper (private, 1.6 GB): copied once
M = B / "models/whisper_otr_ft"
if not (M / "model.safetensors").exists():
    shutil.copytree(ROOT / "models/whisper_otr_ft", M, dirs_exist_ok=True)
print("models/whisper_otr_ft ready")

if not a.no_tar:
    tar = OUT / "otr_bundle.tar"
    with tarfile.open(tar, "w") as t:                       # no compression: the model does not compress
        t.add(B, arcname="otr")
    print(f"-> {tar} ({tar.stat().st_size / 1e9:.2f} GB)")
