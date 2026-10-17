"""Small bundle for the CHEAPEST GPU run (scripts/rdp_otr/box/run_fast.ps1): out/rdp_otr/otr_fast.zip, unzips to D:\\otr.
    python scripts/rdp_otr/build_fast.py [--with-model]
Inside: run_fast.ps1, calls.csv, box\\ (download, faster transcribe, GPU similar-calls categorizer), code\\ (callai
package, OTR product files, the Gemini-labelled pool + its cached embeddings), BOX_COMMANDS_FAST.txt.
Without --with-model the fine-tuned Whisper (1.6 GB) is left out: run_fast.ps1 pulls it from Google Drive
(CallAI_bundle/models/whisper_otr_ft). --with-model puts it in (1.6 GB zip) for when Drive does not have it.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--with-model", action="store_true")
a = ap.parse_args()

OUT = ROOT / "out/rdp_otr"
B = OUT / "otr_fast"
shutil.rmtree(B, ignore_errors=True)
(B / "box").mkdir(parents=True)
box = ROOT / "scripts/rdp_otr/box"
shutil.copy2(box / "run_fast.ps1", B / "run_fast.ps1")
for f in ("download.py", "transcribe.py", "knn_categorize.py", "categorize.py"):
    shutil.copy2(box / f, B / "box" / f)
shutil.copy2(ROOT / "scripts/rdp_otr/BOX_COMMANDS_FAST.txt", B / "BOX_COMMANDS_FAST.txt")
shutil.copy2(OUT / "otr/calls.csv", B / "calls.csv")                 # built from the report by build_bundle.py
C = B / "code"
shutil.copytree(ROOT / "callai", C / "callai", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
(C / "products/otr").mkdir(parents=True)
for f in (ROOT / "products/otr").iterdir():
    if f.suffix in (".yaml", ".json"):
        shutil.copy2(f, C / "products/otr" / f.name)
(C / "data/otr").mkdir(parents=True)
for f in ("data/otr/pool_transcripts.jsonl", "data/otr/pool_labels.csv", "data/otr/pool_human_labels.csv"):
    shutil.copy2(ROOT / f, C / f)                                     # Gemini labels (fast vote) + AI-adjudicated (4B)
rows = C / "out/emb_cache/rows"
rows.mkdir(parents=True)
pool = ExamplePool.build(ROOT / "data/otr/pool_transcripts.jsonl", ROOT / "data/otr/pool_labels.csv")
for t in pool.texts:                                                  # the pool's embeddings: no model load on the box
    k = ExamplePool._row_key(t)
    shutil.copy2(ExamplePool.CACHE_DIR / f"{k}.npy", rows / f"{k}.npy")
if a.with_model:
    shutil.copytree(ROOT / "models/whisper_otr_ft", B / "models/whisper_otr_ft")
z = OUT / ("otr_fast_with_model.zip" if a.with_model else "otr_fast.zip")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in B.rglob("*"):
        if p.is_file():
            zf.write(p, Path("otr") / p.relative_to(B))
shutil.copy2(B / "BOX_COMMANDS_FAST.txt", OUT / "BOX_COMMANDS_FAST.txt")
print(f"-> {z} ({z.stat().st_size / 1e6:.1f} MB), {len(pool.texts)} pool embeddings")
