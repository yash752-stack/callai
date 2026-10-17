"""Assemble the developer package: out/portal_pkg/CallAI_OTR/ and out/portal_pkg/CallAI_OTR_portal.zip
    python scripts/portal_pkg/build_package.py [--no-model]     (--no-model: code only, for quick checks)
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
ap.add_argument("--no-model", action="store_true")
a = ap.parse_args()

SRC = ROOT / "scripts/portal_pkg"
OUT = ROOT / "out/portal_pkg"
P = OUT / "CallAI_OTR"
for d in ("code", "logs"):
    shutil.rmtree(P / d, ignore_errors=True)
P.mkdir(parents=True, exist_ok=True)
for f in ("otr_pipeline.py", "run_batch.py", "serve.py", "setup.py", "requirements.txt", "README.md", "test_classifier.py", "worker.py"):
    shutil.copy2(SRC / f, P / f)
shutil.copytree(SRC / "deploy", P / "deploy", dirs_exist_ok=True)
C = P / "code"
shutil.copytree(ROOT / "callai", C / "callai", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
(C / "products/otr").mkdir(parents=True)
for f in (ROOT / "products/otr").iterdir():
    if f.suffix in (".yaml", ".json"):
        shutil.copy2(f, C / "products/otr" / f.name)
(C / "data/otr").mkdir(parents=True)
for f in ("pool_transcripts.jsonl", "pool_human_labels.csv"):
    shutil.copy2(ROOT / "data/otr" / f, C / "data/otr" / f)
(C / "models").mkdir()
for f in ("turns_model.pkl", "turns_v2.pkl", "turns_eval.txt", "agent_score.json", "resolved_cal.json", "language_clf.pkl", "gemini_cls.pkl",
              "romanize_lexicon.json"):
    if (ROOT / "models" / f).exists():
        shutil.copy2(ROOT / "models" / f, C / "models" / f)
rows = C / "out/emb_cache/rows"
rows.mkdir(parents=True)
pool = ExamplePool.build(ROOT / "data/otr/pool_transcripts.jsonl", ROOT / "data/otr/pool_human_labels.csv")
for t in pool.texts:
    k = ExamplePool._row_key(t)
    shutil.copy2(ExamplePool.CACHE_DIR / f"{k}.npy", rows / f"{k}.npy")
(P / "logs").mkdir(exist_ok=True)
(P / "models").mkdir(exist_ok=True)
if not a.no_model and not (P / "models/whisper_otr_ft/model.safetensors").exists():
    shutil.copytree(ROOT / "models/whisper_otr_ft", P / "models/whisper_otr_ft", dirs_exist_ok=True)
z = OUT / ("CallAI_OTR_portal_code.zip" if a.no_model else "CallAI_OTR_portal.zip")
skip = ("models/Qwen", "hf/", "llama/", "work/", "logs/")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in sorted(P.rglob("*")):
        rel = p.relative_to(P).as_posix()
        if p.is_file() and not rel.startswith(skip) and not (a.no_model and rel.startswith("models/")):
            zf.write(p, Path("CallAI_OTR") / rel,
                     compress_type=zipfile.ZIP_STORED if p.suffix in (".safetensors", ".npy", ".pkl") else zipfile.ZIP_DEFLATED)
print(f"-> {z} ({z.stat().st_size / 1e6:.0f} MB), {len(pool.texts)} pool embeddings")
