"""Index of Gemini-labelled OTR calls, for live category / sub-category by nearest neighbours.

Every call in the portal export that Gemini transcribed and labelled (Call Category, Sub-Category, Call Resolved)
is embedded with bge-m3 (cached per transcript, so a rebuild only embeds new calls). The live agent demo embeds the
conversation so far and lets the nearest labelled calls vote: the labels are Gemini's own, the standard.

    python scripts/build_gemini_label_index.py
Writes models/gemini_label_index.npz and models/gemini_label_rows.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402

EXPORT = Path(r"C:\Users\yash.chaudhary\Downloads\call-report-all-to-today.xlsx")
TAG = re.compile(r"(?m)^\s*[A-Z][A-Za-z ]{0,15}:\s*")

d = pd.read_excel(EXPORT, "Calls", dtype=str).fillna("")
d = d[(d["Transcription"].str.len() > 30) & (d["Call Category"] != "") & (d["Sub-Category"] != "")]
d = d.drop_duplicates("Call ID")
print(f"{len(d):,} Gemini-labelled calls; embedding (cached ones are instant)...", flush=True)
emb = np.asarray(ExamplePool(d["Transcription"].tolist(), ["x"] * len(d), [""] * len(d)).emb, dtype=np.float32)
rows = [{"cat": r["Call Category"], "sub": r["Sub-Category"], "resolved": r["Call Resolved"]} for _, r in d.iterrows()]
np.savez_compressed(ROOT / "models/gemini_label_index.npz", emb=emb)
(ROOT / "models/gemini_label_rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
print(f"indexed {len(rows):,} calls, {len({r['cat'] for r in rows})} categories, {len({r['sub'] for r in rows})} sub-categories")
