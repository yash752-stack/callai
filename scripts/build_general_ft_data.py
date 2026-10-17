"""Training data for ONE general-purpose ASR model: OTR (UP, Hindi) + ConnectView (Gujarat, Gujarati/Hindi/English).

ConnectView calls are short - median 25 s, and the stated duration includes ringing, so the real recordings are
7-9 s shorter still. A call that really fits in Whisper's 30 s window is trained on WHOLE, with the portal's full
transcript as the target: no alignment step and no need for our ASR to have seen it first. The real length is
only known once the recording is downloaded, so these rows are marked `whole=1` and the trainer drops any whose
audio turns out longer than 29.5 s.

Targets are the portal transcripts with the speaker labels (CCR:, CENTRE:) removed, exactly as the OTR targets.
Every call is decoded with the same <|hi|> prompt: one model, one setting, whatever language the call is in.

ConnectView is ~20 h against OTR's ~206 h, so its rows are repeated (default x3) to be heard often enough, and a
150-call held-out set is kept out of training, balanced across languages, for its own word-error score.

    python scripts/build_general_ft_data.py
Writes kaggle/asr_ft_data_general/{train_windows.csv, test_windows.csv}.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--cv", default=r"C:\Users\yash.chaudhary\Downloads\ai-analysis-all-to-today.csv")
ap.add_argument("--otr", default="kaggle/asr_ft_data_v3")
ap.add_argument("--out", default="kaggle/asr_ft_data_general")
ap.add_argument("--cv-repeat", type=int, default=3)
ap.add_argument("--otr-share", type=float, default=0.5,
                help="fraction of OTR windows kept in stage 2, so the model keeps OTR while it learns ConnectView")
ap.add_argument("--max-stated", type=float, default=37.0,
                help="stated durations include ringing; up to ~37 s stated is usually under 30 s of audio")
ap.add_argument("--test", type=int, default=150)
a = ap.parse_args()

TAG = re.compile(r"(?m)^\s*[A-Za-z]+\s*:\s*")
d = pd.read_csv(a.cv, dtype=str, encoding_errors="replace").fillna("")
d = d[(d["Transcription"].str.len() > 15) & d["Recording"].str.startswith("http")].copy()
d["stated"] = pd.to_numeric(d["Duration (s)"], errors="coerce")
d = d[d["stated"] <= a.max_stated]
d["text"] = d["Transcription"].map(lambda t: " ".join(TAG.sub(" ", t.replace(chr(13), "")).split()))
d = d[d["text"].str.split().str.len() >= 3]
d["lang"] = np.where(d["Language"].str.contains("Gujarati"), "gu", "hi")
print(f"ConnectView calls that may fit whole: {len(d):,} ({(d.lang == 'gu').sum():,} involving Gujarati)")

rng = np.random.default_rng(7)
test_ids = set()
for lang, g in d.groupby("lang"):                      # held-out set balanced across languages
    k = min(len(g), a.test // 2)
    test_ids |= set(rng.choice(g["Call ID"].to_numpy(), size=k, replace=False))
cv_test = d[d["Call ID"].isin(test_ids)]
cv_train = d[~d["Call ID"].isin(test_ids)]

cv_rows = pd.DataFrame({"file": "cv_" + cv_train["Call ID"], "url": cv_train["Recording"], "start": 0.0, "end": 29.5,
                        "text": cv_train["text"], "whole": 1})
cv_rows = pd.concat([cv_rows] * a.cv_repeat, ignore_index=True)

otr_tr = pd.read_csv(ROOT / a.otr / "train_windows.csv")
otr_tr = otr_tr.sample(frac=a.otr_share, random_state=7) if a.otr_share < 1 else otr_tr
otr_tr["whole"] = 0
train = pd.concat([otr_tr[["file", "url", "start", "end", "text", "whole"]], cv_rows], ignore_index=True)
train = train.sample(frac=1, random_state=7).reset_index(drop=True)

otr_te = pd.read_csv(ROOT / a.otr / "test_windows.csv")
otr_te["whole"] = 0
cv_te = pd.DataFrame({"file": "cv_" + cv_test["Call ID"], "url": cv_test["Recording"], "start": 0.0, "end": 29.5,
                      "win": 0, "whole": 1})
test = pd.concat([otr_te[["file", "url", "start", "end", "win", "whole"]], cv_te], ignore_index=True)

out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
train.to_csv(out / "train_windows.csv", index=False)
test.to_csv(out / "test_windows.csv", index=False)
cv_test[["Call ID", "Language", "text"]].rename(columns={"Call ID": "file"}).to_csv(out / "cv_test_reference.csv", index=False)

cv_h = (cv_train["stated"] - 8).clip(lower=1).sum() / 3600
print(f"train: {len(train):,} windows = {len(otr_tr):,} OTR (half of v3, to keep OTR) + {len(cv_rows):,} ConnectView "
      f"({len(cv_train):,} calls x{a.cv_repeat}, ~{cv_h:.0f} h of real audio)")
print(f"test : {len(otr_te):,} OTR windows (the same 300 calls) + {len(cv_te)} ConnectView calls "
      f"({(cv_test.lang == 'gu').sum()} Gujarati-involved, {(cv_test.lang == 'hi').sum()} Hindi/English)")
leak = set(cv_rows["file"]) & set(cv_te["file"])
print(f"held-out ConnectView calls leaked into training: {len(leak)}")
print(f"wrote {out}")
