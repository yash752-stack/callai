"""Calibrate our Agent Score to Gemini's (portal) scale.

Gemini scores agents 1-10 but almost always 7 or 8; our raw score is the sum of five 0-2 rubric items. On calls
both have scored (Kaggle run kaggle/build_score_run_notebook.py -> out/score_run/work/results.jsonl, Gemini's
scores in out/agent_score_cal/gemini_scored.csv) this fits a small multinomial model
    (5 rubric items, call resolved, audio rating, words, duration) -> Gemini score
and reports 5-fold cross-validated exact / within-1 agreement against the baselines "always 7" and the raw sum.
Writes code/models agent_score.json (coefficients, no pickle) used by otr_pipeline.calibrated_score().

    python scripts/fit_agent_score.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "out/score_run/work"
OUT = ROOT / "models/agent_score.json"
ITEMS = ["greeting", "understanding", "correctness", "next_steps", "closing"]


def feats(r: dict) -> list[float]:
    """Same function as otr_pipeline.agent_score_features (keep in sync)."""
    it = r.get("score_items") or {}
    x = [float(it.get(k, 0) or 0) for k in ITEMS]
    res = r.get("Call Resolved", "")
    aud = r.get("Audio Rating", "")
    words = float(r.get("n_words") or 0)
    dur = float(r.get("duration_s") or 0)
    return x + [sum(x), res == "Yes", res == "Partial", aud == "Good", aud == "Poor",
                np.log1p(words), np.log1p(dur)]


res = {json.loads(l)["file"]: json.loads(l) for l in (RUN / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
tx = {json.loads(l)["file"]: json.loads(l) for l in (RUN / "transcripts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
g = pd.read_csv(ROOT / "out/agent_score_cal/gemini_scored.csv")
rows, y = [], []
for f, s in zip(g["file"], g["Agent Score"]):
    r = res.get(f)
    if not r or not r.get("score_items"):
        continue
    t = tx.get(f, {})
    r = dict(r, n_words=len((t.get("dialogue") or "").split()), duration_s=t.get("duration_s", 0))
    rows.append(feats(r))
    y.append(int(s))
X, y = np.array(rows, dtype=float), np.array(y)
print(f"calls with both scores: {len(y)}  Gemini {dict(zip(*np.unique(y, return_counts=True)))}")
yc = np.clip(y, 5, 9)                           # 1-4 are 4 calls in 631: pooled with 5
mu, sd = X.mean(0), X.std(0) + 1e-6
Z = (X - mu) / sd
raw = X[:, 5]


def report(name, pred):
    print(f"{name:28s} exact {np.mean(pred == y):.3f} | within 1 {np.mean(abs(pred - y) <= 1):.3f} | "
          f"MAE {np.mean(abs(pred - y)):.2f} | corr {np.corrcoef(pred, y)[0, 1] if np.std(pred) else 0:.2f}")


report("always 7", np.full_like(y, 7))
report("raw rubric sum (ours today)", np.maximum(1, raw).astype(int))
oof = np.zeros(len(y), dtype=int)
oof_ev = np.zeros(len(y))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Z, yc):
    m = LogisticRegression(C=0.5, max_iter=3000).fit(Z[tr], yc[tr])
    P = m.predict_proba(Z[te])
    oof[te] = m.classes_[P.argmax(1)]
    oof_ev[te] = P @ m.classes_
report("calibrated (most likely)", oof)
report("calibrated (expected, rounded)", np.rint(oof_ev).astype(int))
print("calibrated distribution", dict(zip(*np.unique(oof, return_counts=True))))
print("  raw sum -> Gemini mean:", {int(s): round(float(y[raw == s].mean()), 2) for s in np.unique(raw)})

m = LogisticRegression(C=0.5, max_iter=3000).fit(Z, yc)
OUT.write_text(json.dumps({"mu": mu.tolist(), "sd": sd.tolist(), "classes": m.classes_.tolist(), "coef": m.coef_.tolist(),
                           "intercept": m.intercept_.tolist(), "n_calls": int(len(y)),
                           "note": "fit by scripts/fit_agent_score.py on Gemini portal scores"}, indent=1), encoding="utf-8")
print("->", OUT)
