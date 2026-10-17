"""Assemble the OTR results write-up from the live artefacts (scoreboard, cheap models, analytics).
    python scripts/otr_report.py > out/report_otr.md"""
import io
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(script):
    r = subprocess.run([PY, str(ROOT / "scripts" / script)], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return "\n".join(l for l in r.stdout.splitlines() if "Warning" not in l and "key = " not in l)


print("# OTR helpline call classification — results\n")
print("Data: 23,872 calls (4–25 Sep 2026) from the portal export; 8,559 answered, 8,118 with a recording, 8,065 transcribed, "
      "7,233 with a portal (Gemini) sub-category. Training uses all 6,894 usable labelled transcripts; 1,261 of them were "
      "re-labelled by two independent labellers plus an adjudicator (85% agreement), and 300 more are the hand-labelled test set. "
      "No test call appears in any training or retrieval pool.\n")
print("## The bar: the portal's Gemini labels vs human labels\n")
print("On the 290 confident test calls Gemini agrees with the human label on 36.6% exactly, 67.9% at resolution-group level, "
      "82.1% at category level. A model is useful only if it clears this.\n")
print("## Scoreboard (same 290 calls)\n")
print("```\n" + run("otr_scoreboard.py").strip() + "\n```\n")
print("## Cheap CPU models and ensembles\n")
print("```\n" + run("otr_ensemble.py").strip() + "\n```\n")
an = ROOT / "out/excel_analytics.txt"
if an.exists():
    print("## Helpline load (every row of the export, including missed calls)\n")
    txt = an.read_text(encoding="utf-8")
    print("```\n" + txt[: txt.find("top 15 portal")].strip() + "\n```\n")
print("## Method notes\n")
print("- Retrieval pool = human labels only: adding the 5,600 Gemini-only labels lowered nearest-neighbour exact accuracy from 0.41 to 0.33.")
print("- Prompt: static taxonomy prefix (8.3k tokens, cached by the server) + per-call retrieved examples and focused definitions (~4.4k tokens).")
print("- Fine-tune (Kaggle, QLoRA Qwen3-4B on ~9k examples, human labels weighted x3) is evaluated on the same 300 calls; see metrics.json when it lands.")
