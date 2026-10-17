"""How often does the local judge agree with the Claude judge on the same replies?

    python scripts/judge_agreement.py --round 16 [--a judged --b judged_local]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--a", default="judged")
ap.add_argument("--b", default="judged_local")
a = ap.parse_args()
d = ROOT / f"out/swarm/round_{a.round}"


def verdicts(folder: str) -> dict[tuple, str]:
    out = {}
    for f in (d / folder).glob("slice_*.json"):
        for cv in json.loads(f.read_text(encoding="utf-8")).get("conversations", []):
            for i, t in enumerate(cv.get("turns", [])):
                out[(cv.get("id"), i)] = t.get("verdict")
    return out


va, vb = verdicts(a.a), verdicts(a.b)
both = [k for k in vb if k in va]
same = sum(va[k] == vb[k] for k in both)
good_same = sum((va[k] == "good") == (vb[k] == "good") for k in both)
pairs = Counter((va[k], vb[k]) for k in both)
print(f"{len(both)} replies judged by both | same verdict {same / max(1, len(both)):.0%} | "
      f"same good/not-good call {good_same / max(1, len(both)):.0%}")
print(f"good rate: {a.a} {sum(va[k] == 'good' for k in both) / max(1, len(both)):.0%} vs "
      f"{a.b} {sum(vb[k] == 'good' for k in both) / max(1, len(both)):.0%}")
print("(claude, local) most common:", pairs.most_common(8))
