"""Every sentence the agent can say, in the spoken Devanagari form, for pre-rendering with a better voice.

    python scripts/build_tts_sentences.py      (the agent must be running: it lists its sentences)
-> kaggle/tts_data/sentences.jsonl  {id, key, roman, deva}   (key = lower-case, single-spaced roman sentence)
The same spoken-name rules as scripts/tts_server.py (full Aayog name, OTR = One Time Registration).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("devanagari", ROOT / "callai/devanagari.py")
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)
SPOKEN_HI = [
    (re.compile(r"\bUPESSC\s+myOTR\b", re.I), "उत्तर प्रदेश शिक्षा सेवा चयन आयोग की वन टाइम रजिस्ट्रेशन"),
    (re.compile(r"\bUPESSC\b", re.I), "उत्तर प्रदेश शिक्षा सेवा चयन आयोग"),
    (re.compile(r"\bmy\s*OTR\b|\bOTR\b", re.I), "वन टाइम रजिस्ट्रेशन"),
]


def key(t: str) -> str:
    return " ".join(t.split()).strip().lower()


lines = httpx.get("http://127.0.0.1:8102/api/spoken_lines", timeout=120).json()["lines"]
out, seen = [], set()
for t in lines:
    k = key(t)
    if not k or k in seen:
        continue
    seen.add(k)
    s = t
    for rx, said in SPOKEN_HI:
        s = rx.sub(said, s)
    out.append({"id": hashlib.sha1(k.encode("utf-8")).hexdigest()[:16], "key": k, "roman": t, "deva": dev.convert(s)[0]})
d = ROOT / "kaggle/tts_data"
d.mkdir(parents=True, exist_ok=True)
(d / "sentences.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
(d / "dataset-metadata.json").write_text(json.dumps({"title": "callai-tts-sentences", "id": "yash752/callai-tts-sentences",
                                                     "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
latin = sum(bool(re.search(r"[A-Za-z]", x["deva"])) for x in out)
print(f"{len(out)} sentences -> {d / 'sentences.jsonl'} ({latin} still contain Latin words)")
