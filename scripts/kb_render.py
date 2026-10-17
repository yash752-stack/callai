"""Render the Devanagari KB replies with the bot's voice (Piper hi_IN Pratham), one WAV per case.

    .venv-tts/Scripts/python scripts/kb_render.py

Reads out/kb_replies_devanagari.jsonl (scripts/kb_devanagari.py), writes out/kb_audio/<case>.wav and
out/kb_audio/index.html for listening. On a confident call the bot plays these files: no synthesis per call.
"""
from __future__ import annotations

import html
import json
import time
import wave
from pathlib import Path

import soundfile as sf
from piper import PiperVoice

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "out/kb_replies_devanagari.jsonl"
OUT = ROOT / "out/kb_audio"
OUT.mkdir(parents=True, exist_ok=True)
VOICE = ROOT / "models/tts/hi_IN-pratham-medium.onnx"

v = PiperVoice.load(str(VOICE))
rows = [json.loads(line) for line in SRC.open(encoding="utf-8")]
t0, total = time.time(), 0.0
items = []
for r in rows:
    p = OUT / f"{r['case']}.wav"
    with wave.open(str(p), "wb") as wf:
        v.synthesize_wav(r["devanagari"], wf)
    d = sf.info(str(p)).duration
    total += d
    items.append((r, p.name, d))
print(f"{len(rows)} replies, {total / 60:.1f} min of speech, rendered in {time.time() - t0:.1f} s")

cards = "\n".join(
    f"""<section><h2>{html.escape(r['case'])} <small>{html.escape(r['category'])}, {r['calls']} calls, {d:.0f} s</small></h2>
<audio controls preload="none" src="{f}"></audio>
<p class="dev">{html.escape(r['devanagari'])}</p><p class="rom">{html.escape(r['roman'])}</p></section>"""
    for r, f, d in items)
(OUT / "index.html").write_text(f"""<!doctype html><html lang="hi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>KB replies, spoken</title>
<link href="https://fonts.googleapis.com/css2?family=Hind:wght@400;600&display=swap" rel="stylesheet">
<style>:root{{--bg:#f6f5fb;--ink:#1d1a2b;--muted:#6b6780;--line:#dcd8ea}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 Hind,system-ui,sans-serif}}
main{{max-width:760px;margin:0 auto;padding:28px 16px 60px}} h1{{font-size:26px;margin:0 0 4px}}
section{{border-top:1px solid var(--line);padding:14px 0}} h2{{font-size:17px;margin:0 0 6px}}
h2 small{{color:var(--muted);font-weight:400}} audio{{width:100%;height:36px}}
.dev{{font-size:18px;margin:8px 0 4px}} .rom{{color:var(--muted);font-size:14px;margin:0}}</style></head>
<body><main><h1>KB replies, spoken</h1><p class="rom">Piper Pratham reading the Devanagari text. Below each:
the Devanagari it read, then the KB's original wording.</p>{cards}</main></body></html>""", encoding="utf-8")
print(f"wrote {OUT / 'index.html'}")
