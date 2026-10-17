"""English voices for callers who speak English: the same CGPA reply, in English, with each candidate voice.

Indian callers are best served by an Indian accent, so besides standard US/UK voices this tries:
  - L2-ARCTIC speakers whose first language is Hindi (ASI, RRBI male; SVBI, TNI female), from one Piper model;
  - Pratham himself, the Hindi voice already chosen, speaking English two ways: from English written in
    Devanagari (same voice for both languages, Indian accent), and from English phonemes fed straight in.

    .venv-tts/Scripts/python scripts/tts_bench_en.py
Writes out/tts_samples/en_*.wav and out/tts_samples/en.html.
"""
from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from piper import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "models/tts"
OUT = ROOT / "out/tts_samples"

EN = ("I understand. Is this for your Post Graduation entry? As per the official manual, only percentage is accepted "
      "for Graduation, PG and PhD. Please convert your CGPA to a percentage using your university's own formula, and "
      "enter that. The formula is different for every university, so please get it from your university or from the "
      "back of your marksheet. I cannot give you a formula myself. Anything else?")
EN_DEV = ("आई अंडरस्टैंड। इज़ दिस फ़ॉर योर पोस्ट ग्रेजुएशन एंट्री? ऐज़ पर द ऑफ़िशियल मैनुअल, ओनली परसेंटेज इज़ "
          "एक्सेप्टेड फ़ॉर ग्रेजुएशन, पी जी एंड पी एच डी। प्लीज़ कन्वर्ट योर सी जी पी ए टू ए परसेंटेज यूज़िंग योर "
          "यूनिवर्सिटीज़ ओन फ़ॉर्मूला, एंड एंटर दैट। द फ़ॉर्मूला इज़ डिफ़रेंट फ़ॉर एवरी यूनिवर्सिटी, सो प्लीज़ गेट इट "
          "फ़्रॉम योर यूनिवर्सिटी ऑर फ़्रॉम द बैक ऑफ़ योर मार्कशीट। आई कैन नॉट गिव यू ए फ़ॉर्मूला माइसेल्फ़। "
          "एनीथिंग एल्स?")


def piper(name, text, speaker=None, espeak=None):
    v = PiperVoice.load(str(M / f"{name}.onnx"))
    if espeak:
        v.config.espeak_voice = espeak

    def say(path):
        cfg = SynthesisConfig(speaker_id=speaker) if speaker is not None else None
        with wave.open(str(path), "wb") as wf:
            v.synthesize_wav(text, wf, syn_config=cfg)
    return say


def kokoro(voice, lang):
    from kokoro_onnx import Kokoro
    k = Kokoro(str(M / "kokoro-v1.0.onnx"), str(M / "voices-v1.0.bin"))

    def say(path):
        x, sr = k.create(EN, voice=voice, speed=1.0, lang=lang)
        sf.write(str(path), np.asarray(x), sr)
    return say


L2 = "en_US-l2arctic-medium"
VOICES = [
    ("en_pratham_devanagari", "Pratham, English written in Devanagari", "same voice as Hindi, Indian accent",
     lambda: piper("hi_IN-pratham-medium", EN_DEV)),
    ("en_pratham_phonemes", "Pratham, English phonemes", "same voice as Hindi, experimental",
     lambda: piper("hi_IN-pratham-medium", EN, espeak="en-us")),
    ("en_l2_asi_m", "L2-ARCTIC ASI", "male, Hindi-speaking English", lambda: piper(L2, EN, speaker=10)),
    ("en_l2_rrbi_m", "L2-ARCTIC RRBI", "male, Hindi-speaking English", lambda: piper(L2, EN, speaker=19)),
    ("en_l2_svbi_f", "L2-ARCTIC SVBI", "female, Hindi-speaking English", lambda: piper(L2, EN, speaker=2)),
    ("en_l2_tni_f", "L2-ARCTIC TNI", "female, Hindi-speaking English", lambda: piper(L2, EN, speaker=9)),
    ("en_kusal_m", "Piper Kusal", "male", lambda: piper("en_US-kusal-medium", EN)),
    ("en_ryan_m", "Piper Ryan", "male, American", lambda: piper("en_US-ryan-medium", EN)),
    ("en_alan_m", "Piper Alan", "male, British", lambda: piper("en_GB-alan-medium", EN)),
    ("en_kokoro_michael_m", "Kokoro Michael", "male, American, slower", lambda: kokoro("am_michael", "en-us")),
    ("en_kokoro_george_m", "Kokoro George", "male, British, slower", lambda: kokoro("bm_george", "en-gb")),
]

done = []
for i, (fid, name, note, make) in enumerate(VOICES, 1):
    p = OUT / f"{fid}.wav"
    try:
        say = make()
        t = time.time()
        say(p)
        dur = sf.info(str(p)).duration
        print(f"{i:2d}. {name:40s} {dur:5.1f} s speech, {time.time() - t:4.1f} s compute", flush=True)
        done.append((i, fid, name, note))
    except Exception as e:
        print(f"{i:2d}. {name:40s} FAILED {type(e).__name__}: {e}", flush=True)

rows = "\n".join(f'<div class="v"><div class="name">{i}. {name}<small>{note}</small></div>'
                 f'<audio controls preload="metadata" src="{fid}.wav"></audio></div>' for i, fid, name, note in done)
(OUT / "en.html").write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>English voice test</title>
<link href="https://fonts.googleapis.com/css2?family=Hind:wght@400;600&display=swap" rel="stylesheet">
<style>:root{{--bg:#f6f5fb;--ink:#1d1a2b;--muted:#6b6780;--line:#dcd8ea;--accent:#5b3fd6}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Hind,system-ui,sans-serif}}
main{{max-width:760px;margin:0 auto;padding:28px 16px 60px}} h1{{font-size:26px;margin:0 0 4px}}
p{{color:var(--muted)}} .v{{border-top:1px solid var(--line);padding:12px 0;display:grid;grid-template-columns:260px 1fr;gap:12px;align-items:center}}
.name{{font-weight:600}} .name small{{display:block;color:var(--muted);font-weight:400}} audio{{width:100%;height:36px}}
@media (max-width:560px){{.v{{grid-template-columns:1fr}}}}</style></head><body><main>
<h1>English voice test</h1><p>The CGPA reply in English: "{EN}"</p>{rows}
<p><a href="index.html">Hindi voices</a></p></main></body></html>""", encoding="utf-8")
print("wrote", OUT / "en.html")
