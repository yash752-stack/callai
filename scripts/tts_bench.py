"""Hindi voices for the bot's spoken replies: render the same KB replies with each light, CPU-only model.

Writes out/tts_samples/<voice>_<n>.wav and prints how fast each voice speaks on this laptop's CPU
(real-time factor: seconds of compute per second of speech; under 1.0 is faster than real time).

    .venv-tts/Scripts/python scripts/tts_bench.py

The KB's replies are romanised Hinglish ("Ji haan, pehle account..."). Hindi voices read Devanagari, so
the samples here are the KB text written in Devanagari, English portal terms spelled as spoken.
"""
from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "models/tts"
OUT = ROOT / "out/tts_samples"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = [
    # ELG-CGPA-001, the KB's 2nd most frequent case
    "समझ गया। यह पोस्ट ग्रेजुएशन की एंट्री है ना? ऑफ़िशियल मैनुअल के हिसाब से ग्रेजुएशन, पी जी और पी एच डी में "
    "सिर्फ़ परसेंटेज ही एक्सेप्ट होता है। आपको अपनी यूनिवर्सिटी के फ़ॉर्मूले से सी जी पी ए को परसेंटेज में बदलना है "
    "और वही भरना है। फ़ॉर्मूला हर यूनिवर्सिटी का अलग होता है, वह यूनिवर्सिटी से या मार्कशीट के पीछे से लीजिए। "
    "मैं अपनी तरफ़ से कोई फ़ॉर्मूला नहीं बता सकता। और कुछ?",
    # OTR account creation
    "जी हाँ। पहले अकाउंट और ओ टी आर बनेगा, फिर एग्ज़ाम का फ़ॉर्म। क्या आपने पहले कभी इस पोर्टल पर अकाउंट बनाया है? "
    "ठीक है। होम पेज पर न्यू कैंडिडेट, फिर क्रिएट योर ओ टी आर आई डी खोलिए।",
]


def piper(name: str):
    from piper import PiperVoice

    v = PiperVoice.load(str(M / f"hi_IN-{name}-medium.onnx"))

    def say(text: str, path: Path):
        with wave.open(str(path), "wb") as wf:
            v.synthesize_wav(text, wf)
    return say


def kokoro(voice: str):
    from kokoro_onnx import Kokoro

    k = Kokoro(str(M / "kokoro-v1.0.onnx"), str(M / "voices-v1.0.bin"))

    def say(text: str, path: Path):
        x, sr = k.create(text, voice=voice, speed=1.0, lang="hi")
        sf.write(str(path), np.asarray(x), sr)
    return say


VOICES = {
    "piper_rohan_m": lambda: piper("rohan"),
    "piper_pratham_m": lambda: piper("pratham"),
    "piper_priyamvada_f": lambda: piper("priyamvada"),
    "kokoro_alpha_f": lambda: kokoro("hf_alpha"),
    "kokoro_beta_f": lambda: kokoro("hf_beta"),
    "kokoro_omega_m": lambda: kokoro("hm_omega"),
    "kokoro_psi_m": lambda: kokoro("hm_psi"),
}

for name, make in VOICES.items():
    try:
        say = make()
        say("नमस्ते।", OUT / "_warmup.wav")
        comp = dur = 0.0
        for i, text in enumerate(SAMPLES, 1):
            p = OUT / f"{name}_{i}.wav"
            t = time.time()
            say(text, p)
            comp += time.time() - t
            dur += sf.info(str(p)).duration
        print(f"{name:20s} {dur:5.1f} s of speech in {comp:5.1f} s  RTF {comp / dur:.2f}", flush=True)
    except Exception as e:  # one broken voice must not stop the comparison
        print(f"{name:20s} FAILED: {type(e).__name__}: {e}", flush=True)
(OUT / "_warmup.wav").unlink(missing_ok=True)
