"""How the agent says UPESSC / myOTR: a few spellings of the greeting, in the tuned Pratham voice.

    .venv-tts\\Scripts\\python.exe scripts/voice_acronyms.py   -> out/tts_samples/greet_*.wav
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out/tts_samples"
V = PiperVoice.load(str(ROOT / "models/tts/hi_IN-pratham-medium.onnx"))
SR = V.config.sample_rate
CFG = SynthesisConfig(length_scale=1.05, noise_scale=0.75, noise_w_scale=0.9)
TAIL = "हेल्पलाइन में आपका स्वागत है। बताइए, मैं आपकी क्या मदद कर सकता हूँ?"
VARIANTS = {
    "1_now_letters": "नमस्कार, यू पी ई एस एस सी माय ओ टी आर " + TAIL,
    "2_fast_letters": "नमस्कार, यूपीईएसएससी माय ओटीआर " + TAIL,
    "3_short_name": "नमस्कार, यूपी शिक्षा सेवा चयन आयोग की माय ओटीआर " + TAIL,
    "4_full_name": "नमस्कार, उत्तर प्रदेश शिक्षा सेवा चयन आयोग की ओटीआर " + TAIL,
}


def say(text: str) -> np.ndarray:
    V.config.espeak_voice = "hi"
    pieces = []
    for sent in [x for x in text.replace("?", "?|").replace("।", "।|").split("|") if x.strip()]:
        ph = [p for s in V.phonemize(sent) for p in s]
        a = V.phoneme_ids_to_audio(V.phonemes_to_ids(ph), CFG)
        pieces += [np.asarray(a[0] if isinstance(a, tuple) else a, dtype=np.float32).reshape(-1), np.zeros(int(0.3 * SR), np.float32)]
    x = np.concatenate(pieces)
    return x / 32768.0 if np.abs(x).max() > 1.5 else x


for name, text in VARIANTS.items():
    x = say(text)
    with wave.open(str(OUT / f"greet_{name}.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
print("wrote", [f"greet_{n}.wav" for n in VARIANTS])
