"""How the agent says "OTR": the chosen greeting (full Aayog name) + an OTR ID question, four ways.

    .venv-tts\\Scripts\\python.exe scripts/voice_otr.py   -> out/tts_samples/otr_*.wav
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
GREET_A = "नमस्कार, उत्तर प्रदेश शिक्षा सेवा चयन आयोग की"
GREET_B = "हेल्पलाइन में आपका स्वागत है।"
ASK_A, ASK_B = "आपका", "आई डी या रजिस्टर्ड मोबाइल नंबर बता दीजिए।"


def ph(text: str, voice: str) -> list[str]:
    V.config.espeak_voice = voice
    return [p for s in V.phonemize(text) for p in s]


def audio(parts: list[tuple[str, str]]) -> np.ndarray:
    """One sentence from (text, espeak voice) parts, synthesised in one go so the intonation runs through."""
    seq: list[str] = []
    for text, voice in parts:
        seq += ph(text, voice) + [" "]
    a = V.phoneme_ids_to_audio(V.phonemes_to_ids(seq), CFG)
    return np.asarray(a[0] if isinstance(a, tuple) else a, dtype=np.float32).reshape(-1)


OTR = {
    "1_hindi_one_word": [("ओटीआर", "hi")],
    "2_hindi_letters": [("ओ टी आर", "hi")],
    "3_english_letters": [("O T R", "en-us")],
    "4_one_time_registration": [("वन टाइम रजिस्ट्रेशन", "hi")],
}
for name, otr in OTR.items():
    x = np.concatenate([audio([(GREET_A, "hi")] + otr + [(GREET_B, "hi")]), np.zeros(int(0.4 * SR), np.float32),
                        audio([(ASK_A, "hi")] + otr + [(ASK_B, "hi")])])
    x = x / 32768.0 if np.abs(x).max() > 1.5 else x
    with wave.open(str(OUT / f"otr_{name}.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
print("wrote", [f"otr_{n}.wav" for n in OTR])
