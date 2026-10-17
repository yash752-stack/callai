"""Voice A/B for the agent: the same agent lines in several voices / settings, to pick by ear.

    .venv-tts\\Scripts\\python.exe scripts/voice_ab.py      -> out/tts_samples/ab_*.wav + out/tts_samples/ab.html
"""
from __future__ import annotations

import importlib.util
import re
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out/tts_samples"
M = ROOT / "models/tts"
spec = importlib.util.spec_from_file_location("devanagari", ROOT / "callai/devanagari.py")
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)
spec2 = importlib.util.spec_from_file_location("tts_server_mod", ROOT / "scripts/tts_server.py")

LINES = [
    "Namaskar, UPESSC myOTR helpline mein aapka swagat hai. Bataiye, main aapki kya madad kar sakta hoon?",
    "Ye naye registration ke waqt ho raha hai ya login karte waqt?",
    "Abhi dobara payment mat kijiye. Ek baar logout karke dobara login kijiye, aur payment ka screenshot sambhal ke rakhiye.",
]
TEXT = " ".join(LINES)
V = PiperVoice.load(str(M / "hi_IN-pratham-medium.onnx"))
SR = V.config.sample_rate
LATIN = re.compile(r"[A-Za-z][A-Za-z']*")


def save(name: str, x: np.ndarray, sr: int) -> None:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if np.abs(x).max() > 1.5:
        x = x / 32768.0
    with wave.open(str(OUT / f"ab_{name}.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def phon(text: str, voice: str) -> list[str]:
    V.config.espeak_voice = voice
    return [p for s in V.phonemize(text) for p in s]


def piper(deva_sents: list[str], cfg: SynthesisConfig | None, whole: bool, pause: float) -> np.ndarray:
    pieces = []
    for s in deva_sents:
        if whole:                                    # the whole sentence at once: one natural intonation
            ph = phon(s, "hi")
        else:                                        # today's server: English words spliced in one by one
            ph, pos = [], 0
            for m in LATIN.finditer(s):
                if s[pos:m.start()].strip():
                    ph += phon(s[pos:m.start()], "hi") + [" "]
                ph += phon(m[0], "en-us") + [" "]
                pos = m.end()
            if s[pos:].strip():
                ph += phon(s[pos:], "hi")
        a = V.phoneme_ids_to_audio(V.phonemes_to_ids(ph), cfg) if cfg else V.phoneme_ids_to_audio(V.phonemes_to_ids(ph))
        pieces += [np.asarray(a[0] if isinstance(a, tuple) else a, dtype=np.float32).reshape(-1),
                   np.zeros(int(pause * SR), dtype=np.float32)]
    return np.concatenate(pieces)


deva = dev.convert(TEXT)[0]
sents = [s.strip() for s in re.split(r"(?<=[।?!.])\s+", deva) if s.strip()]
save("1_now", piper(sents, None, whole=False, pause=0.22), SR)
tuned = SynthesisConfig(length_scale=1.08, noise_scale=0.75, noise_w_scale=0.9)
save("2_pratham_smooth", piper(sents, tuned, whole=True, pause=0.35), SR)
from kokoro_onnx import Kokoro  # noqa: E402

k = Kokoro(str(M / "kokoro-v1.0.onnx"), str(M / "voices-v1.0.bin"))
for name, voice in (("3_kokoro_omega", "hm_omega"), ("4_kokoro_psi", "hm_psi")):
    x, sr = k.create(deva, voice=voice, speed=0.95, lang="hi")
    save(name, x, sr)
rows = "".join(f'<p><b>{p.stem[3:]}</b><br><audio controls src="{p.name}"></audio></p>' for p in sorted(OUT.glob("ab_*.wav")))
(OUT / "ab.html").write_text(f"<!doctype html><meta charset=utf-8><title>Voice A/B</title><body style='font-family:sans-serif;"
                             f"max-width:640px;margin:24px auto'><h2>Agent voice A/B</h2><p>{TEXT}</p>{rows}</body>",
                             encoding="utf-8")
print("wrote", sorted(p.name for p in OUT.glob("ab_*.wav")))
