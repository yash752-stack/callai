"""The bot's voice as a small local service: Piper hi_IN Pratham, for Hindi, Hinglish and English.

POST /speak {"text": "...", "lang": "hi" | "en"}  ->  audio/wav
  - "en": English pronunciation fed straight to Pratham (every English sound is in his phoneme set);
  - "hi": Hinglish in Roman letters is written in Devanagari word by word (callai/devanagari.py, no LLM);
          any word the dictionary does not know is read with English pronunciation in the same sentence.
One voice for every language, so the caller hears one person.

    .venv-tts/Scripts/python scripts/tts_server.py          # port 8101, stays up
"""
from __future__ import annotations

import io
import json
import re
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parent.parent
import importlib.util as _u  # noqa: E402
_spec = _u.spec_from_file_location("devanagari", ROOT / "callai/devanagari.py")   # not the package: its
_dev = _u.module_from_spec(_spec)                                                   # __init__ pulls the whole pipeline
_spec.loader.exec_module(_dev)
convert = _dev.convert

import threading  # noqa: E402
LOCK = threading.Lock()   # one synthesis at a time: the voice object is not thread-safe
V = PiperVoice.load(str(ROOT / "models/tts/hi_IN-pratham-medium.onnx"))
SR = V.config.sample_rate
LATIN = re.compile(r"[A-Za-z][A-Za-z']*")


def phon(text: str, voice: str) -> list[str]:
    V.config.espeak_voice = voice
    return [p for s in V.phonemize(text) for p in s]


def sentence_phonemes(sent: str, lang: str) -> list[str]:
    if lang == "en":
        return phon(sent, "en-us")
    out: list[str] = []
    pos = 0
    for m in LATIN.finditer(sent):               # Devanagari runs in Hindi, leftover Roman words in English
        if sent[pos:m.start()].strip():
            out += phon(sent[pos:m.start()], "hi") + [" "]
        out += phon(m[0], "en-us") + [" "]
        pos = m.end()
    if sent[pos:].strip():
        out += phon(sent[pos:], "hi")
    return out


SPOKEN_HI = [   # how a person says the portal's names (user's choice, 4 Oct): full Aayog name, OTR as One Time Registration
    (re.compile(r"\bUPESSC\s+myOTR\b", re.I), "उत्तर प्रदेश शिक्षा सेवा चयन आयोग की वन टाइम रजिस्ट्रेशन"),
    (re.compile(r"\bUPESSC\b", re.I), "उत्तर प्रदेश शिक्षा सेवा चयन आयोग"),
    (re.compile(r"\bmy\s*OTR\b|\bOTR\b", re.I), "वन टाइम रजिस्ट्रेशन"),
]
SPOKEN_EN = [(re.compile(r"\bmy\s*OTR\b|\bOTR\b", re.I), "One Time Registration")]
CFG = SynthesisConfig(length_scale=1.05, noise_scale=0.75, noise_w_scale=0.9)   # less flat than the defaults


CACHE_DIR = ROOT / "models/tts_cache"         # every approved sentence pre-rendered with Indic Parler-TTS (Kaggle,
CACHE = (json.loads((CACHE_DIR / "manifest.json").read_text(encoding="utf-8"))   # kaggle/build_tts_notebook.py)
         if (CACHE_DIR / "manifest.json").exists() else {})
print(f"pre-rendered sentences: {len(CACHE)}", flush=True)


def _cached(sent: str):
    i = CACHE.get(" ".join(sent.split()).strip().lower())
    if not i or not (CACHE_DIR / "wav" / f"{i}.wav").exists():
        return None
    with wave.open(str(CACHE_DIR / "wav" / f"{i}.wav"), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def speak(text: str, lang: str) -> bytes:
    if CACHE and lang != "en":                       # the natural voice when every sentence of the reply is rendered
        parts = [_cached(x) for x in (s.strip() for s in re.split(r"(?<=[।?!.])\s+", text)) if x]
        if parts and all(p is not None for p in parts):
            pieces = [y for p in parts for y in (p, np.zeros(int(0.3 * SR), dtype=np.float32))]
            return _wav(np.concatenate(pieces))
        print(f"tts: not pre-rendered, live voice for: {text[:80]!r}", flush=True)
    for rx, said in (SPOKEN_EN if lang == "en" else SPOKEN_HI):
        text = rx.sub(said, text)
    if lang != "en":
        text = convert(text)[0]
    sents = [s.strip() for s in re.split(r"(?<=[।?!.])\s+", text) if s.strip()]
    pieces = []
    for s in sents:
        ph = sentence_phonemes(s, lang)
        if not ph:
            continue
        audio = V.phoneme_ids_to_audio(V.phonemes_to_ids(ph), CFG)
        audio = np.asarray(audio[0] if isinstance(audio, tuple) else audio, dtype=np.float32).reshape(-1)
        pieces += [audio, np.zeros(int(0.3 * SR), dtype=np.float32)]
    x = np.concatenate(pieces) if pieces else np.zeros(SR // 4, dtype=np.float32)
    if np.abs(x).max() > 1.5:                    # some builds return int16-scaled floats
        x = x / 32768.0
    return _wav(x)


def _wav(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            with LOCK:
                wav = speak(str(body.get("text", "")), str(body.get("lang", "hi")))
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}".encode()
            self.send_response(500)
            self.end_headers()
            self.wfile.write(msg)


if __name__ == "__main__":
    print(f"voice: Pratham, {SR} Hz, on http://127.0.0.1:8101/speak", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8101), H).serve_forever()
