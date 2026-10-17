"""A synthetic OTR helpline call for demos and tests: no real caller's voice or data.

The script below is spoken by the bot's TTS (scripts/tts_server.py, Piper hi_IN Pratham; Hinglish is written in
Devanagari word by word, no LLM). Two speakers from one voice: the AGENT is Pratham as he is; the CANDIDATE is
pitch-shifted up ~3 semitones and passed through a phone line (300-3400 Hz band + light hiss), so the two sides
sound different the way a headset and a mobile phone do. The call is mixed down to 8 kHz mono, like the IVR.

    .venv-tts/Scripts/python scripts/tts_server.py            # in another terminal (port 8101)
    python scripts/make_sample_call.py                         # -> sample/sample_call.wav + sample/sample_call_script.txt
"""
from __future__ import annotations

import io
import json
import urllib.request
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sample"
TTS = "http://127.0.0.1:8101/speak"
SR_OUT = 8000

SCRIPT = [   # expected labels: Registration & Portal / Mobile OTP Not Received
    ("AGENT", "Namaskar, UPESSC helpline mein aapka swagat hai. Main aapki kya sahayata kar sakta hoon?"),
    ("CANDIDATE", "Namaste sir. Main OTR registration kar raha hoon, lekin mere mobile par OTP nahi aa raha hai."),
    ("AGENT", "Theek hai. Kya aapne jo mobile number daala hai, woh sahi hai aur abhi aapke paas chalu hai?"),
    ("CANDIDATE", "Haan sir, number sahi hai. Maine teen baar resend bhi kiya, phir bhi OTP nahi aaya."),
    ("AGENT", "Kai baar network ki wajah se OTP der se aata hai. Aap das minute ruk kar dobara koshish kijiye, "
              "aur ek hi baar resend dabaiye."),
    ("CANDIDATE", "Achha. Aur agar phir bhi nahi aaya to kya karoon?"),
    ("AGENT", "To aap kisi doosre browser mein portal kholkar try kijiye. Agar phir bhi samasya rahe, to helpline "
              "par dobara call kijiye, hum aapki shikayat aage bhej denge."),
    ("CANDIDATE", "Theek hai sir, main das minute baad try karta hoon. Dhanyavaad."),
    ("AGENT", "Dhanyavaad. Aapka din shubh ho."),
]


def speak(text: str) -> tuple[np.ndarray, int]:
    req = urllib.request.Request(TTS, data=json.dumps({"text": text, "lang": "hi"}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r, wave.open(io.BytesIO(r.read()), "rb") as wf:
        sr = wf.getframerate()
        x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return x, sr


def candidate_voice(x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    y = resample_poly(x, 100, 119)                      # played back 1.19x faster: ~+3 semitones, a different voice
    y = sosfilt(butter(4, [300, 3400], btype="band", fs=sr, output="sos"), y)   # mobile phone line
    return y * 0.8 + rng.normal(0, 0.004, len(y))       # quieter, with a little line hiss


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    pieces, lines, t = [], [], 0.0
    for who, text in SCRIPT:
        x, sr = speak(text)
        if who == "CANDIDATE":
            x = candidate_voice(x, sr, rng)
        x = resample_poly(x, SR_OUT, sr)
        gap = np.zeros(int(SR_OUT * rng.uniform(0.4, 0.9)), dtype=np.float32)
        lines.append(f"[{t:6.1f}s] {who}: {text}")
        t += (len(x) + len(gap)) / SR_OUT
        pieces += [x, gap]
    y = np.concatenate(pieces)
    y = (y / max(1e-6, np.abs(y).max()) * 0.9 * 32767).astype(np.int16)
    with wave.open(str(OUT / "sample_call.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR_OUT)
        wf.writeframes(y.tobytes())
    (OUT / "sample_call_script.txt").write_text(
        "Synthetic call (TTS, no real caller). Ground truth script; expected: Registration & Portal / Mobile OTP Not Received\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> sample/sample_call.wav ({len(y) / SR_OUT:.0f} s, {SR_OUT} Hz mono)")


if __name__ == "__main__":
    main()
