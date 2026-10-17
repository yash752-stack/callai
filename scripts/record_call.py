"""Record a live call on this PC as a two-channel WAV: your mic on the left, what the
calling app plays (the other party) on the right. Works with any app — MicroSIP,
WhatsApp, Meet, Teams — because the right channel is a WASAPI loopback of the speakers.

    python scripts/record_call.py                         # stops when you press Enter
    python scripts/record_call.py --out data/inbox --max-seconds 600 --name centre_042

Output: <out>/<name or call_YYYYmmdd_HHMMSS>.wav, 16 kHz stereo, one party per channel —
the same shape as the ConnectView recordings. Drop it in the folder serve.py watches and
the pipeline files it. Use a headset so the mic does not also hear the speakers.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyaudiowpatch as pa
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from callai.audio import SR, _resample  # noqa: E402

CHUNK = 1024


def pick_devices(p):
    w = p.get_host_api_info_by_type(pa.paWASAPI)
    mic = p.get_device_info_by_index(w["defaultInputDevice"])
    out = p.get_device_info_by_index(w["defaultOutputDevice"])
    loop = None
    for d in p.get_loopback_device_info_generator():
        if out["name"] in d["name"]:
            loop = d
            break
    if loop is None:
        loop = next(p.get_loopback_device_info_generator())
    return mic, out, loop


def _dbfs(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)) if len(x) else -160.0


def record(out_dir: str | Path = "data/inbox", name: str | None = None, max_seconds: float = 3600,
           wait_enter: bool = True, silence_stop: float = 0, log=print) -> Path:
    """Record until Enter (wait_enter), max_seconds, or — if silence_stop > 0 — until both
    channels have been quiet for that many seconds after speech was heard. Returns the wav path."""
    p = pa.PyAudio()
    mic, out, loop = pick_devices(p)
    mic_sr, loop_sr = int(mic["defaultSampleRate"]), int(loop["defaultSampleRate"])
    loop_ch = max(1, int(loop["maxInputChannels"]))
    log(f"mic     : {mic['name']}  @{mic_sr}")
    log(f"remote  : {loop['name']}  @{loop_sr} x{loop_ch}  (loopback of your speakers)")

    q_mic: queue.Queue[bytes] = queue.Queue()
    q_rem: queue.Queue[bytes] = queue.Queue()
    level = {"last_loud": None, "heard": False}

    def cb(q, ch):
        def f(data, frames, t, status):
            q.put(data)
            if silence_stop:
                x = np.frombuffer(data, dtype=np.float32)
                if _dbfs(x) > -45:
                    level["last_loud"] = time.time()
                    level["heard"] = True
            return (None, pa.paContinue)
        return f

    s_mic = p.open(format=pa.paFloat32, channels=1, rate=mic_sr, input=True, input_device_index=mic["index"],
                   frames_per_buffer=CHUNK, stream_callback=cb(q_mic, 1))
    s_rem = p.open(format=pa.paFloat32, channels=loop_ch, rate=loop_sr, input=True, input_device_index=loop["index"],
                   frames_per_buffer=CHUNK, stream_callback=cb(q_rem, loop_ch))
    # WASAPI loopback only delivers while something is rendering: keep the output busy with silence
    s_sil = p.open(format=pa.paFloat32, channels=2, rate=int(out["defaultSampleRate"]), output=True,
                   output_device_index=out["index"], frames_per_buffer=CHUNK)
    stop = threading.Event()

    def silence():
        z = np.zeros(CHUNK * 2, dtype=np.float32).tobytes()
        while not stop.is_set():
            s_sil.write(z)

    threading.Thread(target=silence, daemon=True).start()

    t0 = time.time()
    how = "press Enter to stop" if wait_enter else f"stops after {max_seconds:.0f}s"
    if silence_stop:
        how += f", or after {silence_stop:.0f}s of silence once the call has been heard"
    log(f"recording… {how}")
    if wait_enter:
        threading.Thread(target=lambda: (sys.stdin.readline(), stop.set()), daemon=True).start()
    while not stop.is_set() and time.time() - t0 < max_seconds:
        if silence_stop and level["heard"] and time.time() - level["last_loud"] > silence_stop:
            log("silence — stopping")
            break
        time.sleep(0.2)
    stop.set()
    for s in (s_mic, s_rem):
        s.stop_stream()
        s.close()
    s_sil.close()
    p.terminate()

    def drain(q, ch):
        bufs = []
        while not q.empty():
            bufs.append(np.frombuffer(q.get(), dtype=np.float32))
        x = np.concatenate(bufs) if bufs else np.zeros(0, dtype=np.float32)
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x

    m = drain(q_mic, 1)
    r = drain(q_rem, loop_ch)
    m = _resample(m[:, None], mic_sr, SR)[:, 0] if len(m) else m
    r = _resample(r[:, None], loop_sr, SR)[:, 0] if len(r) else r
    n = max(len(m), len(r))
    m = np.pad(m, (0, n - len(m)))
    r = np.pad(r, (0, n - len(r)))
    stereo = np.stack([m, r], axis=1).astype(np.float32)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or time.strftime("call_%Y%m%d_%H%M%S")
    tmp = out_dir / f".{name}.part"
    final = out_dir / f"{name}.wav"
    sf.write(str(tmp), stereo, SR, subtype="PCM_16", format="WAV")
    tmp.replace(final)  # appears in a watched folder only once complete
    log(f"saved {final}  {n / SR:.1f}s   mic {_dbfs(m):.0f} dBFS   remote {_dbfs(r):.0f} dBFS")
    if _dbfs(r) < -60:
        log("remote channel is silent: was the call audio playing through the default speakers?")
    return final


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/inbox")
    ap.add_argument("--name", help="file name without .wav (default call_<timestamp>)")
    ap.add_argument("--max-seconds", type=float, default=3600)
    ap.add_argument("--no-wait", action="store_true", help="do not wait for Enter; stop at --max-seconds")
    ap.add_argument("--silence", type=float, default=0, help="also stop after this many seconds of silence")
    a = ap.parse_args()
    record(a.out, a.name, a.max_seconds, not a.no_wait, a.silence)
