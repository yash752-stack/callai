"""Hold a Windows power request so the machine cannot enter Modern Standby while jobs are running.

Modern Standby (S0ix) ignores `powercfg /change standby-timeout-* 0`: the screen going off still suspends
the system and drops the network. A continuous ES_SYSTEM_REQUIRED execution-state request prevents that
without administrator rights. The screen is still allowed to switch off.

    python scripts/stay_awake.py            # runs until killed
"""
import ctypes
import time
from pathlib import Path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040

k = ctypes.windll.kernel32
LOG = Path(__file__).resolve().parent.parent / "out" / "health.log"


def log(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M") + " " + msg
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


state = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
if not k.SetThreadExecutionState(state):        # away mode is not available on every platform
    state = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    k.SetThreadExecutionState(state)
    log("stay_awake: system-required hold (away mode unavailable)")
else:
    log("stay_awake: system-required + away-mode hold active; the screen may still switch off")

try:
    while True:                                 # re-assert: some drivers clear the flag on resume
        k.SetThreadExecutionState(state)
        time.sleep(30)
except KeyboardInterrupt:
    k.SetThreadExecutionState(ES_CONTINUOUS)
    log("stay_awake: released")
