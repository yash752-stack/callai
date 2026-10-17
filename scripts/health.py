"""Machine-health watchdog for long unattended runs.

    python scripts/health.py            # logs every 2 min to out/health.log, pauses the jobs when unsafe

What it reads (no admin needed): CPU load, CPU clock and "% processor performance" (a sustained
drop under load = thermal throttling), memory, disk free, battery / AC. CPU temperature via the
ACPI thermal zone when the process has permission (admin), otherwise reported as n/a.

What it does: if free memory stays under 0.5 GB, free disk under 5 GB, the battery is discharging
below 25 %, or performance stays below 55 % of nominal while the CPU is busy (throttling), it
SUSPENDS the experiment processes (llama-server + the runner's python) and resumes them once
readings are healthy again for two checks. Every event is logged.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "out" / "health.log"
INTERVAL = 120
JOB_MARKERS = ("llama-server", "experiments.py", "resegregate.py", "run_batch.py", "train_clf.py",
               "voice_embed_all.py", "build_asr_ft_data.py", "export_hinglish.py", "build_lexicon.py", "build_turns.py")
HEAVY_MARKERS = ("train_clf.py", "run_batch.py")  # CPU-heavy jobs suspended while on battery


def temps() -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature | "
                              "ForEach-Object { [math]::Round(($_.CurrentTemperature/10)-273.15,0) }"],
                             capture_output=True, text=True, timeout=20)
        vals = [v for v in out.stdout.split() if v.strip("-").isdigit()]
        return "/".join(vals) + "C" if vals else "n/a"
    except Exception:
        return "n/a"


def perf() -> tuple[float, float]:
    """(% processor performance, % processor time) from the Windows counters."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-Counter '\\Processor Information(_Total)\\% Processor Performance',"
                              "'\\Processor(_Total)\\% Processor Time').CounterSamples | ForEach-Object { $_.CookedValue }"],
                             capture_output=True, text=True, timeout=30)
        a, b = [float(x) for x in out.stdout.split()[:2]]
        return a, b
    except Exception:
        return -1.0, psutil.cpu_percent(interval=1)


STALL_TICKS = 8  # 10 min with a busy slot and no progress = hung (seen after lid-close sleep: Vulkan work never resumes)
_stall = {"sig": None, "ticks": 0}


def llm_stalled() -> str | None:
    """Poll llama-server /slots; a processing slot whose state has not changed for STALL_TICKS ticks is hung."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/slots", timeout=10) as r:
            slots = json.load(r)
    except Exception:
        _stall.update(sig=None, ticks=0)
        return None
    busy = [s for s in slots if s.get("is_processing")]
    if not busy:
        _stall.update(sig=None, ticks=0)
        return None
    # only fields that must advance while work is happening: a changing timestamp elsewhere in the
    # response used to mask a real stall (seen 27 Sep: server wedged 8 h, detector never fired)
    def _progress(s):
        nt = s.get("next_token") or {}
        return {"id": s.get("id"), "n_past": s.get("n_past"), "n_prompt_tokens": s.get("n_prompt_tokens"),
                "n_decoded": nt.get("n_decoded") if isinstance(nt, dict) else None}

    sig = json.dumps([_progress(s) for s in busy], sort_keys=True)
    if sig == _stall["sig"]:
        _stall["ticks"] += 1
    else:
        _stall.update(sig=sig, ticks=0)
    if _stall["ticks"] >= STALL_TICKS:
        _stall.update(sig=None, ticks=0)
        return f"{len(busy)} busy slot(s) unchanged for {STALL_TICKS * INTERVAL // 60} min"
    return None


def job_procs(markers=JOB_MARKERS) -> list[psutil.Process]:
    procs = []
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if any(m in cmd for m in markers) and "health.py" not in cmd:
                procs.append(p)
        except Exception:
            pass
    return procs


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    paused = False
    heavy_paused = False
    bad_streak = 0
    good_streak = 0
    log("watchdog started")
    while True:
        vm = psutil.virtual_memory()
        free_gb = vm.available / 2**30
        disk_gb = shutil.disk_usage(str(ROOT)).free / 2**30
        bat = psutil.sensors_battery()
        on_ac = bat.power_plugged if bat else True
        bat_pct = bat.percent if bat else 100
        pp, pt = perf()
        t = temps()
        reasons = []
        warn_only = []
        if free_gb < 0.5:  # a paused job still holds its memory, so pausing cannot relieve this: warn, do not pause
            warn_only.append(f"memory {free_gb:.1f} GB free (paging)")
        if disk_gb < 5:
            reasons.append(f"disk {disk_gb:.0f} GB free")
        if not on_ac and bat_pct < 25:
            reasons.append(f"battery {bat_pct:.0f}% on battery")
        if pp >= 0 and pt > 40 and pp < 55:
            reasons.append(f"throttling: perf {pp:.0f}% at {pt:.0f}% load")
        try:
            hot = max(int(x) for x in t.rstrip("C").split("/")) if t != "n/a" else None
        except ValueError:
            hot = None
        if hot is not None and hot >= 95:
            reasons.append(f"temperature {hot} C")
        line = (f"cpu {pt:.0f}%  perf {pp:.0f}%  temp {t}  mem free {free_gb:.1f} GB  disk {disk_gb:.0f} GB  "
                f"{'AC' if on_ac else 'BATTERY'} {bat_pct:.0f}%  jobs {len(job_procs())}"
                + (f"  paused" if paused else "") + (f"  WARN {'; '.join(reasons + warn_only)}" if (reasons or warn_only) else ""))
        log(line)
        stall = None if paused else llm_stalled()
        if stall:
            log(f"LLM server stalled ({stall}): killing llama-server so the runner restarts it")
            for p in job_procs(("llama-server",)):
                try:
                    p.kill()
                except Exception:
                    pass
        # on battery: park the CPU-heavy jobs, keep the LLM queue; resume them on mains
        if not on_ac and not heavy_paused:
            for p in job_procs(HEAVY_MARKERS):
                try:
                    p.suspend()
                except Exception:
                    pass
            heavy_paused = True
            log("on battery: suspended heavy jobs (training / transcription)")
        elif on_ac and heavy_paused and not paused:
            for p in job_procs(HEAVY_MARKERS):
                try:
                    p.resume()
                except Exception:
                    pass
            heavy_paused = False
            log("on mains: resumed heavy jobs")
        if reasons:
            bad_streak += 1
            good_streak = 0
        else:
            good_streak += 1
            bad_streak = 0
        if not paused and bad_streak >= 2:
            for p in job_procs():
                try:
                    p.suspend()
                except Exception:
                    pass
            paused = True
            log("PAUSED experiment processes: " + "; ".join(reasons))
        elif paused and good_streak >= 2:
            for p in job_procs():
                try:
                    p.resume()
                except Exception:
                    pass
            paused = False
            log("resumed experiment processes")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
