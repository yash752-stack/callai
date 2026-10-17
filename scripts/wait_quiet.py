"""Exit 0 when the laptop is on AC power and none of this project's CPU-heavy jobs are running; else exit 1.
Used by watchers that time things (a benchmark on a busy or battery-throttled laptop measures the wrong thing).

    python scripts/wait_quiet.py && <timed job>
"""
import sys
from pathlib import Path

import psutil

HEAVY = ("voice_embed_all.py", "test_loop_fallback.py", "export_hinglish.py", "export_whisper_ft.py",
         "repair_loops.py", "build_lexicon.py", "build_turns.py", "voice_role_model.py", "agent_voice_turns.py")
log = Path(__file__).resolve().parent.parent / "out/health.log"
last = log.read_text(encoding="utf-8").strip().splitlines()[-1] if log.exists() else ""
on_ac = " AC " in last
busy = [k for p in psutil.process_iter(["cmdline"]) for k in HEAVY if k in " ".join(p.info["cmdline"] or [])]
sys.exit(0 if on_ac and not busy else 1)
