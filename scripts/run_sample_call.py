"""Run the portal package (out/portal_pkg/CallAI_OTR) on sample/sample_call.wav and save every stage's output:
segments with timestamps, AGENT/CANDIDATE transcript, the portal fields, and timings.
    python scripts/run_sample_call.py   (needs an OpenAI-compatible Qwen3-4B server: CALLAI_LLM_URL, default :8085)
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("CALLAI_LLM_URL", "http://127.0.0.1:8085/v1")
os.environ.setdefault("OTR_LLM_SLOTS", "1")
sys.path.insert(0, str(ROOT / "out/portal_pkg/CallAI_OTR"))
import otr_pipeline as op  # noqa: E402

wav = ROOT / "sample/sample_call.wav"
p = op.OTRPipeline()
t0 = time.time(); rows = p.transcribe_many([wav]); t_asr = time.time() - t0
t1 = time.time(); out = p.analyse_many([dict(rows[0])])[0]; t_llm = time.time() - t1
r = rows[0]
res = {"device": p.dev, "timings_s": {"transcribe+roles": round(t_asr, 1), "categorise+QA": round(t_llm, 1)},
       "duration_s": r["duration_s"], "speech_s": r["speech_s"],
       "segments": [{k: s[k] for k in ("start", "end", "text")} for s in r["segments"]],
       "transcript": r["transcript"], "portal_fields": {k: v for k, v in out.items() if k != "Transcription"}}
(ROOT / "sample/sample_output.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
(ROOT / "sample/sample_transcript.txt").write_text(r["transcript"] + "\n", encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
