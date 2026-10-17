# CallAI

Speech analytics for exam helplines. A recording goes in; the portal's columns come out: a transcript with
**AGENT / CANDIDATE** turns, **Call Category** and **Sub-Category**, **Agent Score**, **Call Resolved**,
**AI Insight**, **Summary**, **Language** and **Audio Rating**. Built for the UPESSC One Time Registration (OTR)
helpline (Hindi / Hinglish) and tuned to answer the way the portal's Gemini integration does, while running on
one GPU you control with open models.

Listen to a synthetic sample call and see what the system made of it: [`sample/`](sample/).
How every number is computed, measured and priced: [`docs/MATHS.md`](docs/MATHS.md).

```
recording (8 kHz)
  ─► Silero VAD            speech segments (≤ 25 s, ~ one speaker turn each)
  ─► Whisper-turbo (fine-tuned on Gemini's transcripts)       text per segment        24.1% WER vs Gemini
  ─► speaker roles         words + voice features + Viterbi  AGENT / CANDIDATE        80.6% of words agree
  ─► category classifier   TF-IDF SVM + bge-m3 + nearest calls, boosted re-ranker    79.1% / 53.2% agree
  ─► Qwen3-4B (llama.cpp)  5-item agent rubric, resolved, insight, summary           Agent Score calibrated to Gemini
  ─► portal columns        JSON (HTTP API) or the portal's Excel export layout
```

## Repository layout

| path | what |
|---|---|
| `callai/` | the library: audio + VAD, ASR, loop collapse, speaker roles (`turns2.py`), category classifier (`gemini_cls.py`), LLM client, retrieval, romaniser / Devanagari, TTS |
| `scripts/portal_pkg/` | the deployable package: `otr_pipeline.py`, `serve.py` (HTTP API), `run_batch.py` (call reports), `setup.py`, `build_package.py`, its own README |
| `scripts/train_gemini_cls.py`, `build_turns_v2.py`, `fit_agent_score.py`, `score_whisper_ft.py` | training and evaluation |
| `scripts/make_sample_call.py`, `run_sample_call.py` | build the synthetic sample call with TTS and run the package on it |
| `scripts/tts_server.py`, `agent_demo.py` | voice bot: Piper Pratham voice service and the live demo |
| `kaggle/build_*.py` | notebook builders for GPU jobs on Kaggle (Whisper fine-tune, per-segment features, classifier, package tests) |
| `products/otr/` | taxonomy (5 categories / 196 sub-categories), approved answers (`playbooks.yaml`), prompts, Devanagari lexicon |
| `products/connectview/` | a second product (exam-centre control-room calls) on the same library |
| `docs/` | `MATHS.md` (models, accuracy, cost, TTS) |
| `sample/` | a synthetic 63-second call, its script, our transcript and the full output |

Not in the repository, on purpose: call recordings, transcripts and labels (callers' personal data), model
weights, and run outputs. `.gitignore` is an allowlist so they cannot be committed by accident.

## Run the package

The deployable package is assembled by `python scripts/portal_pkg/build_package.py` (needs the model weights);
its README covers setup on a GPU server (`setup.py` downloads llama.cpp, Qwen3-4B and bge-m3), the HTTP API
(`POST /process`, `POST /process_batch`, `GET /health`), batch processing of a portal call report, every output
field and the limits.

## Results in one table

| part | trained on | tested on (held out) | agreement with Gemini |
|---|---:|---:|---|
| transcription | 4,183 calls (111 h) | 300 calls | 24.1% word error rate |
| speaker roles | 2,000 calls | 300 calls | 80.6% of words |
| category / sub-category | 7,201 calls | 631 later calls | 79.1% / 53.2% (previous LLM approach: 75.9% / 35.3%) |
| Agent Score | 629 calls | cross-validated | 49% exact, 91% within one point |

Cost on one T4 GPU (AWS g4dn.xlarge): about 6 calls per minute end to end, about ₹0.13 per call. Details and
the monthly cost for 27,000 calls in [`docs/MATHS.md`](docs/MATHS.md#7-cost).
