"""Generate kaggle/callai_pipeline.ipynb from the cells below (run locally, then push)."""

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(r"""
# callai — recording → transcript → issue / sub-issue → answer

One notebook, one free T4. Runs the ConnectView batch (segregate only) or the OTR flow
(segregate + Hinglish answer), then opens an upload UI.

**Before Run All:** Settings → Accelerator **GPU T4 x2** (one is enough; two lets the
UI keep both models resident) · Internet **ON** · attach the `callai-src` dataset.
""")

code(r"""
# ============================== CONFIG ==============================
PRODUCT     = 'otr'          # 'otr' = segregate + answer · 'connectview' = segregate only  (products/<name>/)
N_FILES     = 120            # recordings to pull from Drive this run (0 = all 1,858)
ASR         = 'qwen'         # 'qwen' (Qwen3-ASR-1.7B, wins the bench on Hinglish) · 'whisper' (large-v3-turbo)
BENCH_ASR   = False          # transcribe the first BENCH_N files with BOTH backends and print side by side
BENCH_N     = 8
LLM_MODEL   = 'Qwen/Qwen3-4B-Instruct-2507'
import os
LAUNCH_UI   = os.environ.get('KAGGLE_KERNEL_RUN_TYPE') == 'Interactive'   # UI only when you run it by hand; a background/API run skips it
TTS         = False          # IndicF5 spoken answer in the UI (needs a reference clip; see the TTS cell)

DRIVE_FOLDER_ID = '1m4R4BcuBynaZwQc3GzYcVte7gArc_Ymn'   # ConnectView recordings (public)
""")

md("## 1. Environment")

code(r"""
import subprocess, sys, os, json, time, glob, shutil
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'   # before torch touches CUDA
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'],
                     capture_output=True, text=True).stdout or 'NO GPU')
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
""")

md("""
## 2. Dependencies
Nothing heavy: faster-whisper (CTranslate2), qwen-asr, gradio. Kaggle's torch/transformers are
left alone unless transformers is older than Qwen3 needs.
""")

code(r"""
%%capture --no-stderr
!pip install -q faster-whisper gdown gradio soundfile pyyaml
!pip install -q qwen-asr
import transformers, importlib
from packaging.version import Version
if Version(transformers.__version__) < Version('4.51'):
    !pip install -q -U 'transformers>=4.51'
""")

md("## 3. Source (from the `callai-src` dataset)")

code(r"""
print('inputs:', [str(p) for p in Path('/kaggle/input').glob('*/*')][:20])
SRC = None
for tax_file in Path('/kaggle/input').rglob('taxonomy.yaml'):     # unzipped dataset
    SRC = tax_file.parent; break
WORK = Path('/kaggle/working/callai'); shutil.rmtree(WORK, ignore_errors=True)
if SRC:
    shutil.copytree(SRC, WORK)
else:                                                             # zip left as-is
    zips = list(Path('/kaggle/input').rglob('callai-src*.zip'))
    assert zips, 'attach the callai-src dataset (Add Input → Your Datasets → callai-src)'
    shutil.unpack_archive(str(zips[0]), str(WORK))
sys.path.insert(0, str(WORK)); os.chdir(WORK)
import callai; print('callai', callai.__version__, '@', WORK)
from callai import Pipeline, PipelineConfig
from callai.taxonomy import Taxonomy
tax = Taxonomy.load(f'products/{PRODUCT}/taxonomy.yaml'); print(len(tax.issues), 'issues,', len(tax.by_sub), 'sub-issues')
""")

md("## 4. Recordings (public Drive folder → `/kaggle/working/recordings`)")

code(r"""
import gdown
from concurrent.futures import ThreadPoolExecutor
REC = Path('/kaggle/tmp/recordings'); REC.mkdir(parents=True, exist_ok=True)   # /kaggle/tmp is not an output
from types import SimpleNamespace
# manifest.json (all 1,858 ids) ships with the source: gdown's folder listing caps at 50 on Kaggle
man = json.load(open(next(Path('/kaggle/input').rglob('manifest.json'))))
files = sorted((SimpleNamespace(id=m['id'], path=m['name']) for m in man), key=lambda f: f.path)
if N_FILES: files = files[:N_FILES]
import requests
def fetch(f):
    out = REC / Path(f.path).name
    if out.exists() and out.stat().st_size > 0:
        return out
    # plain download; gdown's shared cookie jar corrupts under threads
    r = requests.get('https://drive.google.com/uc', params={'id': f.id, 'export': 'download'}, timeout=120)
    if r.ok and r.content[:4] == b'RIFF':
        out.write_bytes(r.content)
    else:
        try:
            gdown.download(id=f.id, output=str(out), quiet=True, use_cookies=False)
        except Exception as e:
            print('skip', f.path, e)
    return out
t0 = time.time()
with ThreadPoolExecutor(8) as ex: paths = list(ex.map(fetch, files))
paths = sorted(p for p in paths if p.exists())
print(len(paths), 'recordings in', f'{time.time()-t0:.0f}s')
""")

md("""
## 5. ASR bench — Whisper vs Qwen3-ASR on the same calls
Both transcripts printed side by side with timings. Judge by ear against the audio; the winner
goes into `ASR` above for the batch.
""")

code(r"""
bench = {}
if BENCH_ASR:
    from callai import asr as ASRm, audio as A, dialogue as D
    sample = paths[:BENCH_N]
    for kind in ('whisper', 'qwen'):
        try:
            m = ASRm.make_asr(kind)
        except Exception as e:
            print(f'[{kind}] failed to load: {e}'); continue
        for p in sample:
            aud = A.load(p); res = m.transcribe(aud)
            bench.setdefault(p.name, {})[kind] = {'dialogue': D.build(res), 'seconds': round(res.seconds,1),
                                                  'words': D.word_count(res), 'duration': round(aud.duration,1)}
        del m; import gc; gc.collect(); torch.cuda.empty_cache()
    for name, b in bench.items():
        print('='*100); print(name, '·', next(iter(b.values()))['duration'], 's')
        for kind, r in b.items():
            print(f'--- {kind}  ({r["seconds"]}s, {r["words"]} words)'); print(r['dialogue'])
    json.dump(bench, open('/kaggle/working/asr_bench.json','w'), ensure_ascii=False, indent=1)
""")

md("""
## 6. Batch: transcribe every file, drop the ASR model, load the LLM, segregate (+ answer)
Writes `/kaggle/working/out/results.csv` and `results.jsonl`.
""")

code(r"""
cfg = PipelineConfig(product=PRODUCT, asr=ASR, llm='hf', llm_kwargs={'model': LLM_MODEL, 'batch_size': 3})
pipe = Pipeline(cfg)
rows = pipe.run_many(paths, out_dir='/kaggle/working/out', free_asr=True)
from collections import Counter
c = Counter((r.get('segregation') or {}).get('sub_issue','?') for r in rows)
print('\nsub_issue counts'); [print(f'{v:5d}  {k}') for k,v in c.most_common()]
print('needs review:', sum(1 for r in rows if (r.get('segregation') or {}).get('needs_review')), '/', len(rows))
""")

code(r"""
# a few examples end to end
for r in rows[:6]:
    s = r.get('segregation', {})
    print('='*100); print(r['file'], '·', r['duration_s'], 's ·', r['words'], 'words')
    print(r['dialogue'][:600])
    print(f"\n→ {s.get('issue_name')} / {s.get('sub_issue_name')}  conf {s.get('confidence')}  review={s.get('needs_review')}")
    print('  summary :', s.get('summary')); print('  evidence:', s.get('evidence'))
    if r.get('response'): print('  answer  :', r['response']['text'])
""")

md("""
## 7. (optional) Spoken answer — IndicF5
Needs a 5–10 s clean reference clip of one voice plus its transcript. The cell cuts the
longest single-speaker stretch from the batch and uses its transcript; swap in a studio clip later.
""")

code(r"""
if TTS and PRODUCT == 'otr':
    !pip install -q git+https://github.com/ai4bharat/IndicF5.git
    import soundfile as sf, numpy as np
    from callai import audio as A
    best = None
    for r in rows:
        for s in r.get('segments', []):
            L = s['end'] - s['start']
            if 5 <= L <= 10 and len(s['text'].split()) >= 8 and (best is None or L > best[0]):
                best = (L, r['path'], s)
    assert best, 'no clean 5-10 s utterance found; set tts_ref_audio manually'
    _, p, s = best
    aud = A.load(p); ch = aud.channels[s['channel']]
    ref = '/kaggle/working/tts_ref.wav'
    sf.write(ref, A.slice_audio(ch, s['start'], s['end']), aud.sr)
    pipe.cfg.tts, pipe.cfg.tts_ref_audio, pipe.cfg.tts_ref_text = True, ref, s['text']
    print('reference:', p, s['text'])
""")

md("""
## 8. Upload UI
Public Gradio link (`share=True`). Upload any call recording → transcript, segregation, answer.
The cell blocks while the UI is up; stop it to finish the notebook.
""")

code(r"""
if LAUNCH_UI:
    sys.argv = ['app']
    from app import build_app
    build_app(pipe).launch(share=True)
""")


def main():
    nb = {
        "cells": [
            {"cell_type": t, "id": f"c{n}", "metadata": {}, "source": s.splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if t == "code" else {})}
            for n, (t, s) in enumerate(CELLS)
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).parent / "callai_pipeline.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, len(CELLS), "cells")


if __name__ == "__main__":
    main()
