"""Kaggle kernel: re-transcribe held-out OTR test calls with two chunking variants, one per T4.
GPU0: CALLAI_CHUNKING=gentle (merge <1 s gaps, 300 ms pad, softer VAD); GPU1: CALLAI_CHUNKING=whole (no cuts).
Uses its own dataset yash752/callai-asr-input-chunk so no other running kernel is affected.

    python kaggle/build_chunktest_notebook.py --n 150
    cd kaggle/chunktest && kaggle kernels push -p .
Output: /kaggle/working/asr/{gentle,whole}/transcripts.jsonl (+ timings.json with ASR seconds).
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--slug", default="yash752/callai-otr-asr-chunktest")
ap.add_argument("--dataset", default="yash752/callai-asr-input-chunk")
a = ap.parse_args()

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(f"# callai: chunking test on {a.n} held-out OTR calls (gentle vs whole-call), one variant per T4")
code(f"N = {a.n}")
code(r"""
import subprocess, sys, os, json, time, shutil
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout)
T0 = time.time()
""")
code(r"""
%%capture --no-stderr
!pip install -q "transformers==4.57.6" qwen-asr silero-vad soundfile pyyaml httpx
""")
code(r"""
WORK = Path('/kaggle/working/callai_src'); shutil.rmtree(WORK, ignore_errors=True)
zips = list(Path('/kaggle/input').rglob('callai-src*.zip'))
if zips:
    shutil.unpack_archive(str(zips[0]), str(WORK))
else:
    inits = list(Path('/kaggle/input').rglob('callai/__init__.py'))
    shutil.copytree(inits[0].parent.parent, WORK)
assert 'CALLAI_CHUNKING' in (WORK / 'callai/audio.py').read_text(), 'source without the chunking switch'
print('source ok:', sorted(p.name for p in WORK.iterdir())[:12])
""")
code(r"""
import pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
rec = pd.read_csv(next(Path('/kaggle/input').rglob('otr_recordings.csv')))
sel = rec[rec['set'] == 'test'].sort_values('file').head(N)
print(len(sel), 'calls | audio hours', round(sel.duration_s.sum() / 3600, 2))
TMP = Path('/kaggle/tmp/rec'); TMP.mkdir(parents=True, exist_ok=True)
def fetch(row):
    p = TMP / f"{row.file}.wav"
    if p.exists() and p.stat().st_size > 1000: return p
    for _ in range(3):
        try:
            r = requests.get(row.url, timeout=120); r.raise_for_status(); p.write_bytes(r.content); return p
        except Exception as e:
            time.sleep(2)
    return None
with ThreadPoolExecutor(8) as ex:
    paths = [str(p) for p in ex.map(fetch, sel.itertuples()) if p is not None]
print(len(paths), 'downloaded')
Path('/kaggle/tmp/paths.json').write_text(json.dumps(paths))
""")
code(r"""
WORKER = WORK / 'chunk_worker.py'
WORKER.write_text('''
import sys, json, os, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from callai import Pipeline, PipelineConfig
paths = [Path(p) for p in json.loads(Path(sys.argv[2]).read_text())]
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
Pipeline(PipelineConfig(product="otr", asr="qwen", llm="llama")).run_many(paths, out_dir=out, asr_only=True, log_every=30)
(out / "wall.json").write_text(json.dumps({"mode": os.environ.get("CALLAI_CHUNKING"), "seconds": time.time() - t0, "calls": len(paths)}))
''')
procs = []
for gi, mode in enumerate(['gentle', 'whole']):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gi), CALLAI_CHUNKING=mode, PYTHONUNBUFFERED='1')
    procs.append(subprocess.Popen([sys.executable, str(WORKER), str(WORK), '/kaggle/tmp/paths.json', f'/kaggle/working/asr/{mode}'],
                                  env=env, stdout=open(f'/kaggle/working/worker_{mode}.log', 'w'), stderr=subprocess.STDOUT))
for p in procs: p.wait()
print('return codes', [p.returncode for p in procs], f'{(time.time()-T0)/60:.0f} min')
for mode in ['gentle', 'whole']:
    f = Path(f'/kaggle/working/asr/{mode}/transcripts.jsonl')
    rows = [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()] if f.exists() else []
    w = Path(f'/kaggle/working/asr/{mode}/wall.json')
    print(mode, len(rows), 'rows | errors', sum(1 for r in rows if r.get('error')), '|', w.read_text() if w.exists() else 'no wall.json')
    print(open(f'/kaggle/working/worker_{mode}.log').read()[-800:])
for junk in Path('/kaggle/working/asr').rglob('audio'): shutil.rmtree(junk, ignore_errors=True)
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "chunktest"
out.mkdir(exist_ok=True)
(out / "callai_chunktest.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": a.slug, "title": a.slug.split("/")[1], "code_file": "callai_chunktest.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
    "enable_internet": "true", "dataset_sources": [a.dataset], "competition_sources": [], "kernel_sources": [],
    "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_chunktest.ipynb", len(CELLS), "cells")
