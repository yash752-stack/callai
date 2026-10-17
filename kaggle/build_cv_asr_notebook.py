"""Generate kaggle/cv_asr/callai_cv_asr.ipynb: transcribe ALL ConnectView recordings (public Drive folder, 1,858 files
listed in manifest.json inside the callai-src dataset) with our own ASR on a Kaggle GPU.

    python kaggle/build_cv_asr_notebook.py [--start 0 --end 0] [--slug callai-cv-asr]
    cd kaggle/cv_asr && kaggle kernels push -p .
Output: asr/connectview/transcripts.jsonl (same schema as the local pipeline).
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=0)
ap.add_argument("--slug", default="callai-cv-asr")
ap.add_argument("--max-minutes", type=int, default=640)
a = ap.parse_args()

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(f"# callai — ConnectView recordings (Drive) → our ASR transcripts (`{a.slug}`)\nAll 1,858 recordings of the public Drive folder, slice [{a.start}:{a.end or 'end'}]. Qwen3-ASR + Silero VAD, identical to the local pipeline.")

code(f"""
START, END = {a.start}, {a.end}
MAX_MINUTES = {a.max_minutes}
CHUNK = 300
DRIVE_FOLDER_ID = '1m4R4BcuBynaZwQc3GzYcVte7gArc_Ymn'
""")

code(r"""
import subprocess, sys, os, json, time, shutil
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout or 'NO GPU')
T0 = time.time()
""")

code(r"""
%%capture --no-stderr
!pip install -q "transformers==4.57.6" qwen-asr silero-vad soundfile pyyaml httpx gdown
""")

code(r"""
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
WORK = Path('/kaggle/working/callai_src'); shutil.rmtree(WORK, ignore_errors=True)
zips = list(Path('/kaggle/input').rglob('callai-src*.zip'))
if zips:
    shutil.unpack_archive(str(zips[0]), str(WORK))
else:  # Kaggle unzips dataset archives: the source root is the folder that holds callai/__init__.py
    inits = list(Path('/kaggle/input').rglob('callai/__init__.py'))
    print('candidates:', inits[:5])
    if not inits:
        print(chr(10).join(str(p) for p in list(Path('/kaggle/input').rglob('*'))[:60])); raise SystemExit('callai source not found')
    shutil.copytree(inits[0].parent.parent, WORK)
print('WORK has:', sorted(p.name for p in WORK.iterdir()))
sys.path.insert(0, str(WORK)); os.chdir(WORK)
from callai import Pipeline, PipelineConfig
man = json.load(open(WORK / 'manifest.json'))
files = sorted(man, key=lambda m: m['name'])[START:END or None]
print('callai loaded;', len(files), 'recordings selected')
""")

code(r"""
import requests, gdown
from concurrent.futures import ThreadPoolExecutor
TMP = Path('/kaggle/tmp/rec'); TMP.mkdir(parents=True, exist_ok=True)
OUT = Path('/kaggle/working/asr/connectview'); OUT.mkdir(parents=True, exist_ok=True)
def fetch(m):
    out = TMP / m['name']
    if out.exists() and out.stat().st_size > 1000: return out
    try:
        r = requests.get('https://drive.google.com/uc', params={'id': m['id'], 'export': 'download'}, timeout=120)
        if r.ok and r.content[:4] == b'RIFF':
            out.write_bytes(r.content); return out
        gdown.download(id=m['id'], output=str(out), quiet=True, use_cookies=False)
        return out if out.exists() and out.stat().st_size > 1000 else None
    except Exception as e:
        print('skip', m['name'], e); return None
""")

code(r"""
# two T4s -> two ASR workers (one per GPU); the session-hour costs the same, throughput doubles
WORKER = WORK / 'asr_worker.py'
WORKER.write_text(r'''
import sys, json, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from callai import Pipeline, PipelineConfig
paths = [Path(p) for p in json.loads(Path(sys.argv[2]).read_text())]
out = Path(sys.argv[3])
pipe = Pipeline(PipelineConfig(product='connectview', asr='qwen', llm='llama'))
pipe.run_many(paths, out_dir=out, asr_only=True, log_every=75)
''')
import subprocess as sp
def run_round(paths, rnd):
    halves = [paths[0::2], paths[1::2]]
    procs = []
    for gi, half in enumerate(halves):
        if not half: continue
        lst = Path(f'/kaggle/tmp/list_{rnd}_{gi}.json'); lst.write_text(json.dumps([str(p) for p in half]))
        od = OUT / f'r{rnd}_w{gi}'; od.mkdir(exist_ok=True)   # one dir per round: run_many rewrites transcripts.jsonl with only the paths it was given
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gi), PYTHONUNBUFFERED='1')
        procs.append(sp.Popen([sys.executable, str(WORKER), str(WORK), str(lst), str(od)], env=env, stdout=open(f'/kaggle/working/worker_{gi}.log', 'a'), stderr=sp.STDOUT))
    for pr in procs: pr.wait()
    return [pr.returncode for pr in procs]
total_files = 0
for i in range(0, len(files), CHUNK):
    if (time.time() - T0) / 60 > MAX_MINUTES:
        print('time budget reached'); break
    chunk = files[i:i + CHUNK]
    with ThreadPoolExecutor(8) as ex:
        paths = [p for p in ex.map(fetch, chunk) if p is not None]
    t1 = time.time()
    rc = run_round(paths, i // CHUNK)
    total_files += len(paths)
    print(f"round {i // CHUNK}: {len(paths)} files in {time.time()-t1:.0f}s rc={rc} | {total_files} done | elapsed {(time.time()-T0)/60:.0f} min", flush=True)
    for p in paths: p.unlink(missing_ok=True)
rows, seen = [], set()
for f in sorted(OUT.glob('r*_w*/transcripts.jsonl')):
    for l in f.read_text(encoding='utf-8').splitlines():
        if l.strip():
            r = json.loads(l)
            if r['file'] not in seen:
                seen.add(r['file']); rows.append(r)
(OUT / 'transcripts.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows), encoding='utf-8')
print('rows', len(rows), '| errors', sum(1 for r in rows if r.get('error')), '| words', sum(r.get('words', 0) for r in rows), '| audio min', round(sum(r.get('duration_s', 0) for r in rows) / 60))
for r in rows[:3]: print('  ', r['file'], '|', r['dialogue'][:140].replace(chr(10), ' '))
print(open('/kaggle/working/worker_0.log').read()[-1500:])
for junk in OUT.rglob('audio'): shutil.rmtree(junk, ignore_errors=True)
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "cv_asr"
out.mkdir(exist_ok=True)
(out / "callai_cv_asr.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"yashchaudhary752002/{a.slug}", "title": a.slug, "code_file": "callai_cv_asr.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
    "enable_tpu": "false", "enable_internet": "true",
    "dataset_sources": ["yashchaudhary752002/callai-src"],
    "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_cv_asr.ipynb", len(CELLS), "cells; slug", a.slug)
