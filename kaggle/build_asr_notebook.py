"""Generate kaggle/asr/callai_otr_asr.ipynb: transcribe OTR recordings with our own ASR (Qwen3-ASR-1.7B) on a Kaggle GPU.

    python kaggle/build_asr_notebook.py --sets test,pool_human --slug callai-otr-asr-a
    python kaggle/build_asr_notebook.py --sets other --start 0 --end 3300 --slug callai-otr-asr-b

Then:  cd kaggle/asr && kaggle kernels push -p .
Output (kernel output files): asr/<set>/transcripts.jsonl — same schema as the local pipeline (file, dialogue, words, duration_s, asr_backend).
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--sets", default="test,pool_human")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=0)
ap.add_argument("--slug", default="callai-otr-asr-a")
ap.add_argument("--max-minutes", type=int, default=640)
ap.add_argument("--owner", default="yashchaudhary752002", help="Kaggle account that owns the kernel")
ap.add_argument("--datasets", default="yashchaudhary752002/callai-src,yashchaudhary752002/callai-otr-data",
                help="comma-separated dataset refs to attach")
a = ap.parse_args()

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(f"# callai — OTR recordings → our ASR transcripts (`{a.slug}`)\nSets: `{a.sets}` slice [{a.start}:{a.end or 'end'}]. Same Qwen3-ASR + Silero VAD chunking as the local pipeline, so these transcripts are what production will see.")

code(f"""
SETS = {a.sets.split(',')!r}      # from otr_recordings.csv: test | pool_human | other
START, END = {a.start}, {a.end}          # slice within the selected sets (0 = to the end)
MAX_MINUTES = {a.max_minutes}            # stop cleanly before Kaggle's 12 h limit
CHUNK = 300                       # files per download+transcribe round (audio deleted after each round)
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
!pip install -q "transformers==4.57.6" qwen-asr silero-vad soundfile pyyaml httpx
""")

code(r"""
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
import transformers; print('transformers', transformers.__version__)
SRC = None
for tax_file in Path('/kaggle/input').rglob('taxonomy.yaml'):
    if 'callai-src' in str(tax_file) or 'products' in str(tax_file):
        SRC = tax_file.parent.parent.parent if tax_file.parent.parent.name == 'products' else None
        if SRC: break
WORK = Path('/kaggle/working/callai_src'); shutil.rmtree(WORK, ignore_errors=True)
zips = list(Path('/kaggle/input').rglob('callai-src*.zip'))
if zips:
    shutil.unpack_archive(str(zips[0]), str(WORK))
elif SRC:
    shutil.copytree(SRC, WORK)
else:
    raise SystemExit('attach the callai-src dataset')
sys.path.insert(0, str(WORK)); os.chdir(WORK)
from callai import Pipeline, PipelineConfig
print('callai loaded from', WORK)
""")

code(r"""
import pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
rec = pd.read_csv(next(Path('/kaggle/input').rglob('otr_recordings.csv')))
sel = rec[rec['set'].isin(SETS)].sort_values(['set', 'file']).reset_index(drop=True)
sel = sel.iloc[START:END or len(sel)]
print(len(sel), 'recordings selected', sel['set'].value_counts().to_dict(), '| audio hours', round(sel.duration_s.sum() / 3600, 1))
OUT = Path('/kaggle/working/asr'); OUT.mkdir(exist_ok=True)
TMP = Path('/kaggle/tmp/rec'); TMP.mkdir(parents=True, exist_ok=True)

def fetch(row):
    p = TMP / f"{row.file}.wav"
    if p.exists() and p.stat().st_size > 1000:
        return p
    for attempt in range(3):
        try:
            r = requests.get(row.url, timeout=120); r.raise_for_status()
            p.write_bytes(r.content); return p
        except Exception as e:
            err = e; time.sleep(2)
    print('download failed', row.file, err); return None
""")

code(r"""
# two T4s -> two ASR workers (one per GPU); a session-hour costs the same, throughput doubles
WORKER = WORK / 'asr_worker.py'
WORKER.write_text(r'''
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from callai import Pipeline, PipelineConfig
paths = [Path(p) for p in json.loads(Path(sys.argv[2]).read_text())]
pipe = Pipeline(PipelineConfig(product='otr', asr='qwen', llm='llama'))
pipe.run_many(paths, out_dir=Path(sys.argv[3]), asr_only=True, log_every=60)
''')
import subprocess as sp
def run_round(paths, out_dir, rnd):
    procs = []
    for gi, half in enumerate([paths[0::2], paths[1::2]]):
        if not half: continue
        lst = Path(f'/kaggle/tmp/list_{rnd}_{gi}.json'); lst.write_text(json.dumps([str(p) for p in half]))
        od = out_dir / f'r{rnd}_w{gi}'; od.mkdir(exist_ok=True)   # one dir per round: run_many rewrites transcripts.jsonl with only the paths it was given
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gi), PYTHONUNBUFFERED='1')
        procs.append(sp.Popen([sys.executable, str(WORKER), str(WORK), str(lst), str(od)], env=env,
                              stdout=open(f'/kaggle/working/worker_{gi}.log', 'a'), stderr=sp.STDOUT))
    for pr in procs: pr.wait()
    return [pr.returncode for pr in procs]
done_total = 0
stop = False
for set_name, grp in sel.groupby('set', sort=False):
    out_dir = OUT / set_name; out_dir.mkdir(exist_ok=True)
    rows = list(grp.itertuples())
    for i in range(0, len(rows), CHUNK):
        if (time.time() - T0) / 60 > MAX_MINUTES:
            print('time budget reached, stopping cleanly'); stop = True; break
        chunk = rows[i:i + CHUNK]
        with ThreadPoolExecutor(8) as ex:
            paths = [p for p in ex.map(fetch, chunk) if p is not None]
        t1 = time.time()
        rc = run_round(paths, out_dir, i // CHUNK)
        done_total += len(paths)
        print(f"[{set_name}] round {i // CHUNK}: {len(paths)} files in {time.time()-t1:.0f}s rc={rc} | {done_total} done | elapsed {(time.time()-T0)/60:.0f} min", flush=True)
        for p in paths: p.unlink(missing_ok=True)
    merged, seen = [], set()
    for f in sorted(out_dir.glob('r*_w*/transcripts.jsonl')):
        for l in f.read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l)
                if r['file'] not in seen:
                    seen.add(r['file']); merged.append(r)
    (out_dir / 'transcripts.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + chr(10) for r in merged), encoding='utf-8')
    print(f'[{set_name}] merged {len(merged)} transcripts', flush=True)
    if stop: break
print('finished', done_total, 'files;', f'{(time.time()-T0)/60:.0f} min total')
print(open('/kaggle/working/worker_0.log').read()[-1200:])
""")

code(r"""
for p in sorted(OUT.rglob('transcripts.jsonl')):
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    err = sum(1 for r in rows if r.get('error'))
    words = sum(r.get('words', 0) for r in rows)
    print(p.parent.name, len(rows), 'rows,', err, 'errors,', words, 'words')
    for r in rows[:2]: print('  ', r['file'], '|', r['dialogue'][:160].replace(chr(10), ' '))
for junk in OUT.rglob('audio'): shutil.rmtree(junk, ignore_errors=True)
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "asr"
out.mkdir(exist_ok=True)
(out / "callai_otr_asr.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": "callai_otr_asr.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
    "enable_tpu": "false", "enable_internet": "true",
    "dataset_sources": a.datasets.split(","),
    "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_otr_asr.ipynb", len(CELLS), "cells; slug", a.slug)
