"""Kaggle kernel: install and run the portal package exactly as the developer will (Linux + CUDA GPU).
    python kaggle/build_pkg_test_notebook.py && cd kaggle/pkg_test && kaggle kernels push -p .
Inputs: dataset yash752/callai-portal-pkg (CallAI_OTR_portal_code.zip, auto-extracted), Whisper from kernel
yash752/callai-otr-whisper-ft, recording URLs from dataset yash752/callai-turns-input (test set).
Checks: pip install -r requirements.txt, setup.py (llama.cpp CUDA + Qwen3-4B + bge-m3), batch mode on 8 calls,
serve.py /health + /process + /process_batch. Output: /kaggle/working/pkg_test.json
"""
import json
from pathlib import Path

CELLS = []


def code(s):
    CELLS.append(("code", s.strip("\n")))


code(r"""
import subprocess, sys, os, json, time, shutil
from pathlib import Path
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout[:900])
src = next(p for p in Path('/kaggle/input').rglob('otr_pipeline.py')).parent
PKG = Path('/kaggle/working/CallAI_OTR'); shutil.rmtree(PKG, ignore_errors=True)
shutil.copytree(src, PKG)
model = next(Path('/kaggle/input').rglob('whisper_otr_ft/config.json')).parent
(PKG / 'models').mkdir(exist_ok=True)
os.symlink(model, PKG / 'models' / 'whisper_otr_ft')
print(sorted(p.name for p in PKG.iterdir()))
""")
code(r"""
t = time.time()
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], cwd=PKG, capture_output=True, text=True)
print('pip rc', r.returncode, round(time.time() - t), 's'); print(r.stdout[-1500:], r.stderr[-2500:])
""")
code(r"""
t = time.time()
r = subprocess.run([sys.executable, 'setup.py'], cwd=PKG, capture_output=True, text=True)
print('setup rc', r.returncode, round(time.time() - t), 's'); print(r.stdout[-2000:], r.stderr[-2500:])
""")
code(r"""
import pandas as pd, requests
rec = pd.read_csv(next(q for q in Path('/kaggle/input').rglob('calls.csv') if 'turns-input' in str(q)))
test = rec[rec['set'] == 'test'].head(10)
W = Path('/kaggle/working/wav'); W.mkdir(exist_ok=True)
paths = []
for row in test.itertuples():
    p = W / f'{row.file}.wav'; p.write_bytes(requests.get(row.url, timeout=120).content); paths.append(str(p))
TEST = r'''
import sys, json, time
sys.path.insert(0, ".")
from otr_pipeline import OTRPipeline
paths = json.loads(sys.argv[1])
t = time.time(); p = OTRPipeline()
rows = p.transcribe_many(paths); ta = time.time() - t
p.free_whisper()
out = p.analyse_many(rows); tb = time.time() - t - ta
p.close()
json.dump({"asr_s": ta, "llm_s": tb, "rows": out}, open("/kaggle/working/pkg_batch.json", "w"), ensure_ascii=False, indent=1, default=str)
print("asr", round(ta), "s  llm", round(tb), "s  for", len(paths), "calls")
'''
(PKG / 'pkg_batch_test.py').write_text(TEST)
r = subprocess.run([sys.executable, 'pkg_batch_test.py', json.dumps(paths[:8])], cwd=PKG, capture_output=True, text=True,
                   env=dict(os.environ, OTR_LLM_SLOTS='4'))
print('batch rc', r.returncode); print(r.stdout[-3000:]); print(r.stderr[-3000:])
""")
code(r"""
srv = subprocess.Popen([sys.executable, 'serve.py', '--port', '8700'], cwd=PKG, stdout=open('/kaggle/working/serve.log', 'w'), stderr=subprocess.STDOUT)
ok = False
for _ in range(150):
    try:
        ok = requests.get('http://127.0.0.1:8700/health', timeout=3).json().get('ok'); break
    except Exception:
        time.sleep(4)
print('health', ok)
api = {}
if ok:
    t = time.time()
    api['process'] = requests.post('http://127.0.0.1:8700/process', json={'call_id': 'one', 'recording_url': test.iloc[8].url}, timeout=900).json()
    api['process_s'] = time.time() - t
    t = time.time()
    api['batch'] = requests.post('http://127.0.0.1:8700/process_batch', json={'calls': [
        {'call_id': 'two', 'recording_url': test.iloc[9].url}, {'call_id': 'bad', 'recording_url': 'https://example.invalid/x.wav'}]}, timeout=900).json()
    api['batch_s'] = time.time() - t
srv.terminate()
print(open('/kaggle/working/serve.log').read()[-2500:])
batch = json.load(open('/kaggle/working/pkg_batch.json')) if Path('/kaggle/working/pkg_batch.json').exists() else None
json.dump({'batch': batch, 'api': api}, open('/kaggle/working/pkg_test.json', 'w'), ensure_ascii=False, indent=1, default=str)
for r in (batch or {}).get('rows', [])[:8]:
    print({k: r.get(k) for k in ('file', 'Call Category', 'Sub-Category', 'Agent Score', 'Call Resolved', 'Audio Rating', 'Language', 'AI Insight')})
print(json.dumps(api, ensure_ascii=False, default=str)[:3000])
shutil.rmtree('/kaggle/working/CallAI_OTR', ignore_errors=True); shutil.rmtree('/kaggle/working/wav', ignore_errors=True)
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    nb["cells"].append({"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True),
                        "execution_count": None, "outputs": []})
out = Path(__file__).parent / "pkg_test"
out.mkdir(exist_ok=True)
(out / "callai_pkg_test.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "yash752/callai-pkg-test", "title": "callai-pkg-test", "code_file": "callai_pkg_test.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
    "enable_internet": "true", "dataset_sources": ["yash752/callai-portal-pkg", "yash752/callai-turns-input"],
    "competition_sources": [], "kernel_sources": ["yash752/callai-otr-whisper-ft"], "model_sources": []}, indent=1),
    encoding="utf-8")
print("wrote", out)
