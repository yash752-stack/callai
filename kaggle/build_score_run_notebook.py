"""Kaggle kernel: install the portal package exactly as the developer will (Linux + CUDA GPU), run it on the 631
calls Gemini scored (run_batch.py: data for Agent Score calibration), then test the HTTP API on 2 calls.
Every step has a time limit and writes its log to /kaggle/working/logs, so a failure ends the run quickly and the
logs can be downloaded.
    python kaggle/build_score_run_notebook.py && cd kaggle/score_run && kaggle kernels push -p .
Inputs: dataset yash752/callai-portal-pkg (code zip, auto-extracted), yash752/callai-score-input
(gemini_scored_calls.xlsx with Gemini's columns blanked), Whisper from kernel yash752/callai-otr-whisper-ft.
Outputs: work/results.jsonl, work/transcripts.jsonl, scored_CallAI.xlsx, api_test.json, logs/
"""
import json
from pathlib import Path

CELLS = []


def code(s):
    CELLS.append(("code", s.strip("\n")))


code(r"""
import subprocess, sys, os, json, time, shutil
from pathlib import Path
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout[:900], flush=True)
T0 = time.time()
src = next(p for p in Path('/kaggle/input').rglob('otr_pipeline.py')).parent
PKG = Path('/kaggle/working/CallAI_OTR'); shutil.rmtree(PKG, ignore_errors=True)
shutil.copytree(src, PKG)
model = next(Path('/kaggle/input').rglob('whisper_otr_ft/config.json')).parent
(PKG / 'models').mkdir(exist_ok=True)
os.symlink(model, PKG / 'models' / 'whisper_otr_ft')
LOGS = Path('/kaggle/working/logs'); LOGS.mkdir(exist_ok=True)

def step(name, cmd, limit_min, env=None):
    t = time.time(); log = LOGS / f'{name}.log'
    with open(log, 'w') as fh:
        try:
            rc = subprocess.run(cmd, cwd=PKG, stdout=fh, stderr=subprocess.STDOUT, timeout=limit_min * 60,
                                env=dict(os.environ, **(env or {}))).returncode
        except subprocess.TimeoutExpired:
            rc = 'TIMEOUT'
    txt = log.read_text(errors='replace')
    print(f'== {name}: rc {rc}, {(time.time() - t) / 60:.1f} min', flush=True)
    print(txt[-3000:], flush=True)
    return rc
""")
code(r"""
rc_pip = step('pip', [sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 20)
assert rc_pip == 0, 'pip install failed: see logs/pip.log'
rc_setup = step('setup', [sys.executable, 'setup.py'], 25)
assert rc_setup == 0, 'setup.py failed'
""")
code(r"""
rep = next(Path('/kaggle/input').rglob('gemini_scored_calls.xlsx'))
rc_batch = step('run_batch', [sys.executable, 'run_batch.py', '--report', str(rep), '--out', '/kaggle/working/scored_CallAI.xlsx',
                              '--work', '/kaggle/working/work'], 200, env={'OTR_LLM_SLOTS': '6'})
shutil.copy(PKG / 'logs' / 'llama-server.log', LOGS / 'llama-server-batch.log') if (PKG / 'logs' / 'llama-server.log').exists() else None
shutil.rmtree('/kaggle/working/work/rec', ignore_errors=True)
""")
code(r"""
import requests, pandas as pd
api = {}
urls = pd.read_excel(rep)['Recording URL'].dropna().tolist()[:2]
srv = subprocess.Popen([sys.executable, 'serve.py', '--port', '8700'], cwd=PKG, stdout=open(LOGS / 'serve.log', 'w'),
                       stderr=subprocess.STDOUT, env=dict(os.environ, OTR_LLAMA_PORT='8090'))
ok = False
for _ in range(100):
    try:
        ok = requests.get('http://127.0.0.1:8700/health', timeout=3).json().get('ok'); break
    except Exception:
        if srv.poll() is not None: break
        time.sleep(5)
api['health'] = ok
if ok:
    for name, path, body in (('process', '/process', {'call_id': 'one', 'recording_url': urls[0]}),
                             ('process_batch', '/process_batch', {'calls': [{'call_id': 'two', 'recording_url': urls[1]},
                                                                            {'call_id': 'bad', 'recording_url': 'https://example.invalid/x.wav'}]})):
        t = time.time()
        try:
            api[name] = requests.post('http://127.0.0.1:8700' + path, json=body, timeout=600).json()
        except Exception as e:
            api[name] = repr(e)
        api[name + '_s'] = round(time.time() - t, 1)
srv.terminate()
json.dump(api, open('/kaggle/working/api_test.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(api, ensure_ascii=False, default=str)[:3000])
print((LOGS / 'serve.log').read_text(errors='replace')[-2000:])
shutil.rmtree(PKG, ignore_errors=True)
print('total', round((time.time() - T0) / 60), 'min')
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    nb["cells"].append({"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True),
                        "execution_count": None, "outputs": []})
out = Path(__file__).parent / "score_run"
out.mkdir(exist_ok=True)
(out / "callai_score_run.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "yash752/callai-score-run", "title": "callai-score-run", "code_file": "callai_score_run.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
    "enable_internet": "true", "dataset_sources": ["yash752/callai-portal-pkg", "yash752/callai-score-input"],
    "competition_sources": [], "kernel_sources": ["yash752/callai-otr-whisper-ft"], "model_sources": []}, indent=1),
    encoding="utf-8")
print("wrote", out)
