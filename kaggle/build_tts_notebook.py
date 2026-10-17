"""Generate kaggle/tts/callai_tts_parler.ipynb: pre-render every sentence the OTR agent can say with AI4Bharat
Indic Parler-TTS (a natural Hindi voice), on both T4 GPUs.

Input: dataset yash752/callai-tts-sentences (scripts/build_tts_sentences.py). The model is gated (auto-approve):
the user accepts it on huggingface.co and adds a Kaggle secret HF_TOKEN to this notebook. Output: tts_wav.zip
(one 22,050 Hz mono WAV per sentence, named by its id) + manifest.json (key -> id).

    python kaggle/build_tts_notebook.py
    kaggle datasets create -p .   (inside kaggle/tts_data)      then      kaggle kernels push -p .   (inside kaggle/tts)
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md("# callai - natural agent voice: every approved sentence rendered once with AI4Bharat Indic Parler-TTS")
code(r"""
import os, json, time, subprocess, sys
from pathlib import Path
T0 = time.time()
print(subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout)
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception as e:
    raise SystemExit('Add the Kaggle secret HF_TOKEN (a Hugging Face read token of an account that accepted '
                     'ai4bharat/indic-parler-tts) to this notebook, then run again: ' + repr(e))
os.environ['HF_TOKEN'] = HF_TOKEN
SRC = str(next(Path('/kaggle/input').rglob('sentences.jsonl')))
OUT = '/kaggle/working/wav'
os.makedirs(OUT, exist_ok=True)
print(sum(1 for _ in open(SRC, encoding='utf-8')), 'sentences')
""")
code(r"""
%%capture --no-stderr
!pip install -q git+https://github.com/huggingface/parler-tts.git
!USE_TF=0 USE_FLAX=0 python -c "import parler_tts; print('parler-tts imports fine')"
""")
code(r'''
WORKER = r"""
import os
os.environ['USE_TF'] = '0'; os.environ['USE_FLAX'] = '0'   # Kaggle's TensorFlow breaks on protobuf; not needed
import sys, json, time, torch, numpy as np, soundfile as sf
from scipy.signal import resample_poly
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
src, out, part, parts, budget_min = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
rows = [json.loads(l) for l in open(src, encoding='utf-8') if l.strip()][part::parts]
name = 'ai4bharat/indic-parler-tts'
model = ParlerTTSForConditionalGeneration.from_pretrained(name, token=os.environ['HF_TOKEN']).to('cuda').eval()
tok = AutoTokenizer.from_pretrained(name, token=os.environ['HF_TOKEN'])
dtok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
DESC = ('Rohit speaks in a warm, friendly and natural voice at a moderate pace, like a helpful helpline agent. '
        'The recording is very clear and close-sounding, with no background noise.')
d = dtok(DESC, return_tensors='pt').to('cuda')
sr = model.config.sampling_rate
t0, done = time.time(), 0
for r in rows:
    path = f"{out}/{r['id']}.wav"
    if os.path.exists(path):
        continue
    if (time.time() - t0) / 60 > budget_min:
        print('budget reached', flush=True); break
    torch.manual_seed(1234)
    p = tok(r['deva'], return_tensors='pt').to('cuda')
    with torch.no_grad():
        a = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                           prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
    x = a.cpu().float().numpy().squeeze()
    x = resample_poly(x, 22050, sr) if sr != 22050 else x
    sf.write(path, np.clip(x, -1, 1), 22050, subtype='PCM_16')
    done += 1
    if done % 50 == 0:
        print(f'gpu {part}: {done}/{len(rows)} in {(time.time() - t0) / 60:.0f} min', flush=True)
print(f'gpu {part}: finished {done}', flush=True)
"""
Path('/kaggle/working/worker.py').write_text(WORKER, encoding='utf-8')
procs = []
for g in range(2):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), 'USE_TF': '0', 'USE_FLAX': '0'}
    procs.append(subprocess.Popen([sys.executable, '/kaggle/working/worker.py', SRC, OUT, str(g), '2', '600'], env=env))
for p in procs:
    p.wait()
print('workers exit codes', [p.returncode for p in procs])
''')
code(r"""
import zipfile
rows = [json.loads(l) for l in open(SRC, encoding='utf-8') if l.strip()]
made = {r['key']: r['id'] for r in rows if os.path.exists(f"{OUT}/{r['id']}.wav")}
json.dump(made, open('/kaggle/working/manifest.json', 'w', encoding='utf-8'), ensure_ascii=False)
with zipfile.ZipFile('/kaggle/working/tts_wav.zip', 'w', zipfile.ZIP_STORED) as z:
    for i in made.values():
        z.write(f'{OUT}/{i}.wav', f'{i}.wav')
import shutil; shutil.rmtree(OUT)
print(f'{len(made)}/{len(rows)} sentences rendered; zip {os.path.getsize("/kaggle/working/tts_wav.zip") / 1e6:.0f} MB; total {(time.time() - T0) / 60:.0f} min')
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "tts"
out.mkdir(exist_ok=True)
(out / "callai_tts_parler.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "yash752/callai-tts-parler", "title": "callai-tts-parler", "code_file": "callai_tts_parler.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
    "enable_tpu": "false", "enable_internet": "true", "dataset_sources": ["yash752/callai-tts-sentences"],
    "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_tts_parler.ipynb")
