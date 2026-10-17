"""Kaggle kernel: fine-tune Whisper large-v3-turbo to write what the portal's Gemini transcripts write.

Data: dataset yash752/callai-asr-ft-windows (scripts/build_asr_ft_data.py): train_windows.csv (audio window of a
call + the Gemini text for it) and test_windows.csv (windows of the held-out test calls, no text). Audio is
downloaded from the recordings' S3 URLs. Decoder + top encoder layers trained (rest of the encoder frozen; fp16
autocast, fp32 weights), one T4, time-budgeted; then the held-out windows are transcribed and saved for local
scoring; the model is saved in fp16. Labels carry the <|hi|><|transcribe|> prefix explicitly (set_prefix_tokens).

    python kaggle/build_asr_ft_notebook.py
    cd kaggle/asr_ft && kaggle kernels push -p .
Outputs: test_predictions.csv (file, win, text), train_log.txt, whisper_otr_ft/ (model + processor).
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--slug", default="yash752/callai-otr-whisper-ft")
ap.add_argument("--dataset", default="yash752/callai-asr-ft-windows")
ap.add_argument("--base", default="openai/whisper-large-v3-turbo")
ap.add_argument("--budget-min", type=int, default=240)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--augment", type=int, default=1, help="1 = SpecAugment + speed perturbation in training")
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--out", default="asr_ft", help="output folder under kaggle/")
ap.add_argument("--unfreeze-top", type=int, default=4, help="top encoder layers trained with the decoder (0 = encoder frozen)")
a = ap.parse_args()

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(f"# callai: fine-tune `{a.base}` toward the portal's Gemini transcripts (OTR calls)")
code(f"""
BASE = {a.base!r}
if BASE == 'ft':   # continue from our fine-tuned model (kernel source yash752/callai-otr-whisper-ft)
    from pathlib import Path
    BASE = str(next(q.parent for q in Path('/kaggle/input').rglob('model.safetensors') if (q.parent / 'preprocessor_config.json').exists()))
BUDGET_MIN = {a.budget_min}     # stop training after this many minutes, then evaluate and save
EPOCHS = {a.epochs}
LR = {a.lr}
BATCH = {a.batch}
UNFREEZE_TOP = {a.unfreeze_top}   # top encoder layers trained too (telephone-audio adaptation)
AUGMENT = {a.augment}   # training-time only: costs nothing at inference
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
""")
code(r"""
import subprocess, sys, json, time, shutil, math, random
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout)
T0 = time.time()
LOG = Path('/kaggle/working/train_log.txt')
def log(m):
    line = time.strftime('%H:%M:%S ') + m
    print(line, flush=True)
    with LOG.open('a') as fh: fh.write(line + '\n')
""")
code(r"""
%%capture --no-stderr
!pip install -q "transformers==4.57.6" soundfile scipy
""")
code(r"""
import pandas as pd, numpy as np, requests, soundfile as sf, torch
from scipy.signal import resample_poly
from concurrent.futures import ThreadPoolExecutor
D = next(Path('/kaggle/input').rglob('train_windows.csv')).parent
tr = pd.read_csv(D / 'train_windows.csv')
te = pd.read_csv(D / 'test_windows.csv')
log(f'train windows {len(tr)} ({(tr.end - tr.start).sum() / 3600:.0f} h, {tr.file.nunique()} calls) | test windows {len(te)} ({te.file.nunique()} calls)')
REC = Path('/kaggle/tmp/rec'); REC.mkdir(parents=True, exist_ok=True)
urls = pd.concat([tr[['file', 'url']], te[['file', 'url']]]).drop_duplicates('file')
def fetch(row):
    p = REC / f'{row.file}.wav'
    if p.exists() and p.stat().st_size > 1000: return True
    for _ in range(3):
        try:
            r = requests.get(row.url, timeout=120); r.raise_for_status(); p.write_bytes(r.content); return True
        except Exception:
            time.sleep(2)
    return False
with ThreadPoolExecutor(16) as ex:
    ok = list(ex.map(fetch, urls.itertuples()))
log(f'audio downloaded: {sum(ok)}/{len(ok)} in {(time.time() - T0) / 60:.0f} min')
have = {p.stem for p in REC.glob('*.wav')}
tr = tr[tr.file.isin(have)].reset_index(drop=True)
te = te[te.file.isin(have)].reset_index(drop=True)
def load_window(f, a, b):
    info = sf.info(str(REC / f'{f}.wav'))
    sr = info.samplerate
    x, _ = sf.read(str(REC / f'{f}.wav'), start=int(a * sr), stop=int(b * sr), dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr == 8000:
        x = resample_poly(x, 2, 1).astype('float32')
    elif sr != 16000:
        x = resample_poly(x, 16000, sr).astype('float32')
    return x
""")
code(r"""
from transformers import WhisperProcessor, WhisperForConditionalGeneration
proc = WhisperProcessor.from_pretrained(BASE, language='hindi', task='transcribe')
# transformers 4.57: from_pretrained(language=...) does NOT update the label prefix; set it explicitly so the
# labels start <|startoftranscript|><|hi|><|transcribe|><|notimestamps|>, the same prompt generate() uses
proc.tokenizer.set_prefix_tokens(language='hindi', task='transcribe', predict_timestamps=False)
tok = proc.tokenizer
_pre = tok.decode(tok('x').input_ids)
assert '<|hi|><|transcribe|><|notimestamps|>' in _pre, _pre
model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float32).cuda()
model.config.forced_decoder_ids = None
model.generation_config.language = 'hindi'
model.generation_config.task = 'transcribe'
model.generation_config.forced_decoder_ids = None
model.model.encoder.requires_grad_(False)
if UNFREEZE_TOP > 0:
    for layer in model.model.encoder.layers[-UNFREEZE_TOP:]:
        layer.requires_grad_(True)
    model.model.encoder.layer_norm.requires_grad_(True)
model.config.use_cache = False
if AUGMENT:
    # SpecAugment on the encoder input: masks short time and frequency bands so the model cannot lean on
    # any one stretch of a noisy telephone signal. Whisper applies it only in train mode.
    model.config.apply_spec_augment = True
    model.config.mask_time_prob, model.config.mask_time_length = 0.05, 10
    model.config.mask_feature_prob, model.config.mask_feature_length = 0.05, 10
DEC_START = int(model.config.decoder_start_token_id)
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f'model {BASE}: trainable {n_tr / 1e6:.0f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M '
    f'(decoder + top {UNFREEZE_TOP} encoder layers) | label prefix {_pre}')
log('example label: ' + tok.decode(tok(str(tr.text.iloc[0])).input_ids)[:300])
class DS(torch.utils.data.Dataset):
    def __init__(self, df): self.df = df
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = load_window(r.file, r.start, r.end)
        if AUGMENT:
            # speed perturbation, the standard ASR augmentation: same words, slightly faster or slower
            # speech. Skip slowing a long window, which would push it past the 30 s the encoder sees and
            # cut off words that are still in the label.
            sp = random.choice((0.9, 1.0, 1.1))
            if sp != 1.0 and (float(r.end) - float(r.start)) / sp <= 29.5:
                up, down = (10, 9) if sp == 0.9 else (10, 11)
                x = resample_poly(x, up, down).astype('float32')
        feats = proc.feature_extractor(x, sampling_rate=16000, return_tensors='np').input_features[0]
        labels = tok(str(r.text)).input_ids[:440]
        return feats, labels
def collate(batch):
    feats = torch.tensor(np.stack([b[0] for b in batch]))
    L = max(len(b[1]) for b in batch)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (_, l) in enumerate(batch):
        lab[i, :len(l)] = torch.tensor(l)
    if (lab[:, 0] == DEC_START).all():
        lab = lab[:, 1:]
    return feats, lab
dl = torch.utils.data.DataLoader(DS(tr.sample(frac=1, random_state=7).reset_index(drop=True)), batch_size=BATCH,
                                 shuffle=True, num_workers=4, collate_fn=collate, drop_last=True, persistent_workers=True)
steps = int(len(dl) * EPOCHS)
assert steps > 0, f'no training batches: {len(tr)} windows for batch {BATCH}'
opt =torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * max(0.05, 1 - s / max(1, steps)))
scaler = torch.amp.GradScaler('cuda')
log(f'{len(dl)} batches per epoch, {steps} steps planned, budget {BUDGET_MIN} min')
""")
code(r"""
model.train()
step, t1, run = 0, time.time(), 0.0
stop = False
while not stop:
    n_seen = 0
    for feats, lab in dl:
        n_seen += 1
        feats, lab = feats.cuda(non_blocking=True), lab.cuda(non_blocking=True)
        try:
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(input_features=feats, labels=lab).loss
            scaler.scale(loss).backward()
        except torch.OutOfMemoryError:            # one unusually long batch must not end the run
            del feats, lab
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            log('skipped a batch: out of GPU memory')
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        step += 1
        run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
        if step % 50 == 0:
            log(f'step {step}/{steps} loss {run:.3f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t1) / 60:.0f} min')
        if step >= steps or (time.time() - t1) / 60 > BUDGET_MIN:
            stop = True
            break
    if n_seen == 0:
        break
log(f'training stopped at step {step} after {(time.time() - t1) / 60:.0f} min')
""")
code(r"""
model.eval(); model.config.use_cache = True
model = model.half()
out, t2 = [], time.time()
B = 16
rows = list(te.itertuples())
for i in range(0, len(rows), B):
    chunk = rows[i:i + B]
    xs = [load_window(r.file, r.start, r.end) for r in chunk]
    feats = proc.feature_extractor(xs, sampling_rate=16000, return_tensors='pt').input_features.cuda().half()
    with torch.no_grad():
        ids = model.generate(input_features=feats, language='hindi', task='transcribe', max_new_tokens=440, num_beams=1)
    for r, t in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
        out.append({'file': r.file, 'win': r.win, 'text': t.strip()})
    if (i // B) % 20 == 0:
        log(f'eval {i + len(chunk)}/{len(rows)} windows {(time.time() - t2) / 60:.1f} min')
pd.DataFrame(out).to_csv('/kaggle/working/test_predictions.csv', index=False)
log(f'test windows transcribed: {len(out)} in {(time.time() - t2) / 60:.0f} min; sample: {out[0]["text"][:200] if out else ""}')
model.save_pretrained('/kaggle/working/whisper_otr_ft', safe_serialization=True)
proc.save_pretrained('/kaggle/working/whisper_otr_ft')
log(f'saved model; total {(time.time() - T0) / 60:.0f} min')
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / a.out
out.mkdir(exist_ok=True)
(out / "callai_whisper_ft.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": a.slug, "title": a.slug.split("/")[1], "code_file": "callai_whisper_ft.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
    "enable_internet": "true", "dataset_sources": [a.dataset], "competition_sources": [], "kernel_sources": ["yash752/callai-otr-whisper-ft"] if a.base == "ft" else [],
    "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_whisper_ft.ipynb", len(CELLS), "cells")
