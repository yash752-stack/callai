"""Stage 2: one general-purpose model for OTR and ConnectView (Hindi, Gujarati, English).

Warm-starts from the OTR v3 model and trains on a mix of half the OTR windows and the ConnectView calls,
so it learns ConnectView and Gujarati without forgetting OTR. Built from train_asr.py.

Standalone version of the Kaggle notebook (kaggle/build_asr_ft_notebook.py). v2 training data: 7,106 calls,
205 h, overlapping 0.8 s windows so seam words are learned, SpecAugment + speed perturbation. The model
stays turbo (809M): light and cheap is the point.

    python train_asr.py --data ./asr_ft_data_v2 --work ./out --budget-min 480

Audio is streamed from the recording URLs in train_windows.csv, so only the CSVs need copying across.
Writes <work>/whisper_otr_ft (the model), <work>/test_predictions.csv (300 held-out calls) and a log.
"""
import argparse as _ap
_p = _ap.ArgumentParser()
_p.add_argument("--data", required=True, help="folder holding train_windows.csv and test_windows.csv")
_p.add_argument("--work", default="./out")
_p.add_argument("--budget-min", type=int, default=480, help="stop training cleanly after this many minutes")
_p.add_argument("--init-from", default="", help="warm start from this model folder (the OTR v3 model) instead of the base")
_p.add_argument("--lr", type=float, default=5e-6, help="lower than from-scratch: adapt the model, do not overwrite it")
_p.add_argument("--epochs", type=float, default=1.0)
_A = _p.parse_args()
DATA, WORK = _A.data, _A.work
import os as _os
_os.makedirs(WORK, exist_ok=True)
BASE = 'openai/whisper-large-v3-turbo'
BUDGET_MIN = _A.budget_min     # stop training after this many minutes, then evaluate and save
EPOCHS = _A.epochs
LR = _A.lr
BATCH = 16
UNFREEZE_TOP = 4
AUGMENT = 1   # SpecAugment + speed perturbation; training-time only, costs nothing at inference
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

import subprocess, sys, json, time, shutil, math, random
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout)
T0 = time.time()
LOG = Path(WORK) / 'train_log.txt'
def log(m):
    line = time.strftime('%H:%M:%S ') + m
    print(line, flush=True)
    with LOG.open('a') as fh: fh.write(line + '\n')



import pandas as pd, numpy as np, requests, soundfile as sf, torch
from scipy.signal import resample_poly
from concurrent.futures import ThreadPoolExecutor
D = Path(DATA)
tr = pd.read_csv(D / 'train_windows.csv')
te = pd.read_csv(D / 'test_windows.csv')
log(f'train windows {len(tr)} ({(tr.end - tr.start).sum() / 3600:.0f} h, {tr.file.nunique()} calls) | test windows {len(te)} ({te.file.nunique()} calls)')
REC = Path(WORK) / 'rec'; REC.mkdir(parents=True, exist_ok=True)
URL = dict(pd.concat([tr[['file', 'url']], te[['file', 'url']]]).drop_duplicates('file').itertuples(index=False))
# The full training set is ~13.6 GB of recordings: far more than a small instance's free disk. So audio is
# streamed in blocks of calls - download a block, train on all its windows, delete it - with the next block
# downloaded in a background thread while the GPU works. The recordings sit in S3 in the same region, so
# re-fetching each epoch costs seconds; disk stays at about two blocks.
BLOCK_CALLS = 250
def fetch(f):
    p = REC / f'{f}.wav'
    if p.exists() and p.stat().st_size > 1000: return f
    for _ in range(3):
        try:
            r = requests.get(URL[f], timeout=120); r.raise_for_status(); p.write_bytes(r.content); return f
        except Exception:
            time.sleep(2)
    return None
def fetch_block(files):
    with ThreadPoolExecutor(16) as ex:       # threads only do HTTP here - no torch - so they are safe on Windows
        return {f for f in ex.map(fetch, files) if f}
def drop_block(files):
    for f in files:
        try: (REC / f'{f}.wav').unlink()
        except FileNotFoundError: pass
log(f'streaming audio in blocks of {BLOCK_CALLS} calls ({tr.file.nunique()} training calls)')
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

from transformers import WhisperProcessor, WhisperForConditionalGeneration
proc = WhisperProcessor.from_pretrained(BASE, language='hindi', task='transcribe')
# transformers 4.57: from_pretrained(language=...) does NOT update the label prefix; set it explicitly so the
# labels start <|startoftranscript|><|hi|><|transcribe|><|notimestamps|>, the same prompt generate() uses
proc.tokenizer.set_prefix_tokens(language='hindi', task='transcribe', predict_timestamps=False)
tok = proc.tokenizer
_pre = tok.decode(tok('x').input_ids)
assert '<|hi|><|transcribe|><|notimestamps|>' in _pre, _pre
INIT = _A.init_from or BASE
model = WhisperForConditionalGeneration.from_pretrained(INIT, torch_dtype=torch.float32).cuda()
log(f'starting weights: {INIT}')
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
def example(r):
    x = load_window(r.file, r.start, r.end)
    if AUGMENT:
        # speed perturbation, the standard ASR augmentation: same words, slightly faster or slower speech.
        # Skip slowing a long window: it would pass the 30 s the encoder sees and cut words still in the label.
        sp = random.choice((0.9, 1.0, 1.1))
        if sp != 1.0 and (float(r.end) - float(r.start)) / sp <= 29.5:
            up, down = (10, 9) if sp == 0.9 else (10, 11)
            x = resample_poly(x, up, down).astype('float32')
    feats = proc.feature_extractor(x, sampling_rate=16000, return_tensors='np').input_features[0]
    return feats, tok(str(r.text)).input_ids[:440]
def collate(batch):
    feats = torch.tensor(np.stack([b[0] for b in batch]))
    L = max(len(b[1]) for b in batch)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (_, l) in enumerate(batch):
        lab[i, :len(l)] = torch.tensor(l)
    if (lab[:, 0] == DEC_START).all():
        lab = lab[:, 1:]
    return feats, lab
by_call = {f: g for f, g in tr.groupby('file')}
calls = sorted(by_call)

WHOLE_MAX = 29.5
_len = {}
def real_len(f):
    if f not in _len:
        try: _len[f] = sf.info(str(REC / f'{f}.wav')).duration
        except Exception: _len[f] = 0.0
    return _len[f]
def fits(r):
    """A whole-call row is only usable if the audio really fits the 30 s window: stated durations include
    ringing and cannot be trusted, and a cut-off recording with the full transcript as its label teaches the
    model to invent words."""
    if not int(getattr(r, 'whole', 0) or 0):
        return True
    return 0.5 < real_len(r.file) <= WHOLE_MAX

def epoch_batches(seed):
    # Windows are batched in the main process: DataLoader workers on Windows re-import this script and, with
    # no __main__ guard, re-run it. The next block downloads in a thread while this one trains.
    rng = random.Random(seed)
    order = calls[:]; rng.shuffle(order)
    blocks = [order[i:i + BLOCK_CALLS] for i in range(0, len(order), BLOCK_CALLS)]
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(fetch_block, blocks[0]) if blocks else None
    for bi, blk in enumerate(blocks):
        have = nxt.result()
        nxt = pool.submit(fetch_block, blocks[bi + 1]) if bi + 1 < len(blocks) else None
        rows = [r for f in blk if f in have for r in by_call[f].itertuples() if fits(r)]
        rng.shuffle(rows)
        for i in range(0, len(rows) - BATCH + 1, BATCH):
            yield collate([example(r) for r in rows[i:i + BATCH]])
        drop_block(blk)
    pool.shutdown()
per_epoch = sum(len(g) // 1 for g in by_call.values()) // BATCH
steps = int(per_epoch * EPOCHS)
assert steps > 0, f'no training batches: {len(tr)} windows for batch {BATCH}'
opt =torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * max(0.05, 1 - s / max(1, steps)))
scaler = torch.amp.GradScaler('cuda')
log(f'~{per_epoch} batches per epoch, {steps} steps planned, budget {BUDGET_MIN} min')

model.train()
step, t1, run = 0, time.time(), 0.0
stop = False
epoch = 0
last_ckpt = time.time()
CKPT = Path(WORK) / 'whisper_otr_ft_ckpt'
def checkpoint(tag):
    model.save_pretrained(str(CKPT), safe_serialization=True); proc.save_pretrained(str(CKPT))
    (CKPT / 'progress.txt').write_text(f'{tag} step {step}/{steps}', encoding='utf-8')
    log(f'checkpoint saved ({tag}, step {step}) -> {CKPT}')
while not stop:
    n_seen = 0
    epoch += 1
    for feats, lab in epoch_batches(epoch):
        n_seen += 1
        feats, lab = feats.cuda(non_blocking=True), lab.cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16):
            loss = model(input_features=feats, labels=lab).loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        step += 1
        run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
        if step % 50 == 0:
            log(f'step {step}/{steps} loss {run:.3f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t1) / 60:.0f} min')
        if time.time() - last_ckpt > 10**9:     # stage 2 is ~1 h and the box is short of disk: no 3 GB fp32 checkpoints
            checkpoint('periodic'); last_ckpt = time.time()
        if step >= steps or (time.time() - t1) / 60 > BUDGET_MIN:
            stop = True
            break
    if n_seen == 0:
        break
log(f'training stopped at step {step} after {(time.time() - t1) / 60:.0f} min')
model.eval(); model = model.half()   # evaluation runs in fp16 anyway; saving now (1.5 GB) protects the run if eval fails
model.save_pretrained(str(Path(WORK) / 'whisper_otr_ft'), safe_serialization=True); proc.save_pretrained(str(Path(WORK) / 'whisper_otr_ft'))
log(f'model saved (fp16) -> {Path(WORK) / "whisper_otr_ft"}')
log(f'fetching the {te.file.nunique()} held-out calls for evaluation')
_have_te = fetch_block(sorted(te.file.unique()))
te = te[te.file.isin(_have_te)].reset_index(drop=True)
te = te[[fits(r) for r in te.itertuples()]].reset_index(drop=True)
log(f'evaluating {te.file.nunique()} held-out calls ({te.file.str.startswith("cv_").sum()} ConnectView windows)')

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
pd.DataFrame(out).to_csv(str(Path(WORK) / 'test_predictions.csv'), index=False)
log(f'test windows transcribed: {len(out)} in {(time.time() - t2) / 60:.0f} min; sample: {out[0]["text"][:200] if out else ""}')
model.save_pretrained(str(Path(WORK) / 'whisper_otr_ft'), safe_serialization=True)
proc.save_pretrained(str(Path(WORK) / 'whisper_otr_ft'))
if (Path(WORK) / 'whisper_otr_ft' / 'model.safetensors').exists():
    shutil.rmtree(CKPT, ignore_errors=True)   # the final model is written; the 1.6 GB checkpoint is now redundant
    log('final model saved; checkpoint removed to free disk')
log(f'saved model; total {(time.time() - T0) / 60:.0f} min')