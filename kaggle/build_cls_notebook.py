"""Kaggle kernel: fine-tune a transformer classifier on Gemini's sub-category labels (romanised OTR transcripts).
Two T4s: fold A and fold B models (each trained on half of the training calls, predicting the other half = out-of-fold
scores for the stacker) run in parallel, then the full model (all training calls) predicts the 631 test calls.
Inputs (dataset yash752/callai-cls-input): train.csv (file, fold, text_ours, text_gem, label), test.csv (file, text).
Training text = our Whisper transcript + Gemini's transcript of the same call (two views, same label).
Outputs: oof_probs.npy (+ oof_files.json), test_probs.npy (+ test_files.json), labels.json, train_log.txt,
cls_model/ (full model, for the package).
    python kaggle/build_cls_notebook.py && cd kaggle/cls && kaggle kernels push -p .
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--slug", default="yash752/callai-gemini-cls")
ap.add_argument("--dataset", default="yash752/callai-cls-input")
ap.add_argument("--base", default="google/muril-base-cased")
ap.add_argument("--epochs", type=float, default=4)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--max-len", type=int, default=512)
a = ap.parse_args()

WORKER = r'''
import sys, json, time, math, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
BASE, MODE, OUT, EPOCHS, LR, MAXLEN = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
D = sys.argv[7]
tr = pd.read_csv(f"{D}/train.csv"); te = pd.read_csv(f"{D}/test.csv")
labels = sorted(tr["label"].unique()); li = {l: i for i, l in enumerate(labels)}
if MODE in ("A", "B"):
    fit = tr[tr["fold"] != MODE]; pred = tr[tr["fold"] == MODE]; pred_texts = pred["text_ours"].fillna("").tolist(); pred_files = pred["file"].tolist()
else:
    fit = tr; pred_texts = te["text"].fillna("").tolist(); pred_files = te["file"].tolist()
X = fit["text_ours"].fillna("").tolist() + fit["text_gem"].fillna("").tolist()
Y = [li[l] for l in fit["label"]] * 2
keep = [i for i, t in enumerate(X) if len(str(t).split()) >= 20]
X = [X[i] for i in keep]; Y = [Y[i] for i in keep]
tok = AutoTokenizer.from_pretrained(BASE)
def enc(texts):
    # head + tail of long transcripts: the reason is usually stated early, the resolution late
    out = {"input_ids": [], "attention_mask": []}
    for t in texts:
        ids = tok(str(t), add_special_tokens=False)["input_ids"]
        room = MAXLEN - 2
        if len(ids) > room:
            ids = ids[:room - 128] + ids[-128:]
        ids = [tok.cls_token_id] + ids + [tok.sep_token_id]
        out["input_ids"].append(ids); out["attention_mask"].append([1] * len(ids))
    return out
def batches(e, y, bs, shuffle):
    idx = np.random.permutation(len(e["input_ids"])) if shuffle else np.arange(len(e["input_ids"]))
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]; L = max(len(e["input_ids"][j]) for j in b)
        ids = torch.tensor([e["input_ids"][j] + [tok.pad_token_id] * (L - len(e["input_ids"][j])) for j in b])
        am = torch.tensor([e["attention_mask"][j] + [0] * (L - len(e["attention_mask"][j])) for j in b])
        yield ids.cuda(), am.cuda(), (torch.tensor([y[j] for j in b]).cuda() if y is not None else None)
model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=len(labels)).cuda()
E = enc(X); bs, acc = 16, 2
steps = math.ceil(len(X) / bs) * EPOCHS / acc
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), int(steps))
scaler = torch.amp.GradScaler()
t0 = time.time(); step = 0
for ep in range(math.ceil(EPOCHS)):
    model.train()
    for k, (ids, am, y) in enumerate(batches(E, Y, bs, True)):
        if ep + k / (len(X) / bs) >= EPOCHS: break
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(input_ids=ids, attention_mask=am).logits.float(), y, label_smoothing=0.1) / acc
        scaler.scale(loss).backward()
        if (k + 1) % acc == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step(); step += 1
            if step % 100 == 0: print(f"[{MODE}] ep {ep} step {step}/{int(steps)} loss {loss.item() * acc:.3f} {(time.time() - t0) / 60:.0f} min", flush=True)
model.eval(); P = []
Ep = enc(pred_texts)
with torch.no_grad():
    for ids, am, _ in batches(Ep, None, 32, False):
        with torch.autocast("cuda", dtype=torch.float16):
            P.append(torch.softmax(model(input_ids=ids, attention_mask=am).logits.float(), -1).cpu().numpy())
np.save(f"{OUT}/probs_{MODE}.npy", np.concatenate(P)); json.dump(pred_files, open(f"{OUT}/files_{MODE}.json", "w"))
json.dump(labels, open(f"{OUT}/labels.json", "w"))
if MODE == "FULL":
    model.save_pretrained(f"{OUT}/cls_model"); tok.save_pretrained(f"{OUT}/cls_model")
    json.dump(labels, open(f"{OUT}/cls_model/labels.json", "w"))
print(f"[{MODE}] done {(time.time() - t0) / 60:.0f} min", flush=True)
'''

CELLS = []
CELLS.append(r"""
import subprocess, sys, os, json, time, shutil
from pathlib import Path
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
D = str(next(Path('/kaggle/input').rglob('train.csv')).parent)
OUT = '/kaggle/working'; T0 = time.time()
Path('/kaggle/working/cls_worker.py').write_text(WORKER_SRC)
def launch(mode, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    return subprocess.Popen([sys.executable, '/kaggle/working/cls_worker.py', BASE, mode, OUT, str(EPOCHS), str(LR), str(MAXLEN), D],
                            env=env, stdout=open(f'{OUT}/log_{mode}.txt', 'w'), stderr=subprocess.STDOUT)
pa, pb = launch('A', 0), launch('B', 1)
pa.wait(); pb.wait()
print('folds rc', pa.returncode, pb.returncode, round((time.time() - T0) / 60), 'min')
pf = launch('FULL', 0); pf.wait()
print('full rc', pf.returncode, round((time.time() - T0) / 60), 'min')
for m in ('A', 'B', 'FULL'):
    print(open(f'{OUT}/log_{m}.txt').read()[-1500:])
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
head = f"BASE = {a.base!r}\nEPOCHS = {a.epochs}\nLR = {a.lr}\nMAXLEN = {a.max_len}\nWORKER_SRC = {WORKER!r}\n"
for src in [head] + CELLS:
    nb["cells"].append({"cell_type": "code", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True),
                        "execution_count": None, "outputs": []})
out = Path(__file__).parent / "cls"
out.mkdir(exist_ok=True)
(out / "callai_gemini_cls.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": a.slug, "title": a.slug.split("/")[1], "code_file": "callai_gemini_cls.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
    "dataset_sources": [a.dataset], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out)
