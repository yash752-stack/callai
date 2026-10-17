"""Fine-tune a multilingual encoder on every labelled OTR call, locally, on the CPU.

This is a real fine-tune (all weights update) of a small multilingual transformer as a classifier over
the resolution groups — the label that decides the answer the caller gets. Portal (Gemini) labels give
volume, the human labels are repeated so they dominate, and the 300 human-labelled test calls are never
seen during training.

    python scripts/finetune_encoder.py --model intfloat/multilingual-e5-small --epochs 3
    python scripts/finetune_encoder.py --model xlm-roberta-base --epochs 2 --max-len 320
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.taxonomy import Taxonomy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="intfloat/multilingual-e5-small")
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--human-repeat", type=int, default=3)
ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--out", default="models/otr_group_encoder")
a = ap.parse_args()
torch.set_num_threads(a.threads)

tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
G = {m: x["id"] for x in yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"] for m in x["members"]}
grp = lambda s: G.get(s, s)


def read_jsonl(p):
    return {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in Path(p).read_text(encoding="utf-8").split(chr(10)) if l.strip()}


pool_tx = read_jsonl(ROOT / "data/otr/pool_full_transcripts.jsonl")
test_tx = read_jsonl(ROOT / "data/otr/test_transcripts.jsonl")
portal = pd.read_csv(ROOT / "data/otr/pool_full_labels.csv", dtype=str).fillna("")
human = pd.read_csv(ROOT / "data/otr/pool_human_labels.csv", dtype=str).fillna("")
human = human[human.confidence != "low"]
gold = pd.read_csv(ROOT / "data/otr/test_labels_human300.csv", dtype=str).fillna("")
gold = gold[(gold.confidence != "low") & gold.file.isin(test_tx)]

lab, src = {}, {}
for r in portal.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file], src[r.file] = grp(r.sub_issue), "portal"
for r in human.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file], src[r.file] = grp(r.sub_issue), "human"
files = sorted(lab)
labels = sorted({lab[f] for f in files} | {grp(s) for s in gold.sub_issue})
L = {c: i for i, c in enumerate(labels)}
rng = np.random.default_rng(7)
h = [f for f in files if src[f] == "human"]
val = set(rng.choice(h, size=int(0.15 * len(h)), replace=False))
train_files = [f for f in files for _ in range(a.human_repeat if (src[f] == "human" and f not in val) else 1) if f not in val]
print(f"{len(labels)} groups | train rows {len(train_files)} (from {len(files) - len(val)} calls) | val {len(val)} human calls | test {len(gold)}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(labels))
print(f"{a.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters, {a.threads} CPU threads", flush=True)


class Calls(Dataset):
    def __init__(self, fs, texts):
        self.fs, self.texts = fs, texts

    def __len__(self):
        return len(self.fs)

    def __getitem__(self, i):
        f = self.fs[i]
        return self.texts[f], L[lab[f]] if f in lab else L[grp(gold.set_index("file").sub_issue[f])]


def collate(batch):
    xs, ys = zip(*batch)
    enc = tok(list(xs), truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor(ys)
    return enc


dl = DataLoader(Calls(train_files, pool_tx), batch_size=a.batch, shuffle=True, collate_fn=collate)
steps = int(len(dl) * a.epochs)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)


@torch.no_grad()
def evaluate(fs, texts, truth):
    model.eval()
    preds = []
    for i in range(0, len(fs), 32):
        chunk = fs[i:i + 32]
        enc = tok([texts[f] for f in chunk], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        preds += model(**enc).logits.argmax(-1).tolist()
    model.train()
    return float(np.mean([labels[p] == truth[f] for p, f in zip(preds, fs)])), preds


val_files = sorted(val)
val_truth = {f: lab[f] for f in val_files}
test_files = list(gold.file)
test_truth = {r.file: grp(r.sub_issue) for r in gold.itertuples()}
t0, step, best = time.time(), 0, (0.0, None)
model.train()
done = False
while not done:
    for batch in dl:
        out = model(**batch)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        if step % 50 == 0:
            print(f"  step {step}/{steps}  loss {out.loss.item():.3f}  {(time.time() - t0) / 60:.0f} min", flush=True)
        if step % 150 == 0 or step == steps:
            v, _ = evaluate(val_files, pool_tx, val_truth)
            t, preds = evaluate(test_files, test_tx, test_truth)
            print(f"  step {step}: val group {v:.3f} | test group {t:.3f}  (Gemini 0.679, frozen-embedding stack 0.769)", flush=True)
            if v > best[0]:
                best = (v, t)
                Path(ROOT / a.out).mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ROOT / a.out)
                tok.save_pretrained(ROOT / a.out)
                pd.DataFrame({"file": test_files, "gold_group": [test_truth[f] for f in test_files],
                              "pred_group": [labels[p] for p in preds]}).to_csv(ROOT / "out/encoder_test300.csv", index=False)
                print(f"    saved (best val so far) -> {a.out}", flush=True)
        if step >= steps:
            done = True
            break
print(f"finished {step} steps in {(time.time() - t0) / 60:.0f} min; best val {best[0]:.3f} with test group {best[1]:.3f}", flush=True)
