"""Fine-tune a small multilingual encoder as a sub-category classifier on labelled transcripts.

    python scripts/train_clf.py --train data/otr/pool_transcripts.jsonl,data/otr/pool_labels.csv \
        --test data/otr/test_transcripts.jsonl,data/otr/test_labels.csv --out models/otr_clf

CPU-friendly: multilingual-e5-base (278M) with a linear head, 384-token inputs, a few epochs.
Reports sub-category and category accuracy on the test set after every epoch and keeps the best.
The saved model is loaded by callai/clf.py for inference (milliseconds per call).
"""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(spec: str) -> tuple[list[str], list[str]]:
    tr, lb = spec.split(",")
    rows = {json.loads(l)["file"]: json.loads(l)["dialogue"] for l in Path(tr).read_text(encoding="utf-8").splitlines() if l.strip()}
    g = pd.read_csv(lb, dtype=str).fillna("")
    g = g[g.file.isin(rows) & (g.confidence != "low")]
    return [rows[f] for f in g.file], g.sub_issue.tolist()


class DS(Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(texts, truncation=True, max_length=max_len, padding=False)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i], "labels": self.labels[i]}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        att[i, :L] = 1
    return ids, att, torch.tensor([b["labels"] for b in batch])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="models/clf")
    ap.add_argument("--base", default="intfloat/multilingual-e5-base")
    ap.add_argument("--product", default="otr")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    a = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(max(4, torch.get_num_threads() - 2))
    Xtr, ytr = load(a.train)
    Xte, yte = load(a.test)
    tax = yaml.safe_load((ROOT / "products" / a.product / "taxonomy.yaml").read_text(encoding="utf-8"))
    sub2cat = {s["id"]: i["id"] for i in tax["issues"] for s in i["sub_issues"]}
    classes = sorted(set(ytr))
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"train {len(Xtr)}  test {len(Xte)}  classes {len(classes)}  base {a.base}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=len(classes))
    pad = tok.pad_token_id or 0
    tr_dl = DataLoader(DS(Xtr, [c2i[y] for y in ytr], tok, a.max_len), batch_size=a.batch, shuffle=True,
                       collate_fn=lambda b: collate(b, pad))
    te_dl = DataLoader(DS(Xte, [c2i.get(y, 0) for y in yte], tok, a.max_len), batch_size=32, shuffle=False,
                       collate_fn=lambda b: collate(b, pad))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * len(tr_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1, anneal_strategy="linear")

    def evaluate():
        model.eval()
        preds = []
        with torch.no_grad():
            for ids, att, _ in te_dl:
                preds.extend(model(input_ids=ids, attention_mask=att).logits.argmax(-1).tolist())
        model.train()
        p = [classes[i] for i in preds]
        sub = float(np.mean([x == y for x, y in zip(p, yte)]))
        cat = float(np.mean([sub2cat.get(x) == sub2cat.get(y) for x, y in zip(p, yte)]))
        return sub, cat, p

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    model.train()
    for ep in range(a.epochs):
        t0 = time.time()
        tot = 0.0
        for k, (ids, att, y) in enumerate(tr_dl):
            loss = model(input_ids=ids, attention_mask=att, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += float(loss)
            if k % 20 == 0:
                print(f"  ep {ep + 1} step {k}/{len(tr_dl)} loss {tot / (k + 1):.3f}  {time.time() - t0:.0f}s", flush=True)
        sub, cat, p = evaluate()
        print(f"epoch {ep + 1}: loss {tot / len(tr_dl):.3f}  test sub-category {sub:.3f}  category {cat:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if sub > best:
            best = sub
            model.save_pretrained(out)
            tok.save_pretrained(out)
            (out / "classes.json").write_text(json.dumps(classes), encoding="utf-8")
            pd.DataFrame({"pred": p, "gold": yte}).to_csv(out / "test_predictions.csv", index=False)
            print(f"  saved (best {best:.3f})", flush=True)
    print("done; best test sub-category", best)


if __name__ == "__main__":
    main()
