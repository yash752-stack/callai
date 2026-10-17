"""Fine-tune a small LLM to reply like a good helpline agent, grounded in the KB: LoRA on Qwen3-1.7B, one GPU.

Data: train.jsonl / test.jsonl from scripts/build_reply_data.py - chat messages ending with the agent's reply.
Loss is on the reply only. Before training and after, the held-out loss is measured (call turns and KB gold
separately), and 40 held-out prompts are answered by the base model and the tuned one, side by side.

    python train_reply.py --data ./reply_ft_data --work ./out --budget-min 90

Writes <work>/reply_lora (the adapter, ~35 MB), <work>/reply_eval.json, <work>/reply_samples.jsonl, a log.
Windows-safe: batching in the main process, no DataLoader workers.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--work", default="./out")
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--budget-min", type=int, default=90)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--max-len", type=int, default=1536)
ap.add_argument("--batch-tokens", type=int, default=12000)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--limit", type=int, default=0, help="smoke test: use only this many examples")
A = ap.parse_args()

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
WORK = Path(A.work)
WORK.mkdir(parents=True, exist_ok=True)
LOG = WORK / "reply_log.txt"
T0 = time.time()


def log(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load(name):
    return [json.loads(x) for x in (Path(A.data) / name).read_text(encoding="utf-8").splitlines() if x.strip()]


tok = AutoTokenizer.from_pretrained(A.model)
tok.padding_side = "right"
END = tok("<|im_end|>", add_special_tokens=False).input_ids


def prompt_ids(msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True)


def encode(ex):
    p = prompt_ids(ex["messages"][:-1])
    t = tok(ex["messages"][-1]["content"], add_special_tokens=False).input_ids + END
    if len(p) + len(t) > A.max_len:
        return None
    return {"ids": p + t, "n_prompt": len(p), "src": ex.get("src", "call")}


train_raw, test_raw = load("train.jsonl"), load("test.jsonl")
if A.limit:
    train_raw, test_raw = train_raw[:A.limit], test_raw[-A.limit:] + test_raw[:A.limit]
train = [e for e in map(encode, train_raw) if e]
test = [e for e in map(encode, test_raw) if e]
ntok = sum(len(e["ids"]) for e in train)
log(f"train {len(train):,} examples ({len(train_raw) - len(train)} too long, dropped), {ntok / 1e6:.1f}M tokens | "
    f"test {len(test)} ({sum(e['src'] == 'kb' for e in test)} KB gold)")


def batches(rows, seed):
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    out = []
    for i in range(0, len(rows), 512):                     # sort within chunks: little padding, still shuffled
        chunk = sorted(rows[i:i + 512], key=lambda e: len(e["ids"]))
        cur = []
        for e in chunk:
            if cur and (len(cur) + 1) * max(len(e["ids"]), max(len(c["ids"]) for c in cur)) > A.batch_tokens:
                out.append(cur)
                cur = []
            cur.append(e)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def collate(rows):
    L = max(len(e["ids"]) for e in rows)
    ids = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(rows), L), -100, dtype=torch.long)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for i, e in enumerate(rows):
        n = len(e["ids"])
        ids[i, :n] = torch.tensor(e["ids"])
        lab[i, e["n_prompt"]:n] = torch.tensor(e["ids"][e["n_prompt"]:])
        att[i, :n] = 1
    return ids.to(DEV), lab.to(DEV), att.to(DEV)


model = AutoModelForCausalLM.from_pretrained(A.model, dtype=torch.bfloat16).to(DEV)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=A.rank, lora_alpha=2 * A.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f"model {A.model}: LoRA r={A.rank}, trainable {n_tr / 1e6:.1f}M")


CORE = model.get_base_model()            # Qwen3ForCausalLM with the LoRA layers inside


def reply_nll(ids, lab, att):
    """Token losses on the REPLY positions only. The vocabulary is 151k words: scoring every prompt position of a
    12k-token batch needs ~15 GB of logits, which on Windows spills into system RAM and runs ~50x slower.
    Replies are ~5% of the tokens, so only their hidden states go through the output layer."""
    h = CORE.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    m = tgt != -100
    logits = CORE.lm_head(h[m]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[m], reduction="none"), m


@torch.no_grad()
def evaluate(tag):
    model.eval()
    tot = {"call": [0.0, 0], "kb": [0.0, 0]}
    for b in batches(test, 0):
        ids, lab, att = collate(b)
        nll, m = reply_nll(ids, lab, att)
        row = m.nonzero()[:, 0]
        for i, e in enumerate(b):
            sel = row == i
            tot[e["src"]][0] += float(nll[sel].sum())
            tot[e["src"]][1] += int(sel.sum())
    res = {k: round(v[0] / max(1, v[1]), 4) for k, v in tot.items()}
    log(f"held-out loss {tag}: call turns {res['call']}, KB gold {res['kb']}")
    model.train()
    return res


@torch.no_grad()
def generate(rows, adapter):
    model.eval()
    model.config.use_cache = True
    out = []
    ctx = model.disable_adapter() if not adapter else torch.no_grad()
    with ctx:
        for e in rows:
            p = torch.tensor([e["ids"][:e["n_prompt"]]]).to(DEV)
            g = model.generate(input_ids=p, attention_mask=torch.ones_like(p), max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id)
            out.append(tok.decode(g[0, p.shape[1]:], skip_special_tokens=True).strip())
    model.config.use_cache = False
    model.train()
    return out


rng = random.Random(1)
kb_te, call_te = [e for e in test if e["src"] == "kb"], [e for e in test if e["src"] == "call"]
sample = rng.sample(kb_te, k=min(20, len(kb_te))) + rng.sample(call_te, k=min(20, len(call_te)))
base_eval = evaluate("before (base model)")
base_gen = generate(sample, adapter=False)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=A.lr, weight_decay=0.0)
plan = [b for ep in range(math.ceil(A.epochs)) for b in batches(train, ep + 1)]
plan = plan[:int(len(plan) * A.epochs / math.ceil(A.epochs))]
total = [len(plan)]
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total[0]))))))
log(f"{len(plan)} steps planned (~{A.batch_tokens} tokens each), budget {A.budget_min} min")
ADP = WORK / "reply_lora"
t1, last_save, run = time.time(), time.time(), 0.0
model.train()
for step, b in enumerate(plan, 1):
    ids, lab, att = collate(b)
    loss = reply_nll(ids, lab, att)[0].mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    sched.step()
    run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
    if step == 20:                       # fit the schedule to the budget once the real speed is known
        per = (time.time() - t1) / 20
        total[0] = min(len(plan), int(A.budget_min * 60 * 0.97 / per))
        mem = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0.0
        log(f"{per:.2f} s/step -> {total[0]} of {len(plan)} steps fit the budget; peak GPU memory {mem:.1f} GB")
    if step % 50 == 0:
        log(f"step {step}/{total[0]} loss {run:.3f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t1) / 60:.0f} min")
    if time.time() - last_save > 1800:
        model.save_pretrained(str(ADP))
        last_save = time.time()
        log(f"adapter checkpoint saved (step {step})")
    if step >= total[0]:
        break
model.save_pretrained(str(ADP))
tok.save_pretrained(str(ADP))
log(f"training done: {step} steps in {(time.time() - t1) / 60:.0f} min; adapter -> {ADP}")

tuned_eval = evaluate("after (fine-tuned)")
tuned_gen = generate(sample, adapter=True)
with (WORK / "reply_samples.jsonl").open("w", encoding="utf-8") as fh:
    for e, b0, t0 in zip(sample, base_gen, tuned_gen):
        conv = tok.decode(e["ids"][:e["n_prompt"]]).split("CONVERSATION SO FAR:")[-1][-500:]
        fh.write(json.dumps({"src": e["src"], "conversation": conv,
                             "reference": tok.decode(e["ids"][e["n_prompt"]:], skip_special_tokens=True),
                             "base": b0, "tuned": t0}, ensure_ascii=False) + "\n")
(WORK / "reply_eval.json").write_text(json.dumps({"before": base_eval, "after": tuned_eval, "steps": step,
                                                   "model": A.model}, indent=1), encoding="utf-8")
log(f"done in {(time.time() - T0) / 60:.0f} min: reply_lora, reply_eval.json, reply_samples.jsonl")
