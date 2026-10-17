"""Generate kaggle/ft2/callai_otr_ft2.ipynb: QLoRA fine-tune of Qwen3-4B on the RETRIEVAL-AUGMENTED data
(kaggle/otr_data/ft_train.jsonl), i.e. trained the way the model is served.

Fixes every failure of the three earlier attempts: one GPU only, completion-only loss, lower LR with warmup
and gradient clipping, an adapter checkpoint every 200 steps, a hard time budget, and a divergence check at
step 80 that aborts in minutes instead of burning the session.

    python kaggle/build_ft2_notebook.py [--slug callai-otr-ft2] [--minutes 330]
    cd kaggle/ft2 && kaggle kernels push -p .
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--slug", default="callai-otr-ft2")
ap.add_argument("--minutes", type=int, default=330)
ap.add_argument("--max-len", type=int, default=2048)
a = ap.parse_args()

CELLS = []
md = lambda s: CELLS.append(("markdown", s.strip("\n")))
code = lambda s: CELLS.append(("code", s.strip("\n")))

md(f"# callai — fine-tune `{a.base}` on retrieval-augmented OTR prompts (`{a.slug}`)\n"
   "Training prompts are the production prompts: transcript + the 6 nearest hand-labelled calls. "
   "Divergence check at step 80; adapter saved every 200 steps; GGUF export at the end.")

code(f"""
BASE = {a.base!r}
MAX_LEN = {a.max_len}
MAX_MINUTES = {a.minutes}      # stop training with time left for eval + export
LR = 5e-5                      # 2e-4 diverged on a T4 with fp32-cast LoRA params
BATCH, ACCUM = 2, 8
LORA_R = 16
SAVE_EVERY = 200
""")

code(r"""
import os, sys, json, time, shutil, re, subprocess
os.environ['CUDA_VISIBLE_DEVICES'] = '0'      # one T4: Trainer must not DataParallel across the pair
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout)
T0 = time.time()
""")

code(r"""
%%capture --no-stderr
!pip install -q -U "transformers>=4.56,<5" "peft>=0.13" "trl>=0.21" "bitsandbytes>=0.45" datasets accelerate
""")

code(r"""
import torch, transformers, peft, trl, pandas as pd
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__)
D = next(Path('/kaggle/input').rglob('ft_train.jsonl')).parent
train_rows = [json.loads(l) for l in (D / 'ft_train.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
eval_rows  = [json.loads(l) for l in (D / 'ft_eval.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
print(len(train_rows), 'training examples |', len(eval_rows), 'eval calls')
print(train_rows[0]['messages'][2]['content'])
""")

md("## Model: 4-bit base + LoRA, loss on the answer only")

code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.pad_token or tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={'': 0}, dtype=torch.float16, attn_implementation='sdpa')
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=2*LORA_R, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
for n_, p_ in model.named_parameters():           # T4 has no bf16: trainable fp32, frozen fp16
    if p_.requires_grad: p_.data = p_.data.float()
    elif p_.dtype == torch.bfloat16: p_.data = p_.data.to(torch.float16)
model.print_trainable_parameters()
""")

code(r"""
from torch.utils.data import Dataset, DataLoader
class Chat(Dataset):
    # prompt tokens are masked out with -100: the loss is only on the JSON answer
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        m = self.rows[i]['messages']
        prompt = tok.apply_chat_template(m[:2], tokenize=False, add_generation_prompt=True)
        full   = prompt + m[2]['content'] + tok.eos_token
        p_ids  = tok(prompt, add_special_tokens=False)['input_ids']
        f_ids  = tok(full,   add_special_tokens=False)['input_ids'][:MAX_LEN]
        labels = list(f_ids)
        for j in range(min(len(p_ids), len(labels))): labels[j] = -100
        return {'input_ids': f_ids, 'labels': labels}

def collate(batch):
    n = max(len(b['input_ids']) for b in batch)
    pad = tok.pad_token_id
    ids  = torch.tensor([b['input_ids'] + [pad]*(n-len(b['input_ids'])) for b in batch])
    labs = torch.tensor([b['labels']    + [-100]*(n-len(b['labels']))   for b in batch])
    att  = torch.tensor([[1]*len(b['input_ids']) + [0]*(n-len(b['input_ids'])) for b in batch])
    return {'input_ids': ids, 'attention_mask': att, 'labels': labs}

dl = DataLoader(Chat(train_rows), batch_size=BATCH, shuffle=True, collate_fn=collate)
steps = len(dl) // ACCUM
print(f'{len(dl)} batches -> {steps} optimizer steps per epoch')
""")

code(r"""
from transformers import get_linear_schedule_with_warmup
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.1*steps), steps)
scaler = torch.amp.GradScaler('cuda')

@torch.no_grad()
def quick_eval(n=24, max_new=32):
    model.eval(); model.config.use_cache = True
    tok.padding_side = 'left'
    ok = deg = 0; sample = []
    for i in range(0, n, 8):
        chunk = eval_rows[i:i+8]
        prompts = [tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True) for r in chunk]
        enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, txt in zip(chunk, tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            sample.append(txt[:80])
            m = re.search(r'\{.*?\}', txt, re.S)
            if m:
                try:
                    if json.loads(m.group(0)).get('sub_issue') == r['gold_sub']: ok += 1
                except Exception: deg += 1
            else: deg += 1
    model.train(); model.config.use_cache = False; tok.padding_side = 'right'
    return ok/n, deg/n, sample[:3]

step = 0; t0 = time.time(); model.train(); stop = False
for epoch in range(1):
    for i, batch in enumerate(dl):
        batch = {k: v.to(model.device) for k, v in batch.items()}
        with torch.autocast('cuda', dtype=torch.float16):
            loss = model(**batch).loss / ACCUM
        scaler.scale(loss).backward()
        if (i+1) % ACCUM == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 0.3)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                print(f'  step {step}/{steps} loss {loss.item()*ACCUM:.3f} {(time.time()-t0)/60:.0f} min', flush=True)
            if step == 80:                                   # divergence check: abort early, not after hours
                acc, deg, sample = quick_eval()
                print(f'  CHECK step 80: exact {acc:.2f}, unparseable {deg:.2f}; sample {sample}', flush=True)
                if deg > 0.5:
                    print('  DIVERGED - stopping (nothing to salvage, fix LR/loss and re-push)', flush=True); stop = True; break
            if step % SAVE_EVERY == 0:
                model.save_pretrained('/kaggle/working/lora_adapter'); tok.save_pretrained('/kaggle/working/lora_adapter')
                print(f'  saved adapter at step {step}', flush=True)
            if (time.time()-T0)/60 > MAX_MINUTES:
                print('  time budget reached', flush=True); stop = True; break
    if stop: break
model.save_pretrained('/kaggle/working/lora_adapter'); tok.save_pretrained('/kaggle/working/lora_adapter')
print(f'trained {step} steps in {(time.time()-t0)/60:.0f} min')
""")

md("## Evaluate on the 290 human-labelled test calls")

code(r"""
import yaml, numpy as np
G = {}
for p in Path('/kaggle/input').rglob('groups.yaml'):
    for g in yaml.safe_load(p.read_text(encoding='utf-8'))['groups']:
        for m in g['members']: G[m] = g['id']
    break
grp = lambda s: G.get(s, s)
model.eval(); model.config.use_cache = True; tok.padding_side = 'left'
preds = []
for i in range(0, len(eval_rows), 8):
    chunk = eval_rows[i:i+8]
    prompts = [tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True) for r in chunk]
    enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
    out = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
    for txt in tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True):
        m = re.search(r'\{.*?\}', txt, re.S)
        try: preds.append(json.loads(m.group(0)).get('sub_issue', '') if m else '')
        except Exception: preds.append('')
    if i % 80 == 0: print(f'  {i}/{len(eval_rows)}', flush=True)
gold_sub = [r['gold_sub'] for r in eval_rows]; gold_grp = [r['gold_group'] for r in eval_rows]
exact = np.mean([p == g for p, g in zip(preds, gold_sub)])
group = np.mean([grp(p) == g for p, g in zip(preds, gold_grp)])
valid = np.mean([bool(p) for p in preds])
print(f'TEST n={len(preds)}: exact {exact:.3f}  group {group:.3f}  parseable {valid:.2f}')
print('   reference: Gemini exact 0.366 / group 0.679 ; untrained 4B + kNN hybrid 0.545 / 0.797')
json.dump({'exact': float(exact), 'group': float(group), 'parseable': float(valid), 'steps': step, 'base': BASE},
          open('/kaggle/working/metrics.json', 'w'), indent=1)
pd.DataFrame({'file': [r['file'] for r in eval_rows], 'gold_sub': gold_sub, 'pred_sub': preds}).to_csv('/kaggle/working/test_predictions.csv', index=False)
""")

md("## Merge and export GGUF for the laptop")

code(r"""
if exact > 0.30:      # only export something worth serving
    del model; import gc; gc.collect(); torch.cuda.empty_cache()
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map={'': 'cpu'}, low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, '/kaggle/working/lora_adapter').merge_and_unload()
    merged.save_pretrained('/kaggle/tmp/merged', safe_serialization=True); tok.save_pretrained('/kaggle/tmp/merged')
    del merged, base; gc.collect()
    !git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/tmp/llama.cpp
    !pip install -q gguf sentencepiece protobuf
    !python /kaggle/tmp/llama.cpp/convert_hf_to_gguf.py /kaggle/tmp/merged --outfile /kaggle/tmp/otr-ft-f16.gguf --outtype f16
    !cmake -S /kaggle/tmp/llama.cpp -B /kaggle/tmp/b -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null && cmake --build /kaggle/tmp/b --target llama-quantize -j 4 > /dev/null
    !/kaggle/tmp/b/bin/llama-quantize /kaggle/tmp/otr-ft-f16.gguf /kaggle/working/otr-ft-Q4_K_M.gguf Q4_K_M > /dev/null
    print(subprocess.run(['ls','-la','/kaggle/working'], capture_output=True, text=True).stdout)
else:
    print('accuracy too low to export; adapter kept for inspection')
print(f'total {(time.time()-T0)/60:.0f} min')
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "ft2"
out.mkdir(exist_ok=True)
(out / "callai_otr_ft2.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"yashchaudhary752002/{a.slug}", "title": a.slug, "code_file": "callai_otr_ft2.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
    "enable_tpu": "false", "enable_internet": "true",
    "dataset_sources": ["yashchaudhary752002/callai-otr-data"],
    "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_otr_ft2.ipynb", len(CELLS), "cells; slug", a.slug)
