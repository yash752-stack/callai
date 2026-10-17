"""Generate kaggle/chooser/callai_chooser_ft.ipynb: QLoRA-tune Qwen3-4B-Instruct-2507 as the OTR agent's line chooser.

The data is scripts/build_chooser_data.py's output (the agent's exact choosing prompts from the swarm rounds, with
the ids the judges approved or corrected), uploaded as the private dataset callai-chooser-data. Stage 1 SFT, loss
on the answer only (WANTS / KNOWN / LINES), corrected turns twice. Stage 2 DPO on chooser_pairs.jsonl: the model's
own judged-bad choice (rejected) against the right one (chosen), reference = the frozen SFT adapter. 10% of the
conversations are held out: ids exact-match for base, SFT and SFT+DPO. Export: the
LoRA as a GGUF adapter for the laptop's llama-server (--lora ... --lora-init-without-apply; the agent switches it
on for the choosing call only), so the base model file stays and the runtime cost is unchanged.

    python kaggle/build_chooser_notebook.py [--epochs 2]
    kaggle datasets version -p kaggle/chooser_data -m "round N"      (or `datasets create` the first time)
    cd kaggle/chooser && kaggle kernels push -p .
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--slug", default="callai-chooser-ft")
ap.add_argument("--max-len", type=int, default=3072)
ap.add_argument("--budget-min", type=int, default=300)
ap.add_argument("--dpo-epochs", type=float, default=1)
a = ap.parse_args()

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(f"# callai — tune `{a.base}` as the OTR agent's line chooser (`{a.slug}`)\nQLoRA on one T4, loss on the answer only; held-out exact match base vs tuned; GGUF LoRA export.")

code(f"""
BASE = {a.base!r}
EPOCHS = {a.epochs}
MAX_LEN = {a.max_len}
LORA_R = 16
LR = 1e-4
BUDGET_MIN = {a.budget_min}      # SFT stops here so DPO, evaluation and export still fit in Kaggle's 12 h
DPO_EPOCHS = {a.dpo_epochs}
DPO_LR = 2e-5
""")

code(r"""
import subprocess, sys, os, json, time, re, random
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout or 'NO GPU')
T0 = time.time()
""")

code(r"""
%%capture --no-stderr
!pip install -q -U "transformers>=4.56,<5" "peft>=0.13" "trl>=0.21" "bitsandbytes>=0.45" datasets accelerate
""")

code(r"""
import torch, transformers, peft, trl
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__)
F = next(Path('/kaggle/input').rglob('chooser_data.jsonl'))
rows = [json.loads(l) for l in F.read_text(encoding='utf-8').splitlines() if l.strip()]
convs = sorted({r['conv'] for r in rows})
random.seed(11); random.shuffle(convs)
held = set(convs[:max(1, len(convs) // 10)])          # whole conversations held out, never trained on
train_rows = [r for r in rows if r['conv'] not in held]
test_rows = [r for r in rows if r['conv'] in held]
test_rows = random.Random(3).sample(test_rows, min(len(test_rows), 120))   # 3 evaluations must fit Kaggle's 12 h
# the corrected turns are what the model got wrong: seen twice
data = [{'prompt': r['messages'][:-1], 'completion': r['messages'][-1:]} for r in train_rows for _ in range(2 if r.get('changed') else 1)]
random.shuffle(data)
from datasets import Dataset
ds = Dataset.from_list(data)
print(len(rows), 'examples |', len(train_rows), 'train ->', len(ds), 'with corrected x2 |', len(test_rows), 'held out from', len(held), 'conversations')
print(test_rows[0]['messages'][-1]['content'])
""")

code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.pad_token or tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={'': 0}, dtype=torch.float16, attn_implementation='sdpa')
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
                  target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
model = get_peft_model(model, lora)
for n_, p_ in model.named_parameters():   # T4 has no bf16
    if p_.requires_grad: p_.data = p_.data.float()
    elif p_.dtype == torch.bfloat16: p_.data = p_.data.to(torch.float16)
model.print_trainable_parameters()
lens = sorted(len(tok.apply_chat_template(r['messages'], tokenize=True)) for r in rows[:300])
print('token length p50/p95/max:', lens[len(lens) // 2], lens[int(len(lens) * .95)], lens[-1])
""")

md("## Held-out exact match: the base model first")

code(r"""
def ids_of(s):
    m = re.search(r'lines\W*:?(.*)$', s, re.I | re.S)
    return list(dict.fromkeys(re.findall(r'\b[KGMR]\d+\b', m.group(1) if m else s)))
def as_json(s):
    m = re.search(r'\{.*\}', s, re.S)
    try: return json.loads(m.group(0)) if m else None
    except ValueError: return None
def evaluate(tag, adapter=True, bs=4):
    # line choice: the LINES ids must match exactly; routing / yes-no checks: the JSON answer must match
    model.eval(); model.config.use_cache = True; tok.padding_side = 'left'
    from collections import Counter
    hit, n, outs = Counter(), Counter(), []
    first = 0
    ctx = model.disable_adapter() if not adapter else __import__('contextlib').nullcontext()
    with ctx, torch.no_grad():
        for i in range(0, len(test_rows), bs):
            batch = test_rows[i:i + bs]
            prompts = [tok.apply_chat_template(r['messages'][:-1], tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
            out = model.generate(**enc, max_new_tokens=90, do_sample=False, pad_token_id=tok.pad_token_id)
            for r, o in zip(batch, tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
                task = r.get('task', 'pick'); n[task] += 1; outs.append(o)
                if task == 'pick':
                    want, got = ids_of(r['messages'][-1]['content']), ids_of(o)
                    hit[task] += got == want; first += bool(got) and bool(want) and got[0] == want[0]
                else:
                    hit[task] += as_json(o) == as_json(r['messages'][-1]['content'])
    res = {t: hit[t] / n[t] for t in n}
    res['pick_first_id'] = first / max(1, n['pick'])
    print(f'{tag}: ' + ' | '.join(f'{t} {v:.3f}' for t, v in res.items()) + f'  (n={dict(n)})', flush=True)
    model.config.use_cache = False; tok.padding_side = 'right'
    return {**res, 'outs': outs}
base_m = evaluate('base model', adapter=False)
""")

code(r"""
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback
class Budget(TrainerCallback):
    def __init__(self): self.t0 = time.time()
    def on_step_end(self, args, state, control, **kw):
        if (time.time() - self.t0) / 60 > BUDGET_MIN:
            print(f'budget reached at step {state.global_step}', flush=True); control.should_training_stop = True
        return control
model.train()
cfg = SFTConfig(output_dir='/kaggle/working/ft', num_train_epochs=EPOCHS, per_device_train_batch_size=1, gradient_accumulation_steps=16,
                learning_rate=LR, lr_scheduler_type='cosine', warmup_ratio=0.05, logging_steps=10, save_strategy='no',
                bf16=False, fp16=False, gradient_checkpointing=True, max_length=MAX_LEN, packing=False,
                completion_only_loss=True, report_to='none', dataset_num_proc=2)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, callbacks=[Budget()])
t1 = time.time(); trainer.train(); print(f'trained in {(time.time()-t1)/60:.0f} min')
trainer.model.save_pretrained('/kaggle/working/chooser_lora'); tok.save_pretrained('/kaggle/working/chooser_lora')
""")

code(r"""
model = trainer.model
sft_m = evaluate('after SFT')
""")

md("## Stage 2: DPO — every choice the judges marked bad is pushed down against the right one")

code(r"""
P = F.parent / 'chooser_pairs.jsonl'
pairs = [json.loads(l) for l in P.read_text(encoding='utf-8').splitlines() if l.strip()] if P.exists() else []
pairs_train = [p for p in pairs if p['conv'] not in held]
pairs_train = random.Random(4).sample(pairs_train, min(len(pairs_train), 300))   # DPO is the slowest stage
print(len(pairs), 'preference pairs |', len(pairs_train), 'for training (held-out conversations excluded)')
dpo_m = None
if DPO_EPOCHS > 0 and len(pairs_train) >= 20:   # --dpo-epochs 0: SFT only (DPO lost to SFT on held-out turns)
    try:
        import dataclasses
        from trl import DPOTrainer, DPOConfig
        model.load_adapter('/kaggle/working/chooser_lora', adapter_name='reference')   # the frozen SFT model is the reference
        model.set_adapter('default')
        dset = Dataset.from_list([{'prompt': p['prompt'], 'chosen': p['chosen'], 'rejected': p['rejected']} for p in pairs_train])
        want = dict(output_dir='/kaggle/working/dpo', num_train_epochs=DPO_EPOCHS, per_device_train_batch_size=1, gradient_accumulation_steps=8,
                    learning_rate=DPO_LR, beta=0.1, rpo_alpha=0.5, lr_scheduler_type='cosine', warmup_ratio=0.1, logging_steps=5,
                    save_strategy='no', bf16=False, fp16=False, gradient_checkpointing=True, max_length=MAX_LEN,
                    max_prompt_length=MAX_LEN - 128, use_logits_to_keep=True, model_adapter_name='default',
                    ref_adapter_name='reference', report_to='none')
        fields = {f.name for f in dataclasses.fields(DPOConfig)}
        print('DPOConfig options not in this TRL (dropped):', [k for k in want if k not in fields])
        dcfg = DPOConfig(**{k: v for k, v in want.items() if k in fields})
        model.train()
        class DpoBudget(TrainerCallback):   # stop DPO after 100 min so evaluation and export still fit in 12 h
            def __init__(self): self.t0 = time.time()
            def on_step_end(self, args, state, control, **kw):
                if (time.time() - self.t0) / 60 > 100: control.should_training_stop = True
                return control
        dpo = DPOTrainer(model=model, ref_model=None, args=dcfg, train_dataset=dset, processing_class=tok, callbacks=[DpoBudget()])
        t1 = time.time(); dpo.train(); print(f'DPO in {(time.time()-t1)/60:.0f} min')
        model = dpo.model
        model.set_adapter('default')
        dpo_m = evaluate('after SFT + DPO')
        model.save_pretrained('/kaggle/working/chooser_lora_dpo', selected_adapters=['default'])
        tok.save_pretrained('/kaggle/working/chooser_lora_dpo')
    except Exception as e:
        import traceback; traceback.print_exc(); print('DPO stage skipped:', repr(e))
""")

code(r"""
res = {'base': base_m, 'sft': sft_m, 'sft_dpo': dpo_m}
json.dump({**{k: ({kk: vv for kk, vv in v.items() if kk != 'outs'} if v else None) for k, v in res.items()},
           'train_examples': len(ds), 'pairs': len(pairs_train), 'held_out': len(test_rows), 'epochs': EPOCHS},
          open('/kaggle/working/metrics.json', 'w'), indent=1)
print(open('/kaggle/working/metrics.json').read())
with open('/kaggle/working/held_out_outputs.jsonl', 'w', encoding='utf-8') as fh:
    for i, r in enumerate(test_rows):
        fh.write(json.dumps({'conv': r['conv'], 'turn': r['turn'], 'want': r['messages'][-1]['content'],
                             **{k: v['outs'][i] for k, v in res.items() if v}}, ensure_ascii=False) + '\n')
""")

md("## Export the LoRAs as GGUF adapters for llama-server")

code(r"""
from huggingface_hub import snapshot_download
base_dir = snapshot_download(BASE, allow_patterns=['*.json', '*.safetensors', 'tokenizer*', '*.txt', '*.model'])
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/tmp/llama.cpp
!pip install -q -r /kaggle/tmp/llama.cpp/requirements/requirements-convert_lora_to_gguf.txt 2>/dev/null || pip install -q gguf sentencepiece
!python /kaggle/tmp/llama.cpp/convert_lora_to_gguf.py /kaggle/working/chooser_lora --base {base_dir} --outfile /kaggle/working/chooser-sft-lora-f16.gguf --outtype f16
if dpo_m:
    !python /kaggle/tmp/llama.cpp/convert_lora_to_gguf.py /kaggle/working/chooser_lora_dpo --base {base_dir} --outfile /kaggle/working/chooser-dpo-lora-f16.gguf --outtype f16
print(subprocess.run(['ls', '-la', '/kaggle/working'], capture_output=True, text=True).stdout)
print(f'total {(time.time()-T0)/60:.0f} min')
""")

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).parent / "chooser"
out.mkdir(exist_ok=True)
(out / "callai_chooser_ft.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"yash752/{a.slug}", "title": a.slug, "code_file": "callai_chooser_ft.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
    "enable_tpu": "false", "enable_internet": "true",
    "dataset_sources": ["yash752/callai-chooser-data"],
    "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_chooser_ft.ipynb", len(CELLS), "cells; slug", a.slug)
