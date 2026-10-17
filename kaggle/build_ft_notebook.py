"""Generate kaggle/ft/callai_otr_ft.ipynb: QLoRA fine-tune Qwen3-4B-Instruct-2507 as the OTR call classifier.

Train on every labelled call (portal labels for ~6.9k, human labels for 1,261 upweighted x3), hold out the 300
human-labelled test calls, evaluate exact / resolution-group / category accuracy in the notebook, then export
the merged model as GGUF (f16 + Q4_K_M) for the laptop's llama.cpp server.

    python kaggle/build_ft_notebook.py [--base Qwen/Qwen3-4B-Instruct-2507] [--epochs 2] [--slug callai-otr-ft]
    cd kaggle/ft && kaggle kernels push -p .
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--epochs", type=float, default=1)
ap.add_argument("--slug", default="callai-otr-ft")
ap.add_argument("--human-weight", type=int, default=2)
ap.add_argument("--max-len", type=int, default=1280)
ap.add_argument("--budget-min", type=int, default=390, help="hard training-time budget (minutes); Kaggle kills the session at 12 h")
ap.add_argument("--gguf", default="1")
a = ap.parse_args()

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(f"# callai — fine-tune `{a.base}` as the OTR call classifier (`{a.slug}`)\nQLoRA on one T4. Data from the `callai-otr-data` dataset; test 300 held out; GGUF export at the end.")

code(f"""
BASE = {a.base!r}
EPOCHS = {a.epochs}
HUMAN_WEIGHT = {a.human_weight}        # human-labelled pool rows repeated this many times
MAX_LEN = {a.max_len}                 # tokens per training example (transcript is clipped to fit)
EXPORT_GGUF = {a.gguf == '1'}
LORA_R = 16
LR = 2e-4
BUDGET_MIN = {a.budget_min}
""")

code(r"""
import subprocess, sys, os, json, time, shutil, re, random
os.environ['CUDA_VISIBLE_DEVICES'] = '0'   # one T4: Trainer must not DataParallel across the pair
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
from pathlib import Path
print(subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'], capture_output=True, text=True).stdout or 'NO GPU')
T0 = time.time()
""")

code(r"""
%%capture --no-stderr
!pip install -q -U "transformers>=4.56,<5" "peft>=0.13" "trl>=0.21" "bitsandbytes>=0.45" datasets accelerate pyyaml
""")

code(r"""
import torch, transformers, peft, trl, yaml, pandas as pd
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__)
D = next(Path('/kaggle/input').rglob('otr_recordings.csv')).parent
tax = yaml.safe_load((D / 'taxonomy.yaml').read_text(encoding='utf-8'))
by_sub = {s['id']: (i['id'], s['name']) for i in tax['issues'] for s in i['sub_issues']}
groups = yaml.safe_load((D / 'groups.yaml').read_text(encoding='utf-8'))
g2 = {m: g['id'] for g in groups['groups'] for m in g['members']}
ctx = yaml.safe_load((D / 'product.yaml').read_text(encoding='utf-8'))['context']
print(len(by_sub), 'sub-categories,', len(set(g2.values())), 'resolution groups')
""")

md("## Data: portal labels (noisy) + human labels (clean, upweighted); test 300 held out")

code(r"""
def read_jsonl(p):
    return {json.loads(l)['file']: json.loads(l) for l in Path(p).read_text(encoding='utf-8').split('\n') if l.strip()}
full_tx = read_jsonl(D / 'pool_full_transcripts.jsonl'); pool_tx = read_jsonl(D / 'pool_transcripts.jsonl'); test_tx = read_jsonl(D / 'test_transcripts.jsonl')
full_lab = pd.read_csv(D / 'pool_full_labels.csv', dtype=str).fillna('')
hum_lab = pd.read_csv(D / 'pool_human_labels.csv', dtype=str).fillna('')
test_lab = pd.read_csv(D / 'test_labels_human300.csv', dtype=str).fillna('')
rec = pd.read_csv(D / 'otr_recordings.csv', dtype=str).fillna('').set_index('file')
hum_files = set(hum_lab.file)
rows = []
for _, r in full_lab.iterrows():                      # portal-labelled, minus calls that have a human label
    if r.file in hum_files or r.file not in full_tx or r.sub_issue not in by_sub: continue
    rows.append(dict(file=r.file, text=full_tx[r.file]['dialogue'], sub=r.sub_issue, w=1, src='portal'))
for _, r in hum_lab.iterrows():
    if r.confidence == 'low' or r.file not in pool_tx or r.sub_issue not in by_sub: continue
    rows.append(dict(file=r.file, text=pool_tx[r.file]['dialogue'], sub=r.sub_issue, w=HUMAN_WEIGHT, src='human'))
train = pd.DataFrame(rows)
assert not set(train.file) & set(test_tx), 'test leakage'
print('train calls', len(train), train.src.value_counts().to_dict(), '| distinct sub-categories', train['sub'].nunique())
test = test_lab[test_lab.file.isin(test_tx) & (test_lab.confidence != 'low')].copy()
print('test calls', len(test))
""")

code(r"""
SYSTEM = ("You classify calls to the OTR (One Time Registration) helpline of the Uttar Pradesh teacher-eligibility exam. "
          "Read the Hindi / Hinglish / English transcript and decide the caller's PRIMARY purpose. "
          "Reply with one JSON object: {\"issue\": <category id>, \"sub_issue\": <sub-category id>, \"resolved_on_call\": <true|false>}. "
          "Use only the official taxonomy ids.\n\n" + ctx.strip())
def clip(text, n=1800):
    return text if len(text) <= n else text[:n] + ' ...'
def resolved(f):
    v = rec['Call Resolved'].get(f, '') if f in rec.index else ''
    return v == 'Yes'
def example(text, sub, f):
    ans = json.dumps({'issue': by_sub[sub][0], 'sub_issue': sub, 'resolved_on_call': resolved(f)})
    return {'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': 'Transcript:\n' + clip(text)}, {'role': 'assistant', 'content': ans}]}
random.seed(7)
data = []
for _, r in train.iterrows():
    for _ in range(int(r.w)): data.append(example(r.text, r['sub'], r.file))
random.shuffle(data)
from datasets import Dataset
ds = Dataset.from_list(data)
print(len(ds), 'training examples;', 'system prompt chars', len(SYSTEM))
print(ds[0]['messages'][2]['content'])
""")

md("## Model: 4-bit base + LoRA")

code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.pad_token or tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={'': 0}, dtype=torch.float16, attn_implementation='sdpa')
model.config.use_cache = False
from peft import prepare_model_for_kbit_training, get_peft_model
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
                  target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
model = get_peft_model(model, lora)
for n_, p_ in model.named_parameters():   # T4 has no bf16: nothing may stay bf16 (trainable -> fp32, frozen -> fp16)
    if p_.requires_grad: p_.data = p_.data.float()
    elif p_.dtype == torch.bfloat16: p_.data = p_.data.to(torch.float16)
model.print_trainable_parameters()
from collections import Counter
print('param dtypes:', Counter((str(p_.dtype), bool(p_.requires_grad)) for p_ in model.parameters()))
lens = [len(tok.apply_chat_template(ex['messages'], tokenize=True)) for ex in ds.select(range(200))]
print('token length p50/p95/max of 200 samples:', sorted(lens)[100], sorted(lens)[190], max(lens))
""")

code(r"""
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback
class Budget(TrainerCallback):   # stop before Kaggle's 12 h cap so eval + export still run
    def __init__(self): self.t0 = time.time()
    def on_step_end(self, args, state, control, **kw):
        if (time.time() - self.t0) / 60 > BUDGET_MIN:
            print(f'budget reached at step {state.global_step}', flush=True); control.should_training_stop = True
        return control
cfg = SFTConfig(output_dir='/kaggle/working/ft', num_train_epochs=EPOCHS, per_device_train_batch_size=4, gradient_accumulation_steps=4, group_by_length=True,
                learning_rate=LR, lr_scheduler_type='cosine', warmup_ratio=0.03, logging_steps=25, save_strategy='steps', save_steps=150, save_total_limit=1,
                bf16=False, fp16=False, gradient_checkpointing=True,   # no AMP scaler: LoRA math in fp32, base compute fp16 via bitsandbytes max_length=MAX_LEN, packing=False,
                assistant_only_loss=False, completion_only_loss=None, report_to='none', dataset_num_proc=2)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, callbacks=[Budget()])
print('steps planned:', len(ds) // 16 * int(EPOCHS) if EPOCHS >= 1 else int(len(ds) // 16 * EPOCHS), '| budget min', BUDGET_MIN, flush=True)
t1 = time.time(); trainer.train(); print(f'trained in {(time.time()-t1)/60:.0f} min')
trainer.model.save_pretrained('/kaggle/working/lora_adapter'); tok.save_pretrained('/kaggle/working/lora_adapter')
""")

md("## Evaluate on the 300 human-labelled test calls (greedy, JSON parsed)")

code(r"""
model.eval(); model.config.use_cache = True
tok.padding_side = 'left'
def gen(texts, bs=8):
    outs = []
    for i in range(0, len(texts), bs):
        msgs = [[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': 'Transcript:\n' + clip(t)}] for t in texts[i:i+bs]]
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    return outs
t1 = time.time()
raw = gen([test_tx[f]['dialogue'] for f in test.file])
print(f'generated {len(raw)} in {time.time()-t1:.0f}s; sample:', raw[0])
def parse(s):
    m = re.search(r'\{.*\}', s, re.S)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}
pred = [parse(s) for s in raw]
test['pred_sub'] = [p.get('sub_issue', '') for p in pred]; test['pred_res'] = [p.get('resolved_on_call', None) for p in pred]
valid = test.pred_sub.isin(by_sub); print('valid ids', valid.mean().round(3))
exact = (test.pred_sub == test.sub_issue).mean()
alt = ((test.pred_sub == test.sub_issue) | ((test.secondary_sub_issue != '') & (test.pred_sub == test.secondary_sub_issue))).mean()
grp = (test.pred_sub.map(lambda s: g2.get(s, s)) == test.sub_issue.map(lambda s: g2.get(s, s))).mean()
cat = (test.pred_sub.map(lambda s: by_sub.get(s, ('?',))[0]) == test.issue).mean()
print(f'TEST (n={len(test)}): exact {exact:.3f} | incl. secondary {alt:.3f} | resolution-group {grp:.3f} | category {cat:.3f}')
res_gold = test.file.map(resolved); res_pred = test.pred_res.map(lambda v: v is True)
print('resolved_on_call agreement with portal:', (res_gold == res_pred).mean().round(3))
test.assign(raw=raw).to_csv('/kaggle/working/test_predictions.csv', index=False)
json.dump({'exact': exact, 'alt': alt, 'group': grp, 'category': cat, 'n': int(len(test)), 'base': BASE, 'epochs': EPOCHS,
           'train_examples': len(ds)}, open('/kaggle/working/metrics.json', 'w'), indent=1)
""")

md("## Export: merge LoRA → fp16 → GGUF (f16 and Q4_K_M) for the laptop")

code(r"""
if EXPORT_GGUF:
    del model, trainer; import gc; gc.collect(); torch.cuda.empty_cache()
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map={'': 'cpu'}, low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, '/kaggle/working/lora_adapter').merge_and_unload()
    merged.save_pretrained('/kaggle/tmp/merged', safe_serialization=True); tok.save_pretrained('/kaggle/tmp/merged')
    del merged, base; gc.collect()
    !git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/tmp/llama.cpp
    !pip install -q -r /kaggle/tmp/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt 2>/dev/null || pip install -q gguf sentencepiece
    !python /kaggle/tmp/llama.cpp/convert_hf_to_gguf.py /kaggle/tmp/merged --outfile /kaggle/tmp/otr-ft-f16.gguf --outtype f16
    !cmake -S /kaggle/tmp/llama.cpp -B /kaggle/tmp/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null && cmake --build /kaggle/tmp/llama.cpp/build --target llama-quantize -j 4 > /dev/null
    !/kaggle/tmp/llama.cpp/build/bin/llama-quantize /kaggle/tmp/otr-ft-f16.gguf /kaggle/working/otr-ft-Q4_K_M.gguf Q4_K_M > /dev/null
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
out = Path(__file__).parent / "ft"
out.mkdir(exist_ok=True)
(out / "callai_otr_ft.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"yashchaudhary752002/{a.slug}", "title": a.slug, "code_file": "callai_otr_ft.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
    "enable_tpu": "false", "enable_internet": "true",
    "dataset_sources": ["yashchaudhary752002/callai-otr-data"],
    "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
print("wrote", out / "callai_otr_ft.ipynb", len(CELLS), "cells; slug", a.slug)
