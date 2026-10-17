"""Build retrieval-augmented fine-tuning data for the OTR classifier: train the model the way we serve it.

Each example is the production prompt — the transcript plus the six nearest labelled calls, retrieved from
a pool that excludes the call itself — and the answer is the label JSON. Fine-tuning on transcript-only
prompts (the earlier attempts) teaches the model to ignore retrieval, which is where our gain comes from.

    python scripts/build_ft_data.py            # -> kaggle/otr_data/ft_train.jsonl (+ ft_eval.jsonl)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.retrieve import ExamplePool  # noqa: E402
from callai.taxonomy import Taxonomy  # noqa: E402

tax = Taxonomy.load(ROOT / "products/otr/taxonomy.yaml")
ctx = yaml.safe_load((ROOT / "products/otr/product.yaml").read_text(encoding="utf-8"))["context"]
G = {m: x["id"] for x in yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"] for m in x["members"]}
HUMAN_REPEAT = 3
K = 6
CLIP = 2000
EXCERPT = 200

SYSTEM = ("You label calls to the OTR (One Time Registration) helpline of the Uttar Pradesh teacher-eligibility exam. "
          "The transcript is Hindi, English or Hinglish from automatic speech recognition, so read for meaning. "
          "You are given similar calls that were already labelled by hand; use them, but decide from THIS call's "
          "primary purpose. Reply with one JSON object: {\"issue\": <category id>, \"sub_issue\": <sub-category id>}.\n\n"
          + ctx.strip()[:1200])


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
        lab[r.file], src[r.file] = r.sub_issue, "portal"
for r in human.itertuples():
    if r.file in pool_tx and r.sub_issue in tax.by_sub:
        lab[r.file], src[r.file] = r.sub_issue, "human"
files = sorted(lab)
print(f"{len(files)} labelled calls ({sum(1 for f in files if src[f] == 'human')} human)", flush=True)

# the retrieval pool the served system uses: human labels only
h_files = [f for f in files if src[f] == "human"]
pool = ExamplePool([pool_tx[f] for f in h_files], [lab[f] for f in h_files], [""] * len(h_files))
POOL_E = np.asarray(pool.emb, dtype=np.float32)
ALL_E = {f: v for f, v in zip(files, np.asarray(ExamplePool([pool_tx[f] for f in files], [lab[f] for f in files], [""] * len(files)).emb, dtype=np.float32))}
TEST_E = {f: v for f, v in zip(gold.file, np.asarray(ExamplePool([test_tx[f] for f in gold.file], ["x"] * len(gold), [""] * len(gold)).emb, dtype=np.float32))}


def prompt(text: str, vec, exclude_file: str | None) -> str:
    sims = POOL_E @ vec
    order = np.argsort(-sims)
    shown = []
    for i in order:
        f = h_files[i]
        if f == exclude_file:
            continue
        shown.append(f"- [{lab[f]}] {pool_tx[f][:EXCERPT].replace(chr(10), ' | ')}")
        if len(shown) == K:
            break
    return ("Similar calls already labelled by hand:\n" + "\n".join(shown)
            + "\n\nTranscript to label:\n" + text[:CLIP])


rows = []
for f in files:
    msg = {"messages": [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt(pool_tx[f], ALL_E[f], f)},
                        {"role": "assistant", "content": json.dumps({"issue": tax.by_sub[lab[f]][0].id, "sub_issue": lab[f]})}]}
    rows.extend([msg] * (HUMAN_REPEAT if src[f] == "human" else 1))
rng = np.random.default_rng(7)
rng.shuffle(rows)
out = ROOT / "kaggle/otr_data/ft_train.jsonl"
out.write_text("".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows), encoding="utf-8")
print(f"wrote {out} with {len(rows)} training examples", flush=True)

ev = []
for r in gold.itertuples():
    ev.append({"file": r.file, "gold_sub": r.sub_issue, "gold_group": G.get(r.sub_issue, r.sub_issue),
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": prompt(test_tx[r.file], TEST_E[r.file], None)}]})
out2 = ROOT / "kaggle/otr_data/ft_eval.jsonl"
out2.write_text("".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in ev), encoding="utf-8")
print(f"wrote {out2} with {len(ev)} eval calls (prompts identical in shape to training)", flush=True)
lens = [len(r["messages"][0]["content"]) + len(r["messages"][1]["content"]) for r in rows[:500]]
print(f"prompt chars p50 {int(np.percentile(lens, 50))} p95 {int(np.percentile(lens, 95))} (~{int(np.percentile(lens, 95) / 3.2)} tokens at p95)", flush=True)
