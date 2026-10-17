"""Human-quality labelling at scale: export transcript batches for independent labellers, merge, adjudicate.

    python scripts/label_batches.py export --product otr --transcripts data/otr/test_transcripts.jsonl \
        --exclude data/otr/test_labels_human100.csv --out out/labelling/otr_test --batch 25
    python scripts/label_batches.py merge --out out/labelling/otr_test
    python scripts/label_batches.py finalize --out out/labelling/otr_test --labels data/otr/test_labels_human300.csv \
        --base data/otr/test_labels_human100.csv

Protocol (the one that produced the human100 / pool_human200 references): two labellers read the same batch
independently and write <batch>_A.csv / <batch>_B.csv (file|issue|sub_issue|confidence|secondary_sub_issue|note).
`merge` keeps agreements (same sub_issue, or one's secondary equals the other's primary -> confidence high/medium)
and writes adjudication_NN.md for the rest; an adjudicator writes adjudication_NN.csv; `finalize` combines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COLS = ["file", "issue", "sub_issue", "confidence", "secondary_sub_issue", "note"]

INSTRUCTIONS = """# Labelling instructions ({product})

You are labelling helpline call transcripts into the taxonomy below. Work call by call, independently,
without guessing what another labeller would say.

For each call decide:
- `sub_issue`: the ONE sub-category that matches the caller's PRIMARY purpose (what they actually called about,
  not what the agent talked about). `issue` is its parent category id.
- `confidence`: `high` (clear), `medium` (fits but another sub-category is arguable), `low` (transcript too
  garbled / too short to be sure; the call is still labelled with your best guess).
- `secondary_sub_issue`: optional; a second sub-category if the call genuinely had two purposes or if two
  sub-categories fit equally well. Leave empty otherwise.
- `note`: 5-15 words of evidence from the call (what was said) that decided the label.

Rules:
- Use ONLY ids from the taxonomy (`sub_issue` ids are unique). Never invent ids.
- The transcripts are machine transcriptions of Hindi / Hinglish / English calls: names, numbers and some words
  are garbled. Read for meaning.
- If the caller only asks a general "how do I / when / what is" question, choose the matching enquiry
  sub-category rather than a problem sub-category.
- If the call is blank, only hold music, a wrong number or unintelligible, use the taxonomy's unclassified /
  not_classified sub-category with confidence high and say why in the note.

Output: write a CSV file with EXACTLY this header and one row per call (all calls of the batch, same order):

    file|issue|sub_issue|confidence|secondary_sub_issue|note

Use `|` as the separator (notes may contain commas), no quotes, one line per call, nothing else in the file.
"""


def load_tax(product: str):
    from callai.taxonomy import Taxonomy

    return Taxonomy.load(ROOT / "products" / product / "taxonomy.yaml")


def tax_block(tax) -> str:
    lines = []
    for i in tax.issues:
        lines.append(f"\n## {i.id} — {i.name}\n{i.description}")
        for s in i.sub_issues:
            cue = f"  (e.g. {', '.join(s.cues[:4])})" if getattr(s, "cues", None) else ""
            lines.append(f"- `{s.id}` — {s.name}: {s.description}{cue}")
    return "\n".join(lines)


def export(a) -> None:
    tax = load_tax(a.product)
    rows = [json.loads(l) for l in Path(a.transcripts).read_text(encoding="utf-8").splitlines() if l.strip()]
    done = set()
    for x in a.exclude or []:
        done |= set(pd.read_csv(x, dtype=str).file)
    rows = [r for r in rows if r["file"] not in done]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "INSTRUCTIONS.md").write_text(INSTRUCTIONS.format(product=a.product) + "\n# Taxonomy\n" + tax_block(tax) + "\n",
                                        encoding="utf-8")
    for b in range(0, len(rows), a.batch):
        chunk = rows[b: b + a.batch]
        n = b // a.batch + 1
        parts = [f"# Batch {n:02d} — {len(chunk)} calls\n"]
        for r in chunk:
            parts.append(f"\n## file: {r['file']}\nduration {float(r.get('duration_s') or 0):.0f} s, {r.get('words', '?')} words\n\n```\n{r['dialogue'].strip()}\n```\n")
        (out / f"batch_{n:02d}.md").write_text("".join(parts), encoding="utf-8")
    print(f"{len(rows)} calls -> {(len(rows) + a.batch - 1) // a.batch} batches in {out}")


def read_labels(p: Path, tax) -> pd.DataFrame:
    df = pd.read_csv(p, sep="|", dtype=str, engine="python", skipinitialspace=True, quoting=3).fillna("")  # 3 = QUOTE_NONE: notes may contain quotes
    df.columns = [c.strip() for c in df.columns]
    for c in COLS:
        if c not in df:
            df[c] = ""
        df[c] = df[c].astype(str).str.strip().str.strip("`")
    bad = df[~df.sub_issue.isin(tax.by_sub)]
    if len(bad):
        print(f"  WARNING {p.name}: {len(bad)} rows with unknown sub_issue: {bad.sub_issue.tolist()[:5]}")
    df["issue"] = df.sub_issue.map(lambda s: tax.by_sub[s][0].id if s in tax.by_sub else df.loc[df.sub_issue == s, 'issue'].iloc[0])
    return df[COLS]


def merge(a) -> None:
    tax = load_tax(a.product)
    out = Path(a.out)
    agreed, todo = [], []
    for bm in sorted(out.glob("batch_*.md")):
        n = bm.stem.split("_")[1]
        pa, pb = out / f"batch_{n}_A.csv", out / f"batch_{n}_B.csv"
        if not (pa.exists() and pb.exists()):
            print(f"batch {n}: waiting for labellers ({pa.exists()}, {pb.exists()})")
            continue
        A, B = read_labels(pa, tax).set_index("file"), read_labels(pb, tax).set_index("file")
        text = bm.read_text(encoding="utf-8")
        files = [l.split("file: ")[1].strip() for l in text.splitlines() if l.startswith("## file: ")]
        adj = []
        for f in files:
            if f not in A.index or f not in B.index:
                print(f"  batch {n}: {f} missing from a labeller")
                continue
            ra, rb = A.loc[f], B.loc[f]
            if ra.sub_issue == rb.sub_issue:
                conf = "high" if "low" not in (ra.confidence, rb.confidence) else "low"
                sec = ra.secondary_sub_issue if ra.secondary_sub_issue == rb.secondary_sub_issue else ""
                agreed.append(dict(file=f, issue=ra.issue, sub_issue=ra.sub_issue, confidence=conf, secondary_sub_issue=sec,
                                   note=ra.note, adjudicated=0))
            elif ra.secondary_sub_issue == rb.sub_issue or rb.secondary_sub_issue == ra.sub_issue:
                # one labeller's secondary is the other's primary: the call has two readings; keep A's primary, B's as secondary
                prim, sec = (ra, rb) if ra.confidence == "high" or rb.confidence != "high" else (rb, ra)
                agreed.append(dict(file=f, issue=prim.issue, sub_issue=prim.sub_issue, confidence="medium",
                                   secondary_sub_issue=sec.sub_issue, note=prim.note, adjudicated=0))
            else:
                adj.append((f, ra, rb))
        if adj:
            i0 = text.find("## file: ")
            blocks = {}
            for blk in text[i0:].split("\n## file: ")[0:]:
                blk = blk.lstrip("# ").lstrip()
                if blk.startswith("file: "):
                    blk = blk[6:]
                fid = blk.split("\n", 1)[0].strip()
                blocks[fid] = blk
            parts = [f"# Adjudication batch {n} — {len(adj)} disagreements\n\nTwo labellers disagreed. Read the call, then decide the "
                     f"final label (you may side with A, with B, or pick a third sub_issue if both are wrong). Write "
                     f"`adjudication_{n}.csv` with header `file|issue|sub_issue|confidence|secondary_sub_issue|note`.\n"]
            for f, ra, rb in adj:
                parts.append(f"\n## file: {f}\n- A: `{ra.sub_issue}` ({ra.confidence}) — {ra.note}\n- B: `{rb.sub_issue}` ({rb.confidence}) — {rb.note}\n\n"
                             + blocks.get(f, "").split("\n", 1)[1] if f in blocks else f"\n## file: {f}\n(transcript missing)\n")
            (out / f"adjudication_{n}.md").write_text("".join(parts), encoding="utf-8")
            todo.append((n, len(adj)))
    pd.DataFrame(agreed).to_csv(out / "agreed.csv", index=False, encoding="utf-8-sig")
    total = len(agreed) + sum(k for _, k in todo)
    print(f"agreed {len(agreed)} / {total} ({len(agreed) / max(1, total):.0%}); adjudication needed: {todo}")


def finalize(a) -> None:
    tax = load_tax(a.product)
    out = Path(a.out)
    parts = [pd.read_csv(out / "agreed.csv", dtype=str).fillna("")]
    for p in sorted(out.glob("adjudication_*.csv")):
        d = read_labels(p, tax)
        d["adjudicated"] = "1"
        parts.append(d)
    new = pd.concat(parts, ignore_index=True)
    if a.base:
        base = pd.read_csv(a.base, dtype=str).fillna("")
        new = pd.concat([base, new[~new.file.isin(base.file)]], ignore_index=True)
    new = new[["file", "issue", "sub_issue", "confidence", "secondary_sub_issue", "note", "adjudicated"]]
    new.to_csv(a.labels, index=False, encoding="utf-8-sig")
    print(f"{len(new)} labels -> {a.labels}  (confidence: {new.confidence.value_counts().to_dict()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--product", default="otr")
    e.add_argument("--transcripts", required=True)
    e.add_argument("--exclude", nargs="*")
    e.add_argument("--out", required=True)
    e.add_argument("--batch", type=int, default=25)
    e.add_argument("--limit", type=int)
    m = sub.add_parser("merge")
    m.add_argument("--product", default="otr")
    m.add_argument("--out", required=True)
    f = sub.add_parser("finalize")
    f.add_argument("--product", default="otr")
    f.add_argument("--out", required=True)
    f.add_argument("--labels", required=True)
    f.add_argument("--base")
    args = ap.parse_args()
    {"export": export, "merge": merge, "finalize": finalize}[args.cmd](args)
