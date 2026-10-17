"""Merge rewritten sub-category definitions (out/tax_rewrite/<category>.yaml) into products/otr/taxonomy.yaml.
Ids and names must match exactly; the previous taxonomy is kept as taxonomy_v1.yaml."""
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
tax_p = ROOT / "products/otr/taxonomy.yaml"
tax = yaml.safe_load(tax_p.read_text(encoding="utf-8"))
frag_dir = ROOT / "out/tax_rewrite"
changed = 0
for issue in tax["issues"]:
    f = frag_dir / f"{issue['id']}.yaml"
    if not f.exists():
        print(f"missing fragment for {issue['id']}")
        continue
    frag = yaml.safe_load(f.read_text(encoding="utf-8"))["sub_issues"]
    by_id = {s["id"]: s for s in frag}
    ids_old = [s["id"] for s in issue["sub_issues"]]
    extra = set(by_id) - set(ids_old)
    missing = set(ids_old) - set(by_id)
    if extra or missing:
        print(f"{issue['id']}: extra {extra} missing {missing}")
    for s in issue["sub_issues"]:
        n = by_id.get(s["id"])
        if not n:
            continue
        desc = " ".join(str(n.get("description", "")).split())
        cues = [str(c) for c in (n.get("cues") or [])][:8]
        if desc and desc != s.get("description"):
            s["description"] = desc
            changed += 1
        if cues:
            s["cues"] = cues
if not (ROOT / "products/otr/taxonomy_v1.yaml").exists():
    shutil.copy(tax_p, ROOT / "products/otr/taxonomy_v1.yaml")
tax_p.write_text(yaml.safe_dump(tax, allow_unicode=True, sort_keys=False, width=110), encoding="utf-8")
print(f"updated {changed} descriptions -> {tax_p}")
sys.path.insert(0, str(ROOT))
from callai.taxonomy import Taxonomy  # noqa: E402

t = Taxonomy.load(tax_p)
print("taxonomy loads:", len(t.by_sub), "sub-categories; prompt block", len(t.prompt_block()), "chars")
