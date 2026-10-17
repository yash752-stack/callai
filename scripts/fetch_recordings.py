"""Download OTR call recordings listed in the Excel for a set of file ids.

    python scripts/fetch_recordings.py data/otr/pool_transcripts.jsonl data/otr/recordings_pool
Skips files already present; 4 parallel downloads; logs failures to <out>/failed.txt.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
xl = r"C:\Users\yash.chaudhary\Downloads\call-report-all-to-today_focused&raw.xlsx"
c = pd.read_excel(xl, "Calls")
c = c[c["Recording URL"].notna()]
url = {str(u).rsplit("/", 1)[-1].rsplit(".", 1)[0]: str(u) for u in c["Recording URL"]}
ids = [json.loads(l)["file"] for l in open(src, encoding="utf-8") if l.strip()]
todo = [f for f in ids if f in url and not (out / f"{f}.wav").exists()]
print(f"{len(ids)} ids, {len(todo)} to download", flush=True)
failed = []


def get(f):
    try:
        r = requests.get(url[f], timeout=120)
        r.raise_for_status()
        (out / f"{f}.wav").write_bytes(r.content)
        return True
    except Exception as e:  # noqa: BLE001
        failed.append(f"{f}\t{e}")
        return False


with ThreadPoolExecutor(4) as ex:
    for i, ok in enumerate(ex.map(get, todo), 1):
        if i % 100 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
(out / "failed.txt").write_text("\n".join(failed), encoding="utf-8")
print(f"done: {len(todo) - len(failed)} downloaded, {len(failed)} failed", flush=True)
