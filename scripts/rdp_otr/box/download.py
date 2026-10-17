"""Download the recordings listed in calls.csv (file,url,duration_s) to <rec>/<file>.wav, 16 at a time.
Resumable: files already there are skipped; a failed file is retried 4 times, then listed in download_failures.txt.
    python box\\download.py C:\\otr\\calls.csv C:\\otr\\rec [limit]
Writes <rec>\\..\\work\\download.done when finished (the transcriber waits for it).
"""
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

src, rec = Path(sys.argv[1]), Path(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
work = Path(sys.argv[4]) if len(sys.argv) > 4 else rec.parent / "work"
rec.mkdir(parents=True, exist_ok=True)
work.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(src.open(encoding="utf-8")))
if limit:
    rows = rows[:limit]
todo = [r for r in rows if not (rec / f"{r['file']}.wav").exists()]
print(f"{len(rows)} recordings, {len(todo)} to download", flush=True)
client = httpx.Client(timeout=120, follow_redirects=True, limits=httpx.Limits(max_connections=32))


def get(r: dict) -> str | None:
    dst, err = rec / f"{r['file']}.wav", ""
    for attempt in range(4):
        try:
            tmp = dst.with_name(dst.name + ".part")
            with client.stream("GET", r["url"]) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(1 << 20):
                        fh.write(chunk)
            tmp.replace(dst)
            return None
        except Exception as e:  # noqa: BLE001 - retried, then reported
            err = repr(e)
            time.sleep(2 * (attempt + 1))
    return f"{r['file']}\t{err}"


t0, fails = time.time(), []
with ThreadPoolExecutor(16) as ex:
    for i, res in enumerate(ex.map(get, todo), 1):
        if res:
            fails.append(res)
        if i % 500 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} downloaded, {len(fails)} failed, {(time.time() - t0) / 60:.1f} min", flush=True)
(work / "download_failures.txt").write_text("\n".join(fails), encoding="utf-8")
(work / "download.done").write_text(f"{len(rows) - len(fails)} ok, {len(fails)} failed", encoding="utf-8")
print(f"downloads done: {len(rows) - len(fails)} ok, {len(fails)} failed", flush=True)
