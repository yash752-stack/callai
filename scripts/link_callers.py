"""Link the portal's per-caller export (Downloads/callers-2026-09-19-to-2026-09-24.xlsx) to our calls.

The callers file has one row per caller number (19-24 Sep): call counts, agent of the latest call, latest
category, and a 'Latest Call ID' that is NOT the recording file id. It covers exactly the same 14,204 calls as
the big call report for those days. The only shared key is time: the callers file's 'Last Call' / 'First Call'
stamps are the END time of that call (median 1.1 s after the call report's 'Call End Time'). Each caller's
latest (and first) call is matched to the nearest call-report row ending within 3 s, one-to-one, preferring
rows with the same status (Received / Missed).

Caller numbers are personal data: only a salted hash is written (enough to group repeat callers).

    python scripts/link_callers.py
Writes data/otr/callers_linked.csv (file, caller_hash, which=latest|first, agent, status, ...) and
out/callers_analytics.txt.
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CALLERS = Path(r"C:\Users\yash.chaudhary\Downloads\callers-2026-09-19-to-2026-09-24.xlsx")
REPORT = Path(r"C:\Users\yash.chaudhary\Downloads\call-report-all-to-today_focused&raw.xlsx")
TOL_S = 3.0
SALT = "callai-otr"


def h(num) -> str:
    s = str(num).strip()
    s = s[:-2] if s.endswith(".0") else s
    return hashlib.sha1((SALT + s).encode()).hexdigest()[:12]


def main():
    new = pd.read_excel(CALLERS)
    old = pd.read_excel(REPORT, "Calls")
    old["te"] = pd.to_datetime(old["Call End Time"], errors="coerce")
    old["file"] = old["Recording URL"].astype(str).str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0]
    old.loc[old["Recording URL"].isna(), "file"] = ""
    old = old[old.te.notna()].reset_index(drop=True)
    te = old.te.values.astype("datetime64[ms]").astype(np.int64)
    order = np.argsort(te)
    te_sorted = te[order]

    # candidate pairs (caller row, which, report row, |dt|)
    cands = []
    for which, col in (("latest", "Last Call"), ("first", "First Call")):
        t = pd.to_datetime(new[col]).values.astype("datetime64[ms]").astype(np.int64) - 1060  # median offset
        for i, ti in enumerate(t):
            if which == "first" and new.Calls.iloc[i] < 2:
                continue
            lo = np.searchsorted(te_sorted, ti - TOL_S * 1000)
            hi = np.searchsorted(te_sorted, ti + TOL_S * 1000)
            for k in range(lo, hi):
                j = order[k]
                d = abs(te_sorted[k] - ti) / 1000.0
                status_ok = which != "latest" or str(old.Status.iloc[j]) == str(new["Latest Status"].iloc[i])
                cands.append((0 if status_ok else 1, d, i, which, j))
    cands.sort()
    used_rows, used_callers, links = set(), set(), []
    for pen, d, i, which, j in cands:
        if j in used_rows or (i, which) in used_callers:
            continue
        used_rows.add(j)
        used_callers.add((i, which))
        links.append((i, which, j, d, pen == 0))
    rows = []
    for i, which, j, d, st_ok in links:
        r, o = new.iloc[i], old.iloc[j]
        rows.append({
            "file": o["file"], "which": which, "caller_hash": h(r["Caller Number"]), "caller_calls": int(r["Calls"]),
            "caller_answered": int(r["Answered"]), "caller_missed": int(r["Missed"]),
            "agent": r["Latest Agent"] if which == "latest" else "", "status": o["Status"],
            "status_match": bool(st_ok) if which == "latest" else "", "dt_s": round(d, 2),
            "call_end": o["Call End Time"], "duration_s": o["Call Duration (s)"],
            "category_callers": r["Category"] if which == "latest" else "",
            "sub_category_callers": r["Sub-Category"] if which == "latest" else "",
            "category_report": o["Call Category"], "sub_category_report": o["Sub-Category"],
            "resolution_caller": r["Resolution"], "call_resolved_caller": r["Call Resolved"] if which == "latest" else "",
        })
    df = pd.DataFrame(rows)
    out = ROOT / "data/otr/callers_linked.csv"
    df.to_csv(out, index=False, encoding="utf-8")

    L = df[df.which == "latest"]
    rec = pd.read_csv(ROOT / "kaggle/asr_input/otr_recordings.csv", encoding="utf-8-sig")
    have = set(rec.file.astype(str))
    lines = []
    add = lines.append
    add(f"Callers file: {len(new)} callers, {int(new.Calls.sum())} calls, {int(new.Answered.sum())} answered (19-24 Sep).")
    add(f"Linked latest calls: {len(L)} of {len(new)} ({(L.status_match == True).sum()} with the same status); "
        f"first calls of repeat callers: {(df.which == 'first').sum()} of {(new.Calls >= 2).sum()}.")
    lr = L[L.status == "Received"]
    add(f"Linked answered latest calls with a recording: {(lr.file != '').sum()}; with our recording/transcript set: "
        f"{lr.file.isin(have).sum()}; agent known: {lr.agent.notna().sum()}.")
    both = lr[lr.category_callers.notna() & lr.category_report.notna()]
    if len(both):
        add(f"Category agreement callers file vs call report on the same call: {(both.category_callers == both.category_report).mean():.3f} "
            f"(sub-category {(both.sub_category_callers == both.sub_category_report).mean():.3f}, n={len(both)}).")
    # repeat callers (from the callers file alone)
    c = new.Calls
    add("")
    add("Repeat callers (19-24 Sep):")
    for lo, hi, name in ((1, 1, "1 call"), (2, 2, "2 calls"), (3, 5, "3-5 calls"), (6, 10, "6-10 calls"), (11, 10**6, "11+ calls")):
        m = (c >= lo) & (c <= hi)
        add(f"  {name:10s} callers {m.sum():5d} ({m.mean():.1%}) | calls {int(c[m].sum()):6d} ({c[m].sum() / c.sum():.1%})")
    never = (new.Answered == 0)
    add(f"  callers never answered in the window: {never.sum()} ({never.mean():.1%}); they made {int(c[never].sum())} calls")
    add(f"  callers answered but called again afterwards (answered >= 1 and calls > answered): "
        f"{((new.Answered >= 1) & (new.Calls > new.Answered)).sum()}")
    add(f"  answered 2+ times: {(new.Answered >= 2).sum()} callers ({(new.Answered >= 2).mean():.1%}); "
        f"portal marks {(new.Resolution == 'Resolved').mean():.1%} of callers Resolved")
    ag = new[new["Latest Status"] == "Received"]["Latest Agent"].value_counts()
    add(f"Agents on latest answered calls: {len(ag)} ({', '.join(f'{k} {v}' for k, v in ag.head(14).items())})")
    txt = chr(10).join(lines)
    (ROOT / "out/callers_analytics.txt").write_text(txt + chr(10), encoding="utf-8")
    print(txt)
    with (ROOT / "out/progress.log").open("a", encoding="utf-8") as fh:
        fh.write(datetime.now().strftime("%d %b %H:%M") + f"  New callers file linked: {len(L)} latest calls matched by end time, "
                 f"{lr.file.isin(have).sum()} are answered calls in our recording set (agent known)." + chr(10))


if __name__ == "__main__":
    main()
