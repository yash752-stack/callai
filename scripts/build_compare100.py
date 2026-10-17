"""100 OTR test calls side by side: the recording, Gemini's (portal) transcript vs ours (fine-tuned Whisper), Gemini's
category / sub-category vs our standard 4B pipeline's (Qwen3-4B, knn_hybrid over the labelled pool, on OUR transcript).
    python scripts/build_compare100.py [--n 100] [--seed 7]
-> out/compare100/compare100.html (open in a browser; plays the local recordings) + compare100.csv (Excel).
LOCAL ONLY: transcripts and recordings hold callers' personal data - do not publish or upload these files.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import re
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--share", action="store_true",
                help="also write ONE self-contained file to share: recordings embedded as 16 kbps MP3 (~40 MB)")
ap.add_argument("--run", default="out/exp_otr_qwen4b_knnhyb_ft_portalpool_Q",
                help="our end-to-end run: 4B knn_hybrid on our fine-tuned Whisper transcripts (set Q)")
a = ap.parse_args()

try:
    import jiwer
except ImportError:
    jiwer = None
# the normaliser of scripts/asr_compare.py (the metric behind the 24% figure; that file is a script, not importable)
SPEAKER = re.compile(r"^\s*(?:[A-B]|AGENT|CANDIDATE|CALLER)\s*[:\-]\s*", re.I | re.M)
PUNCT = re.compile(r"[^\w\sऀ-ॿ]+")
FILLER = {"hello", "haan", "ha", "ji", "hmm", "han", "acha", "ok", "okay", "yeah", "yes", "hm"}


def norm(t: str) -> str:
    t = SPEAKER.sub(" ", t or "")
    if re.search(r"[ऀ-ॿ]", t):
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
        t = t.replace(chr(0x911), chr(0x913)).replace(chr(0x949), chr(0x94B))
        t = transliterate(t, sanscript.DEVANAGARI, sanscript.ITRANS)
        t = t.replace(".N", "n").replace(".n", "n").replace(".m", "n").replace("M", "n").replace("~N", "n").replace("~n", "n")
    t = re.sub(r"\b(?:ma['’]?a?m|madam|maam)\b", "maam", t, flags=re.I)
    t = PUNCT.sub(" ", t.lower())
    return " ".join(w for w in t.split() if w not in FILLER)


def words_differ(ref: str, hyp: str) -> float | None:
    r, h = norm(ref), norm(hyp)
    if not r:
        return None
    if jiwer:
        return jiwer.wer(r, h)
    rw, hw = r.split(), h.split()                      # word edit distance
    d = list(range(len(hw) + 1))
    for i, x in enumerate(rw, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(hw, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1] / len(rw)


tax = yaml.safe_load((ROOT / "products/otr/taxonomy.yaml").read_text(encoding="utf-8"))
CAT = {i["id"]: i["name"] for i in tax["issues"]}
SUB = {s["id"]: (s["name"], i["id"]) for i in tax["issues"] for s in i.get("sub_issues", [])}
groups = yaml.safe_load((ROOT / "products/otr/groups.yaml").read_text(encoding="utf-8"))["groups"]
GROUP = {m: g["id"] for g in groups for m in g.get("members", [])}

ours = {r["file"]: r for r in csv.DictReader((ROOT / a.run / "results.csv").open(encoding="utf-8"))}
gem_lb = {r["file"]: r for r in csv.DictReader((ROOT / "data/otr/test_labels.csv").open(encoding="utf-8"))}
gem_tx = {}
for line in (ROOT / "data/otr/test_transcripts.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        j = json.loads(line)
        gem_tx[j["file"]] = j.get("dialogue", "")
rec = ROOT / "data/otr/recordings_test"
ids = sorted(f for f in ours if f in gem_lb and f in gem_tx and (rec / f"{f}.wav").exists() and not ours[f].get("error"))
pick = sorted(random.Random(a.seed).sample(ids, min(a.n, len(ids))))

out = ROOT / "out/compare100"
aud = out / "audio"                                    # the recordings next to the page: browsers refuse media from
aud.mkdir(parents=True, exist_ok=True)                 # other folders of a local file:// page
for f in pick:
    dst = aud / f"{f}.wav"
    if not dst.exists():
        try:
            os.link(rec / f"{f}.wav", dst)             # hard link: no extra disk space
        except OSError:
            shutil.copy2(rec / f"{f}.wav", dst)

rows = []
for n, f in enumerate(pick, 1):
    o, g = ours[f], gem_lb[f]
    gs, os_ = g.get("sub_issue", ""), o.get("sub_issue", "")
    gc = g.get("issue") or SUB.get(gs, ("", ""))[1]
    oc = o.get("issue") or SUB.get(os_, ("", ""))[1]
    wd = words_differ(gem_tx[f], o.get("dialogue", ""))
    rows.append({
        "n": n, "file": f, "duration_s": o.get("duration_s", ""), "recording": f"audio/{f}.wav",
        "play": f'=HYPERLINK("{aud / (f + ".wav")}","play")',   # Excel: click to open the recording in the media player
        "gemini_category": CAT.get(gc, gc), "gemini_sub_category": SUB.get(gs, (gs or "-",))[0],
        "our_category": o.get("issue_name") or CAT.get(oc, oc), "our_sub_category": o.get("sub_issue_name") or SUB.get(os_, (os_ or "-",))[0],
        "our_confidence": o.get("confidence", ""),
        "category_match": gc == oc, "group_match": gs == os_ or (gs in GROUP and GROUP.get(gs) == GROUP.get(os_)),
        "sub_match": gs == os_, "words_differ_pct": None if wd is None else round(100 * wd, 1),
        "gemini_transcript": gem_tx[f], "our_transcript": o.get("dialogue", ""),
    })

csv_path = out / "compare100.csv"
try:
    fh = csv_path.open("w", encoding="utf-8-sig", newline="")   # utf-8-sig: Excel reads Hindi/Hinglish
except PermissionError:                                          # open in Excel (locked): write next to it
    csv_path = out / "compare100_new.csv"
    fh = csv_path.open("w", encoding="utf-8-sig", newline="")
with fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

N = len(rows)
cat_ok = sum(r["category_match"] for r in rows)
grp_ok = sum(r["group_match"] for r in rows)
sub_ok = sum(r["sub_match"] for r in rows)
wds = sorted(r["words_differ_pct"] for r in rows if r["words_differ_pct"] is not None)
wd_med = wds[len(wds) // 2] if wds else 0
wd_mean = sum(wds) / len(wds) if wds else 0
e = html.escape


def turns(t: str) -> str:
    out_ = []
    for ln in (t or "").splitlines():
        m = re.match(r"\s*([AB])\s*:\s*(.*)", ln)
        out_.append(f'<p class="t{m.group(1)}"><b>{m.group(1)}</b> {e(m.group(2))}</p>' if m else f"<p>{e(ln)}</p>")
    return "".join(out_) or '<p class="none">(empty)</p>'


def badge(ok: bool, yes: str, no: str) -> str:
    return f'<span class="badge {"ok" if ok else "no"}">{yes if ok else no}</span>'


cards = []
for r in rows:
    flags = " ".join(k for k, v in (("cat-no", not r["category_match"]), ("grp-no", not r["group_match"]), ("sub-no", not r["sub_match"])) if v)
    wdp = "n/a" if r["words_differ_pct"] is None else f'{r["words_differ_pct"]:.0f}% words differ'
    cards.append(f"""
<article class="call {flags}" data-text="{e((r['gemini_transcript'] + ' ' + r['our_transcript'] + ' ' + r['gemini_sub_category'] + ' ' + r['our_sub_category']).lower())}">
  <header>
    <span class="num">#{r['n']}</span><span class="fid">{e(r['file'][:10])}</span><span class="dur">{float(r['duration_s'] or 0):.0f} s</span>
    <audio controls preload="none" src="@@AUDIO:{r['file']}@@"></audio>
    <span class="wd">{wdp}</span>
  </header>
  <div class="labels">
    <div><h3>Gemini</h3><p class="cat">{e(r['gemini_category'])}</p><p class="sub">{e(r['gemini_sub_category'])}</p></div>
    <div><h3>Ours <small>4B · confidence {e(str(r['our_confidence']))}</small></h3><p class="cat">{e(r['our_category'])} {badge(r['category_match'], 'same category', 'category differs')}</p>
      <p class="sub">{e(r['our_sub_category'])} {badge(r['sub_match'], 'same sub', 'sub differs')} {badge(r['group_match'], 'same group', 'group differs') if not r['sub_match'] else ''}</p></div>
  </div>
  <div class="tx">
    <div><h3>Gemini transcript</h3><div class="box">{turns(r['gemini_transcript'])}</div></div>
    <div><h3>Our transcript <small>fine-tuned Whisper</small></h3><div class="box">{turns(r['our_transcript'])}</div></div>
  </div>
</article>""")

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OTR calls: Gemini vs ours</title>
<style>
:root {{ --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --muted:#5d6678; --line:#dfe3ea; --ok:#1f7a4d; --okbg:#e3f4ea; --no:#a8321f; --nobg:#fbe7e3; --a:#2c5fb3; --b:#7a4a12; --accent:#3d4f9f; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#14171d; --card:#1c2029; --ink:#e7eaf0; --muted:#9aa3b5; --line:#2e3442; --ok:#7fd3a4; --okbg:#173326; --no:#f2a596; --nobg:#3a1f1a; --a:#8fb3f5; --b:#e0b278; --accent:#a9b6f2; }} }}
* {{ box-sizing:border-box }} body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1200px; margin:0 auto; padding:24px 16px 64px; }}
h1 {{ font-size:24px; margin:0 0 4px }} .lede {{ color:var(--muted); margin:0 0 18px; max-width:75ch }}
.stats {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:18px }}
.stat {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 14px; min-width:150px }}
.stat b {{ display:block; font-size:22px }} .stat span {{ color:var(--muted); font-size:13px }}
.bar {{ position:sticky; top:0; z-index:2; background:var(--bg); padding:10px 0; display:flex; flex-wrap:wrap; gap:8px; align-items:center; border-bottom:1px solid var(--line); margin-bottom:14px }}
.bar button {{ border:1px solid var(--line); background:var(--card); color:var(--ink); border-radius:999px; padding:6px 12px; cursor:pointer; font:inherit; font-size:14px }}
.bar button[aria-pressed="true"] {{ background:var(--accent); color:var(--card); border-color:var(--accent) }}
.bar input {{ flex:1; min-width:180px; border:1px solid var(--line); background:var(--card); color:var(--ink); border-radius:8px; padding:7px 10px; font:inherit }}
.bar .count {{ color:var(--muted); font-size:14px }}
.call {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin-bottom:14px }}
.call header {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:10px }}
.num {{ font-weight:700 }} .fid,.dur,.wd {{ color:var(--muted); font-size:13px }} audio {{ height:34px; max-width:100% }}
.labels,.tx {{ display:grid; grid-template-columns:1fr 1fr; gap:14px }}
.labels {{ margin-bottom:10px }} h3 {{ font-size:13px; color:var(--muted); margin:0 0 4px; font-weight:600 }} h3 small {{ font-weight:400 }}
.cat {{ margin:0; font-weight:600 }} .sub {{ margin:2px 0 0 }}
.badge {{ display:inline-block; font-size:12px; border-radius:6px; padding:1px 7px; margin-left:4px; font-weight:500 }}
.badge.ok {{ background:var(--okbg); color:var(--ok) }} .badge.no {{ background:var(--nobg); color:var(--no) }}
.box {{ border:1px solid var(--line); border-radius:8px; padding:8px 10px; max-height:220px; overflow:auto; font-size:14px }}
.box p {{ margin:0 0 4px }} .box b {{ display:inline-block; width:18px }} .tA b {{ color:var(--a) }} .tB b {{ color:var(--b) }} .none {{ color:var(--muted) }}
.hidden {{ display:none }}
button:focus-visible,input:focus-visible,audio:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px }}
@media (max-width:760px) {{ .labels,.tx {{ grid-template-columns:1fr }} }}
</style></head><body><main>
<h1>OTR calls: Gemini vs our pipeline</h1>
<p class="lede">{N} random calls from the 300 held-out test calls (seed {a.seed}). Ours = fine-tuned Whisper transcript, then our standard Qwen3-4B (knn_hybrid over the labelled pool) on that transcript. Gemini = the portal's transcript and labels. A and B are the two speakers. Holds callers' personal data: share only inside the team.</p>
<div class="stats">
  <div class="stat"><b>{cat_ok}/{N}</b><span>same category</span></div>
  <div class="stat"><b>{grp_ok}/{N}</b><span>same resolution group</span></div>
  <div class="stat"><b>{sub_ok}/{N}</b><span>same sub-category</span></div>
  <div class="stat"><b>{wd_mean:.0f}%</b><span>words differ from Gemini (mean; median {wd_med:.0f}%)</span></div>
</div>
<div class="bar" role="toolbar" aria-label="Filter calls">
  <button data-f="all" aria-pressed="true">All</button><button data-f="cat-no" aria-pressed="false">Category differs</button>
  <button data-f="grp-no" aria-pressed="false">Group differs</button><button data-f="sub-no" aria-pressed="false">Sub-category differs</button>
  <input type="search" placeholder="Search transcripts and labels" aria-label="Search"><span class="count"></span>
</div>
{''.join(cards)}
</main>
<script>
const cards=[...document.querySelectorAll('.call')], btns=[...document.querySelectorAll('.bar button')], q=document.querySelector('.bar input'), cnt=document.querySelector('.count');
let f='all';
function apply(){{ const s=q.value.trim().toLowerCase(); let n=0;
  cards.forEach(c=>{{ const show=(f==='all'||c.classList.contains(f))&&(!s||c.dataset.text.includes(s)); c.classList.toggle('hidden',!show); if(show)n++; }});
  cnt.textContent=n+' of '+cards.length+' calls'; }}
btns.forEach(b=>b.addEventListener('click',()=>{{ f=b.dataset.f; btns.forEach(x=>x.setAttribute('aria-pressed',x===b)); apply(); }}));
q.addEventListener('input',apply);
document.addEventListener('play',e=>{{ document.querySelectorAll('audio').forEach(x=>{{ if(x!==e.target)x.pause(); }}); }},true);
apply();
</script></body></html>"""
AUDIO = re.compile(r"@@AUDIO:([0-9a-f]+)@@")
(out / "compare100.html").write_text(AUDIO.sub(lambda m: f"audio/{m.group(1)}.wav", page), encoding="utf-8")
if a.share:                                            # one file, plays anywhere: no folders, no server
    import base64
    import io

    import soundfile as sf

    def mp3_uri(f: str) -> str:
        d, sr = sf.read(str(aud / f"{f}.wav"), dtype="int16")
        b = io.BytesIO()
        sf.write(b, d, sr, format="MP3", compression_level=0.9, bitrate_mode="CONSTANT")   # 8 kHz mono: 16 kbps
        return "data:audio/mpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")

    share = out / f"OTR_calls_Gemini_vs_ours_{N}.html"
    share.write_text(AUDIO.sub(lambda m: mp3_uri(m.group(1)), page), encoding="utf-8")
    print(f"share file: {share} ({share.stat().st_size / 1e6:.0f} MB)")
print(f"{N} calls | same category {cat_ok} | same group {grp_ok} | same sub {sub_ok} | words differ mean {wd_mean:.1f}% median {wd_med:.1f}%")
print(f"-> {out / 'compare100.html'} and {csv_path.name}")
