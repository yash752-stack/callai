"""Call review: listen to a call and read our transcript beside Gemini's, with the differences marked.

    python scripts/call_browser.py              # http://127.0.0.1:8098, opens in the browser
    python scripts/call_browser.py --port 9000 --no-open

Runs on this machine only. The recordings carry candidates' names and phone numbers, so this is
deliberately not a shared link.

OTR: our fine-tuned transcript, the portal's Gemini transcript, both sets of labels and both summaries,
with each word only one side heard tinted in that side's colour. ConnectView: our transcript and labels
with the recording; Gemini never transcribed ConnectView, so there is nothing to compare against there.
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass
from callai.loops import collapse_loops  # noqa: E402

EXPORT = Path(r"C:\Users\yash.chaudhary\Downloads\call-report-all-to-today.xlsx")
CV_EXPORT = Path(r"C:\Users\yash.chaudhary\Downloads\ai-analysis-all-to-today.csv")
CACHE = ROOT / "out/call_browser_cache.json"
KEY = re.compile(r"[^\w]+", re.UNICODE)
TAG = re.compile(r"^\s*([A-Za-z]+)\s*:\s*")
SPEAKER = {"CANDIDATE": "Candidate", "AGENT": "Agent", "CALLER": "Candidate", "A": "A", "B": "B",
           "CCR": "Control room", "CENTRE": "Centre", "CENTER": "Centre"}


def jl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split(chr(10)) if l.strip()]


def fid(s) -> str:
    return str(s).replace(".wav", "")


# ------------------------------------------------------------------ data
def build_otr() -> dict:
    import pandas as pd

    ex = pd.read_excel(EXPORT, "Calls")
    ex["fid"] = ex["Recording URL"].astype(str).str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0]
    ex = ex[ex["Transcription"].notna()].drop_duplicates("fid", keep="last").set_index("fid")
    ours = {fid(r["file"]): r for r in jl(ROOT / "data/otr/asr_all_whisperft_repaired_tx.jsonl")}
    labels = {fid(r["file"]): r.get("segregation") or {}
              for r in jl(ROOT / "out/exp_otr_qwen4b_knnhyb_ft_portalpool_Q/results.jsonl")}
    held = {l.split(",")[0] for l in (ROOT / "data/otr/test_labels_human300.csv").read_text(encoding="utf-8").split(chr(10))[1:] if l.strip()}
    calls = {}
    for f, r in ours.items():
        if f not in ex.index:
            continue
        g = ex.loc[f]
        s = labels.get(f, {})
        calls[f] = {
            "id": f, "url": str(g["Recording URL"]),
            "dur": float(g["Call Duration (s)"]) if pd.notna(g["Call Duration (s)"]) else None,
            "when": str(g["Call Start Time"])[:16],
            "held": f in held,
            "windows": [[w[0], w[1], collapse_loops(w[2] or "")] for w in (r.get("windows") or [])],
            "gem": {"cat": str(g["Call Category"]) if pd.notna(g["Call Category"]) else "",
                    "sub": str(g["Sub-Category"]) if pd.notna(g["Sub-Category"]) else "",
                    "summary": str(g["Summary"]) if pd.notna(g["Summary"]) else "",
                    "text": str(g["Transcription"])},
            "ours": ({"cat": s.get("issue_name", ""), "sub": s.get("sub_issue_name", ""),
                      "summary": s.get("summary", "")} if s else None),
        }
    return calls


def build_cv() -> dict:
    audio = {}
    for d in ("data/recordings", "data/recordings_heldout", "data/recordings_pool"):
        for p in (ROOT / d).glob("*.wav"):
            audio[p.stem] = str(p)
    labels = {}
    for run in ("exp_cv_qwen4b_knnhyb_pool270_B", "exp_qwen14b_retrieval6_B"):
        for r in jl(ROOT / "out" / run / "results.jsonl"):
            labels.setdefault(fid(r["file"]), r.get("segregation") or {})
    calls = {}
    for r in jl(ROOT / "data/transcripts/connectview_all_asr.jsonl"):
        f = fid(r["file"])
        segs = [s for s in (r.get("segments") or []) if isinstance(s, dict) and (s.get("text") or "").strip()]
        s = labels.get(f, {})
        calls[f] = {
            "id": f, "dur": r.get("duration_s"), "audio": f in audio, "held": False,
            "windows": [[float(x.get("start", 0)), float(x.get("end", 0)), x.get("text", ""),
                         "Control room" if x.get("channel", 0) == 0 else "Centre"] for x in segs],
            "gem": None,
            "ours": ({"cat": s.get("issue_name", ""), "sub": s.get("sub_issue_name", ""),
                      "summary": s.get("summary", "")} if s else None),
        }
    return calls, audio


def build_gsssb() -> dict:
    """ConnectView's current exam (GSSSB, Gujarat): the portal's own transcript, Gemini's labels and the
    recording for every call. None of these have been through our model yet."""
    import pandas as pd

    if not CV_EXPORT.exists():
        return {}
    d = pd.read_csv(CV_EXPORT, dtype=str, encoding_errors="replace").fillna("")
    calls = {}
    for row in d.to_dict("records"):
        f = row.get("Call ID", "")
        if not f:
            continue
        try:
            dur = float(row.get("Duration (s)") or "")
        except ValueError:
            dur = None
        calls[f] = {"id": f, "url": row.get("Recording", ""), "dur": dur, "when": row.get("Date", ""), "held": False,
                    "lang": row.get("Language", ""), "direction": row.get("Direction", ""),
                    "audio": bool(row.get("Recording")), "windows": [],
                    "gem": {"cat": row.get("Gemini Category", ""), "sub": row.get("Gemini Sub-Cat", ""),
                            "summary": row.get("Summary", ""), "text": row.get("Transcription", "").replace(chr(13), "")},
                    "ours": None}
    return calls


def load() -> tuple[dict, dict, dict, dict]:
    newest = max(EXPORT.stat().st_mtime, (ROOT / "data/otr/asr_all_whisperft_repaired_tx.jsonl").stat().st_mtime,
                 CV_EXPORT.stat().st_mtime if CV_EXPORT.exists() else 0)
    if CACHE.exists() and CACHE.stat().st_mtime > newest:
        c = json.loads(CACHE.read_text(encoding="utf-8"))
        if "gsssb" in c:
            return c["otr"], c["cv"], c["audio"], c["gsssb"]
    print("first run: reading the portal export and transcripts (about a minute)...", flush=True)
    otr = build_otr()
    cv, audio = build_cv()
    gs = build_gsssb()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"otr": otr, "cv": cv, "audio": audio, "gsssb": gs}, ensure_ascii=False), encoding="utf-8")
    return otr, cv, audio, gs


# ------------------------------------------------------------------ comparison
def tokens(text: str) -> list[str]:
    return [t for t in re.split(r"\s+", text or "") if t]


def norm(t: str) -> str:
    return KEY.sub("", t.lower())


def compare(call: dict) -> dict:
    """Mark every word that only one side has. Speaker labels are shown but never compared."""
    o_tok, o_win = [], []
    for wi, w in enumerate(call["windows"]):
        for t in tokens(w[2]):
            o_tok.append(t)
            o_win.append(wi)
    g_tok, g_turn, turns = [], [], []
    for line in (call["gem"]["text"] if call["gem"] else "").split(chr(10)):
        m = TAG.match(line)
        who = SPEAKER.get(m.group(1).upper(), m.group(1).title()) if m else ""
        body = line[m.end():] if m else line
        if not body.strip():
            continue
        turns.append(who)
        for t in tokens(body):
            g_tok.append(t)
            g_turn.append(len(turns) - 1)
    o_only, g_only = [True] * len(o_tok), [bool(o_tok)] * len(g_tok)   # nothing of ours: leave Gemini untinted
    on, gn = [norm(t) for t in o_tok], [norm(t) for t in g_tok]
    for blk in difflib.SequenceMatcher(None, gn, on, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            g_only[blk.a + k] = False
            o_only[blk.b + k] = False
    ours = [{"start": w[0], "end": w[1], "who": (w[3] if len(w) > 3 else ""), "t": []} for w in call["windows"]]
    for t, wi, only in zip(o_tok, o_win, o_only):
        ours[wi]["t"].append([t, only])
    gem = [{"who": who, "t": []} for who in turns]
    for t, ti, only in zip(g_tok, g_turn, g_only):
        gem[ti]["t"].append([t, only])
    words = [x for x in on if x]
    ref = [x for x in gn if x]
    wer = None
    if ref:
        sm = difflib.SequenceMatcher(None, ref, words, autojunk=False)
        hits = sum(b.size for b in sm.get_matching_blocks())
        wer = round(1 - hits / max(len(ref), 1), 3)
    return {"ours": [w for w in ours if w["t"]], "gem": [g for g in gem if g["t"]],
            "o_only": sum(o_only), "g_only": sum(g_only), "o_n": len(o_tok), "g_n": len(g_tok), "wer": wer}


# ------------------------------------------------------------------ http
def agree(c: dict, k: str):
    if not c.get("ours") or not c.get("gem"):
        return None
    return (c["ours"].get(k) or "") == (c["gem"].get(k) or "")


def listing(calls: dict, product: str, q: str, flt: str, page: int, size: int = 80) -> dict:
    out = []
    ql = (q or "").strip().lower()
    for c in calls.values():
        if flt == "held" and not c.get("held"):
            continue
        if flt == "audio" and product == "cv" and not c.get("audio"):
            continue
        if flt == "sub" and agree(c, "sub") is not False:
            continue
        if flt == "cat" and agree(c, "cat") is not False:
            continue
        if flt == "labelled" and not c.get("ours"):
            continue
        if flt == "gu" and "gujarati" not in (c.get("lang") or "").lower():
            continue
        if flt == "hi" and (c.get("lang") or "").lower() not in ("hindi", "hindi, english"):
            continue
        if flt.startswith("cat:") and (c.get("gem") or {}).get("cat") != flt[4:]:
            continue
        if ql:
            hay = " ".join([c["id"], (c.get("gem") or {}).get("sub", ""), (c.get("ours") or {}).get("sub", ""),
                            (c.get("gem") or {}).get("cat", "")]).lower()
            if ql not in hay:
                continue
        out.append(c)
    out.sort(key=lambda c: (not c.get("held"), c["id"]))
    rows = [{"id": c["id"], "dur": c.get("dur"), "held": c.get("held"), "audio": c.get("audio", True),
             "gsub": (c.get("gem") or {}).get("sub", ""), "osub": (c.get("ours") or {}).get("sub", ""),
             "sub": agree(c, "sub"), "cat": agree(c, "cat"), "lang": c.get("lang", "")} for c in out[page * size:(page + 1) * size]]
    return {"total": len(out), "page": page, "size": size, "rows": rows}




# ------------------------------------------------------------------ audio
AUDIO_CACHE = ROOT / "out/audio_cache"
TARGET_DBFS = -16.0


def loud_wav(raw: bytes) -> bytes:
    """Telephone recordings sit around -22 to -28 dBFS: on laptop speakers that is close to inaudible.
    Raise speech to about -16 dBFS. A plain gain would clip, because these calls carry clicks at full
    scale, so the boost goes through a soft limiter (tanh) that rounds peaks instead of cutting them."""
    import io

    import numpy as np
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(x ** 2))) or 1e-6
    gain = min(10 ** ((TARGET_DBFS - 20 * np.log10(rms)) / 20), 8.0)
    y = np.tanh(x * gain) / np.tanh(1.0)          # soft limit, then rescale so a unit peak stays near 1
    y = np.clip(y, -0.99, 0.99)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def audio_bytes(product: str, cid: str) -> bytes | None:
    AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    cached = AUDIO_CACHE / f"{product}_{cid}.wav"
    if cached.exists():
        return cached.read_bytes()
    if product in ("otr", "cv"):
        c = (OTR if product == "otr" else GSSSB).get(cid)
        if not c or not c.get("url"):
            return None
        import urllib.request
        raw = urllib.request.urlopen(c["url"], timeout=60).read()
    else:
        path = AUDIO.get(cid)
        if not path:
            return None
        raw = Path(path).read_bytes()
    out = loud_wav(raw)
    cached.write_bytes(out)
    return out


PAGE = (ROOT / "scripts/call_browser.html")


class H(BaseHTTPRequestHandler):
    def send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_audio(self, data: bytes):
        """Byte ranges matter: browsers stream and seek <audio> with Range requests."""
        size, rng = len(data), self.headers.get("Range")
        start, end = 0, size - 1
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a) if a else max(0, size - int(b))
            end = int(b) if (a and b) else size - 1
        end = min(end, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data[start:end + 1])

    def do_HEAD(self):  # noqa: N802
        self.do_GET()

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        product = q.get("p", "otr")
        calls = {"otr": OTR, "cv": GSSSB, "mppsc": CV}.get(product, OTR)
        if u.path == "/":
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/calls":
            body = listing(calls, product, q.get("q", ""), q.get("f", {"otr": "held", "mppsc": "audio"}.get(product, "all")),
                           int(q.get("page", 0)))
            return self.send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
        if u.path == "/api/call":
            c = calls.get(q.get("id", ""))
            if not c:
                return self.send(404, b'{"error":"no such call"}', "application/json")
            body = {"id": c["id"], "dur": c.get("dur"), "when": c.get("when"), "held": c.get("held"),
                    "audio": (f"/audio/{product}/{c['id']}" if (product != "mppsc" or c.get("audio")) else None),
                    "lang": c.get("lang", ""), "direction": c.get("direction", ""),
                    "ours_lbl": c.get("ours"), "gem_lbl": ({k: c["gem"][k] for k in ("cat", "sub", "summary")} if c.get("gem") else None),
                    **compare(c)}
            return self.send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
        if u.path.startswith("/audio/"):
            parts = u.path.strip("/").split("/")
            if len(parts) != 3:
                return self.send(404, b"no recording", "text/plain")
            try:
                data = audio_bytes(parts[1], parts[2])
            except Exception as e:  # noqa: BLE001
                return self.send(502, f"could not fetch the recording: {e}".encode(), "text/plain")
            if data is None:
                return self.send(404, b"no recording", "text/plain")
            return self.send_audio(data)
        return self.send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    OTR, CV, AUDIO, GSSSB = load()
    print(f"OTR: {len(OTR):,} calls with both transcripts ({sum(1 for c in OTR.values() if c['held'])} held-out, "
          f"{sum(1 for c in OTR.values() if c['ours'])} with our labels)")
    print(f"ConnectView GSSSB: {len(GSSSB):,} calls, all playable, portal transcript + Gemini labels")
    print(f"ConnectView MPPSC (older): {len(CV):,} calls, {sum(1 for c in CV.values() if c['audio'])} with a recording on this machine")
    url = f"http://127.0.0.1:{a.port}"
    print(f"call review on {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
