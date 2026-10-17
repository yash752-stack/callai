"""A live page showing the calls this machine has handled: transcript, label, confidence, review flag.

    python scripts/result_display.py                 # serves http://127.0.0.1:8099 and opens it
    python scripts/result_display.py --port 9000 --no-open

Reads data/live/live_results.jsonl on every request, so leave the page open while calls come in and
it refreshes itself every 5 seconds. Nothing is cached and nothing is written.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
LOG = ROOT / "data/live/live_results.jsonl"
_HINGLISH: dict[str, str] = {}   # raw Devanagari -> Roman, so a 5 s refresh does not re-ask the LLM


def hinglish(text: str) -> str:
    if not text:
        return ""
    if text not in _HINGLISH:
        try:
            from callai.hinglish import to_hinglish
            _HINGLISH[text] = to_hinglish(text)
        except Exception:   # noqa: BLE001  - never let the page fail over a transcript
            _HINGLISH[text] = text
    return _HINGLISH[text]

CSS = """
:root { color-scheme: light }
* { box-sizing: border-box }
body { margin: 0; background: #fff; color: #111; font: 14px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif }
header { padding: 18px 24px; border-bottom: 1px solid #111 }
h1 { margin: 0; font-size: 17px; letter-spacing: .2px }
.sub { color: #666; font-size: 12px; margin-top: 3px }
main { padding: 16px 24px 48px; max-width: 1000px }
.call { border: 1px solid #111; border-radius: 6px; margin-bottom: 14px; overflow: hidden }
.head { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: baseline; padding: 11px 14px; border-bottom: 1px solid #ddd }
.id { font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: #666 }
.label { font-weight: 600 }
.cat { color: #666; font-size: 12px }
.pill { font-size: 11px; border: 1px solid #111; border-radius: 10px; padding: 1px 8px; white-space: nowrap }
.review { background: #111; color: #fff }
.body { padding: 12px 14px; display: grid; grid-template-columns: 96px 1fr; gap: 6px 14px }
.k { color: #666; font-size: 12px }
.v { font-size: 13px }
details { margin-top: 2px }
summary { cursor: pointer; font-size: 12px; color: #444 }
pre { white-space: pre-wrap; font: 12.5px/1.6 ui-monospace, Consolas, monospace; background: #fafafa;
      border: 1px solid #eee; border-radius: 4px; padding: 10px; margin: 8px 0 0 }
.empty { color: #666; padding: 40px 0 }
code { background: #f2f2f2; padding: 1px 5px; border-radius: 3px }
"""


def rows() -> list[dict]:
    if not LOG.exists():
        return []
    return [json.loads(line) for line in LOG.read_text(encoding="utf-8").split(chr(10)) if line.strip()]


def esc(v) -> str:
    return html.escape("" if v is None else str(v))


def render_call(i: int, r: dict) -> str:
    s = r.get("segregation") or {}
    resp = r.get("response") or {}
    conf = s.get("confidence")
    pills = [f'<span class="pill">confidence {esc(conf)}</span>' if conf is not None else ""]
    if s.get("needs_review"):
        pills.append('<span class="pill review">needs review</span>')
    if s.get("knn_label") and s.get("knn_label") != s.get("sub_issue"):
        pills.append(f'<span class="pill">neighbours said {esc(s["knn_label"])}</span>')
    fields = [("summary", s.get("summary")), ("evidence", s.get("evidence")), ("note", s.get("note"))]
    if resp.get("text"):
        fields.append(("reply", resp["text"]))
    body = "".join(f'<div class="k">{k}</div><div class="v">{esc(v)}</div>' for k, v in fields if v)
    if r.get("error"):
        body += f'<div class="k">error</div><div class="v">{esc(r["error"])}</div>'
    return f"""<div class="call">
  <div class="head">
    <span class="id">#{i} &middot; {esc(r.get('file'))}</span>
    <span class="label">{esc(s.get('sub_issue_name') or s.get('sub_issue') or 'unlabelled')}</span>
    <span class="cat">{esc(s.get('issue_name') or s.get('issue') or '')}</span>
    <span class="cat">{esc(r.get('duration_s'))}s &middot; {esc(r.get('words'))} words</span>
    {''.join(pills)}
  </div>
  <div class="body">{body}</div>
  <div style="padding:0 14px 12px"><details><summary>transcript</summary>
    <pre>{esc(r.get('dialogue') or '(no speech recognised)')}</pre></details></div>
</div>"""


def page() -> str:
    rs = rows()
    if rs:
        review = sum(1 for r in rs if (r.get("segregation") or {}).get("needs_review"))
        sub = f"{len(rs)} calls &middot; {review} flagged for review &middot; newest first &middot; refreshes every 5s"
        main = "".join(render_call(len(rs) - i, r) for i, r in enumerate(reversed(rs)))
    else:
        sub = "no calls yet &middot; refreshes every 5s"
        main = ('<div class="empty">Nothing here yet. Record a call with '
                '<code>python scripts/live_call.py --product otr</code> and it will appear.</div>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="5"><title>Call results</title><style>{CSS}</style></head>
<body><header><h1>Call results</h1><div class="sub">{sub}</div></header><main>{main}</main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        out = page().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):  # keep the console quiet
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    print(f"call results on {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
    except KeyboardInterrupt:
        print("stopped")
