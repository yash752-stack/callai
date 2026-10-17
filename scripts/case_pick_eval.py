"""Which way of picking the KB case from ONE spoken sentence works best? 16 typical caller sentences, each with
the KB cases that would be a correct pick. Compares: votes of the nearest KB example queries (current), the
case descriptions, the cases' own "candidate may ask" lines, fusions of those, and an LLM choosing among the
fused shortlist (the local llama-server on :8080).

    python scripts/case_pick_eval.py
Writes models/kb_case_ask.npz (embeddings of every case's sample questions) for the demo to use.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import httpx  # noqa: E402
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
K = json.loads((ROOT / "out/ivr_kb/IVR_KB_Output/KB_Cases.json").read_text(encoding="utf-8"))
IDS = [c["case_id"] for c in K]
TITLE = {c["case_id"]: c["sub_category"] for c in K}
KE = np.load(ROOT / "models/kb_bot_index.npz")["emb"]
KR = json.loads((ROOT / "models/kb_bot_rows.json").read_text(encoding="utf-8"))
CE = np.load(ROOT / "models/kb_case_cards.npz")["emb"]
M = SentenceTransformer("BAAI/bge-m3")


def enc(xs):
    return np.asarray(M.encode(xs, normalize_embeddings=True, batch_size=16, show_progress_bar=False), dtype=np.float32)


def as_list(v):
    return v if isinstance(v, list) else ([v] if v else [])


ask_txt, ask_case = [], []
for c in K:
    lines = [str(x) for x in as_list(c.get("candidate_may_ask"))]
    lines += [str(d.get("text", "")) for d in c.get("sample_dialogue") or [] if str(d.get("speaker", "")).lower() == "candidate"][:1]
    for x in lines:
        if len(x.split()) >= 3:
            ask_txt.append(x)
            ask_case.append(c["case_id"])
AE = enc(ask_txt)
np.savez_compressed(ROOT / "models/kb_case_ask.npz", emb=AE, case=np.array(ask_case))
print(f"{len(ask_txt)} sample questions from {len(set(ask_case))} cases embedded")


def ok_set(*pfx):
    return {i for i in IDS if any(i == p or i.startswith(p) for p in pfx)}


TESTS = [
    ("Mera registration aage nahi badh raha, documents verify nahi ho rahe", ok_set("DOC-IDM-", "DOC-NAMEPFX-006", "REG-NEWREG-002")),
    ("Baar baar reject kar deta hai, not the original document bolta hai", ok_set("DOC-IDM-", "DOC-NAMEPFX-006")),
    ("Sir meri fee receipt generate nahi ho rahi hai", ok_set("PAY-RCPT-")),
    ("Maine fees bhari, paisa kat gaya par pending dikha raha hai", ok_set("PAY-DEB-", "PAY-PEND-")),
    ("Mera OTR ka password bhool gaya hoon", ok_set("REG-PWD-")),
    ("Photo upload nahi ho rahi, size error aa raha hai", ok_set("DOC-PHOTO-", "DOC-SIZE-", "DOC-UPLBTN-")),
    ("OTP nahi aa raha mobile par registration ke time", ok_set("REG-OTP-", "DOC-AADH-001")),
    ("Graduation mein CGPA hai, percentage kaise bharun", ok_set("ELG-CGPA-")),
    ("Form lock ho gaya aur naam galat chala gaya, sudhar kaise hoga", ok_set("REG-CORR-", "REG-PERS-", "REG-LOCK-")),
    ("Signature kaisa upload karna hai, size kya hona chahiye", ok_set("DOC-SIGN-")),
    ("Mujhe apna OTR ID nahi pata, kaise nikalun", ok_set("REG-OTRID-")),
    ("EWS certificate kis date ka hona chahiye", ok_set("DOC-EWS-")),
    ("Mera do baar payment kat gaya", ok_set("PAY-DUP-")),
    ("OTR mein category OBC karni hai, kaise karun", ok_set("REG-CAT-", "REG-EDIT-")),
    ("Live photo capture nahi ho rahi camera se", ok_set("DOC-LIVE-")),
    ("Correction window kab khulegi form ke liye", ok_set("REG-WINDOW-", "REG-CORR-")),
]
missing = [t for t, s in TESTS if not s]
assert not missing, missing


def by_query(v):
    s = KE @ v
    vote = Counter()
    for j in np.argsort(-s)[:8]:
        vote[KR[int(j)]["case"]] += float(s[int(j)])
    return [c for c, _ in vote.most_common(10)]


def by_card(v):
    return [IDS[i] for i in np.argsort(-(CE @ v))[:10]]


def by_ask(v):
    best = defaultdict(float)
    s = AE @ v
    for j in np.argsort(-s)[:40]:
        best[ask_case[j]] = max(best[ask_case[j]], float(s[j]))
    return [c for c, _ in sorted(best.items(), key=lambda kv: -kv[1])[:10]]


def rrf(*lists, k=10):
    sc = Counter()
    for lst in lists:
        for r, c in enumerate(lst):
            sc[c] += 1.0 / (k + r)
    return [c for c, _ in sc.most_common(10)]


def llm_pick(text, cands):
    menu = "\n".join(f"{i + 1}. {TITLE[c]}" for i, c in enumerate(cands))
    msgs = [{"role": "system", "content": "You route helpline calls for the UPESSC myOTR exam portal to the right "
             "knowledge-base case. Reply with the number of the best matching case only, or 0 if none fits."},
            {"role": "user", "content": f"Caller said: {text}\n\nCases:\n{menu}\n\nNumber:"}]
    r = httpx.post("http://127.0.0.1:8080/v1/chat/completions", timeout=120,
                   json={"model": "local", "messages": msgs, "max_tokens": 4, "temperature": 0})
    m = re.search(r"\d+", r.json()["choices"][0]["message"]["content"])
    n = int(m[0]) if m else 0
    return [cands[n - 1]] + [c for c in cands if c != cands[n - 1]] if 1 <= n <= len(cands) else cands


try:
    httpx.get("http://127.0.0.1:8080/health", timeout=3).raise_for_status()
    HAVE_LLM = True
except Exception:  # noqa: BLE001
    HAVE_LLM = False

V = enc([t for t, _ in TESTS])
methods = {"query votes (now)": lambda v, t: by_query(v), "case description": lambda v, t: by_card(v),
           "case sample questions": lambda v, t: by_ask(v),
           "fusion: queries+questions": lambda v, t: rrf(by_query(v), by_ask(v)),
           "fusion: all three": lambda v, t: rrf(by_query(v), by_ask(v), by_card(v))}
if HAVE_LLM:
    methods["LLM picks from fusion top-8"] = lambda v, t: llm_pick(t, rrf(by_query(v), by_ask(v), by_card(v))[:8])
print(f"\n{'method':30s} {'top-1':>6s} {'top-3':>6s}")
for name, f in methods.items():
    t1 = t3 = 0
    misses = []
    for (t, good), v in zip(TESTS, V):
        r = f(v, t)
        t1 += r[0] in good
        t3 += any(c in good for c in r[:3])
        if r[0] not in good:
            misses.append(f"{t[:38]}->{r[0]}")
    print(f"{name:30s} {t1:3d}/16 {t3:3d}/16   misses: {'; '.join(misses[:4])}")
