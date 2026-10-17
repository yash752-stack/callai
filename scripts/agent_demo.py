"""Live test of the OTR helpline agent: talk to it in the browser, watch it transcribe, label and answer.

Each caller turn (from the microphone, or typed) goes through the same parts the product uses:
    our ASR (fine-tuned Whisper, CTranslate2 int8, CPU)  ->  caller text
    Gemini-label neighbours (models/gemini_label_index)  ->  category and sub-category, live, Gemini's own labels
    KB lookup (models/kb_bot_index)                      ->  the KB case the reply is grounded on
    local LLM (llama-server :8080, callai/reply_prompt)  ->  the agent's reply, in the caller's language
    Pratham (scripts/tts_server.py :8101)                ->  the agent's voice
When the call ends, the LLM judges whether the caller's issue was resolved (Yes / Partial / No, Gemini's scale),
shown next to how often Gemini marked similar calls resolved.

    scripts\\llm_server.cmd                                 (the LLM, if not already running)
    .venv-tts\\Scripts\\python scripts\\tts_server.py        (the voice)
    python scripts\\agent_demo.py                           ->  http://127.0.0.1:8102
Local only: recordings and transcripts stay on this machine (out/agent_demo/).
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
import wave  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from callai.loops import collapse_loops  # noqa: E402
from callai.reply_prompt import EMAIL, NUM, SYSTEM, case_block, mask, messages  # noqa: E402

# laptop: CTranslate2 Whisper on CPU, llama-server on :8080, voice service on :8101
# gpu:    everything in this process on CUDA - Whisper v3, Qwen3-1.7B + the fine-tuned reply adapter, Pratham
MODE = os.environ.get("CALLAI_DEMO_MODE", "laptop")
GPU_ASR = os.environ.get("CALLAI_DEMO_ASR", r"C:\GPU_V3\out\whisper_otr_ft")
GPU_LLM = os.environ.get("CALLAI_DEMO_LLM", "Qwen/Qwen3-1.7B")
GPU_ADAPTER = os.environ.get("CALLAI_DEMO_ADAPTER", r"C:\GPU_REPLY\out\reply_lora")
BGE = os.environ.get("CALLAI_DEMO_BGE", "BAAI/bge-m3")


def extract_json(text: str) -> dict | None:
    dec = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = dec.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return None

BASE_RULES = ("How to talk:\n"
              "- Say only your next turn: one to three short spoken sentences, then stop and let the caller speak.\n"
              "- Remember the whole conversation. Use every detail the caller already gave (exam, payment mode, "
              "date, what they tried); never ask for it again and never repeat a question already answered.\n"
              "- If the caller asks a question, answer it directly from the case material first.\n"
              "- Ask for one missing detail at a time. When you have what you need, give the resolution or "
              "say you are escalating it, and what the caller should do meanwhile.\n"
              "- Never repeat your previous message.")

LLM = os.environ.get("CALLAI_LLM_URL", "http://127.0.0.1:8080/v1").rstrip("/")
TTS = "http://127.0.0.1:8101/speak"
OUT = ROOT / "out/agent_demo"
OUT.mkdir(parents=True, exist_ok=True)
KB = ROOT / "out/ivr_kb/IVR_KB_Output"
GREETING = "Namaskar, UPESSC myOTR helpline mein aapka swagat hai. Bataiye, main aapki kya madad kar sakta hoon?"
HI_WORDS = set("hai hain ka ki ke ko mein me nahi nahin kya aap main hum se par pe bhi toh to ho raha rahi rahe kar "
               "ji haan han theek thik hua gaya kaise kyun abhi mera meri mujhe".split())

if MODE == "gpu":
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    DEV = "cuda" if torch.cuda.is_available() else "cpu"     # cpu only for a dry run of this path
    HALF = torch.float16 if DEV == "cuda" else torch.float32

    print(f"loading speech recognition on the GPU: {GPU_ASR}", flush=True)
    W_PROC = WhisperProcessor.from_pretrained(GPU_ASR)
    W_MODEL = WhisperForConditionalGeneration.from_pretrained(GPU_ASR, dtype=HALF).to(DEV).eval()
    ASR_NAME = "Whisper-turbo v3 fine-tuned on OTR (GPU)"

    def transcribe(x: np.ndarray) -> str:
        feats = W_PROC.feature_extractor([x], sampling_rate=16000, return_tensors="pt").input_features.to(DEV, HALF)
        with torch.no_grad():
            ids = W_MODEL.generate(input_features=feats, language="hindi", task="transcribe", max_new_tokens=220)
        return W_PROC.batch_decode(ids, skip_special_tokens=True)[0].strip()
else:
    print("loading speech recognition (fine-tuned Whisper, int8, CPU)...", flush=True)
    from faster_whisper import WhisperModel

    ASR = WhisperModel(str(ROOT / "models/whisper-otr-ft-ct2-int8"), device="cpu", compute_type="int8",
                       cpu_threads=min(12, os.cpu_count() or 4))   # fastest on this laptop
    ASR_NAME = "Whisper-turbo fine-tuned on OTR (int8, CPU)"

    def transcribe(x: np.ndarray) -> str:
        segs, _ = ASR.transcribe(x, language="hi", task="transcribe", beam_size=1, without_timestamps=True,
                                 condition_on_previous_text=False, vad_filter=False)
        return " ".join(seg.text.strip() for seg in segs)
print("loading KB and Gemini-label indexes...", flush=True)
KB_EMB = np.load(ROOT / "models/kb_bot_index.npz")["emb"]
KB_ROWS = json.loads((ROOT / "models/kb_bot_rows.json").read_text(encoding="utf-8"))
CASES = {c["case_id"]: c for c in json.loads((KB / "KB_Cases.json").read_text(encoding="utf-8"))}
FIRST_ROW: dict[str, dict] = {}
for _r in KB_ROWS:
    FIRST_ROW.setdefault(_r["case"], _r)
def label_index():
    """models/gemini_label_index (scripts/build_gemini_label_index.py); until that exists, the calls whose
    embeddings are already cached - nearly all of them - so the demo never waits on a rebuild."""
    if (ROOT / "models/gemini_label_rows.json").exists():
        return (np.load(ROOT / "models/gemini_label_index.npz")["emb"],
                json.loads((ROOT / "models/gemini_label_rows.json").read_text(encoding="utf-8")))
    import hashlib

    import pandas as pd
    from callai.retrieve import ExamplePool
    d = pd.read_excel(r"C:\Users\yash.chaudhary\Downloads\call-report-all-to-today.xlsx", "Calls", dtype=str).fillna("")
    d = d[(d["Transcription"].str.len() > 30) & (d["Call Category"] != "") & (d["Sub-Category"] != "")]
    embs, rows = [], []
    for _, r in d.drop_duplicates("Call ID").iterrows():
        f = ExamplePool.CACHE_DIR / f"{hashlib.sha1(r['Transcription'].encode('utf-8')).hexdigest()[:20]}.npy"
        if f.exists():
            embs.append(np.load(f))
            rows.append({"cat": r["Call Category"], "sub": r["Sub-Category"], "resolved": r["Call Resolved"]})
    return np.asarray(embs, dtype=np.float32), rows


G_EMB, G_ROWS = label_index()
print(f"Gemini labels: {len(G_ROWS):,} calls; warming up the embedding model...", flush=True)
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

POOL = ThreadPoolExecutor(2)
if MODE == "gpu":
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading the reply model on the GPU: {GPU_LLM} + {GPU_ADAPTER}", flush=True)
    L_TOK = AutoTokenizer.from_pretrained(GPU_LLM)
    L_MODEL = AutoModelForCausalLM.from_pretrained(GPU_LLM, dtype=torch.bfloat16).to(DEV).eval()
    BASE_MODEL = not Path(GPU_ADAPTER, "adapter_config.json").exists()
    if not BASE_MODEL:
        from peft import PeftModel
        L_MODEL = PeftModel.from_pretrained(L_MODEL, GPU_ADAPTER).eval()
    LLM_NAME = f"{Path(GPU_LLM).name} + OTR reply fine-tune (GPU)" if not BASE_MODEL else f"{Path(GPU_LLM).name} (base, GPU)"
    sys.argv = [sys.argv[0]]
    import importlib.util as _u
    _spec = _u.spec_from_file_location("tts_server", ROOT / "scripts/tts_server.py")
    TTS_MOD = _u.module_from_spec(_spec)
    try:
        _spec.loader.exec_module(TTS_MOD)        # Pratham in this process: no second server to start
    except Exception as _e:  # noqa: BLE001
        print(f"voice off: {_e!r}", flush=True)
        TTS_MOD = None
else:
    import httpx
    http = httpx.Client(timeout=300)
    try:
        _m = http.get(f"{LLM}/models", timeout=3).json()
        BASE_MODEL = "reply" not in json.dumps(_m).lower()
        LLM_NAME = Path((_m.get("data") or _m.get("models") or [{}])[0].get("id", "?")).name
    except Exception:  # noqa: BLE001
        BASE_MODEL, LLM_NAME = True, "not running (start scripts/llm_server.cmd)"
SESS: dict[str, dict] = {}


import threading  # noqa: E402

from sentence_transformers import SentenceTransformer  # noqa: E402

EMB_MODEL = SentenceTransformer(BGE, device=DEV if MODE == "gpu" else "cpu")   # loaded ONCE, as ExamplePool
if MODE == "gpu" and DEV == "cuda":
    EMB_MODEL = EMB_MODEL.half()
EMB_LOCK = threading.Lock()


def embed(text: str) -> np.ndarray:
    with EMB_LOCK:
        return np.asarray(EMB_MODEL.encode([text], normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)[0]


def _warm():
    embed("helpline warm up")


def lang_of(text: str) -> str:
    w = re.findall(r"[a-z']+", text.lower())
    if re.search("[ऀ-ॿ]", text):
        return "hi"
    return "hi" if w and sum(x in HI_WORDS for x in w) / len(w) >= 0.12 else "en"


def gemini_labels(conv_text: str) -> dict:
    v = embed(conv_text)
    sims = G_EMB @ v
    top = np.argsort(-sims)[:15]
    cat, sub, res = Counter(), Counter(), Counter()
    sub_cat: dict[str, Counter] = defaultdict(Counter)
    for i in top:
        w = float(sims[i])
        r = G_ROWS[int(i)]
        cat[r["cat"]] += w
        sub[r["sub"]] += w
        sub_cat[r["sub"]][r["cat"]] += 1
        res[r["resolved"] or "?"] += w
    c, cw = cat.most_common(1)[0]
    s, sw = sub.most_common(1)[0]
    tot = sum(cat.values())
    return {"category": c, "category_conf": round(cw / tot, 2), "sub_category": s, "sub_conf": round(sw / tot, 2),
            "similar_resolved": round(res.get("Yes", 0) / tot, 2)}


def kb_related(text: str, exclude: str | None, k: int = 2) -> list[str]:
    """Other KB cases close to what the caller just said: a question often touches two cases (eligibility AND
    domicile), and the agent should be able to answer both from the KB instead of saying it has no information."""
    v = embed(" ".join(text.split()[-80:]))
    sims = KB_EMB @ v
    vote = Counter()
    for j in np.argsort(-sims)[:12]:
        vote[KB_ROWS[int(j)]["case"]] += float(sims[int(j)])
    return [c for c, sc in vote.most_common(k + 1) if c != exclude and sc >= 1.0][:k]


def kb_case(caller_text: str) -> tuple[str | None, float]:
    v = embed(" ".join(caller_text.split()[-80:]))      # the caller's latest words, so a new problem is noticed
    sims = KB_EMB @ v
    vote = Counter()
    for j in np.argsort(-sims)[:8]:
        vote[KB_ROWS[int(j)]["case"]] += float(sims[int(j)])
    (cid, sc), *rest = vote.most_common(2) + [("", 0.0)]
    best = float(sims[int(np.argmax(sims))])
    # a live turn is one sentence, not a call opening: a case is trusted when its neighbours agree (2+ of the 8,
    # ahead of the runner-up) or one neighbour is a near-paraphrase of what the caller said
    ok = (sc >= 1.35 and sc >= rest[0][1] + 0.6) or best >= 0.80
    return (cid if ok else None), round(float(sc), 2)


_CTX = threading.local()                             # the session of the turn being answered on this thread


def llm(msgs: list[dict], max_tokens: int = 110, schema: dict | None = None, judge: bool = False,
        tag: str | None = None) -> str:
    out = _llm(msgs, max_tokens, schema, judge, tag)
    s = getattr(_CTX, "s", None)
    if tag and s is not None and LLM_LOG:
        with PICK_LOCK, LLM_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"sid": s.get("sid", ""), "turn": len(s["turns"]), "tag": tag, "case": s.get("case"),
                                 "messages": msgs, "schema": schema, "out": out}, ensure_ascii=False) + "\n")
    return out


_LORA_FILE = ROOT / "models/chooser_lora/tags.txt"
LORA_TAGS = {x.strip() for x in (os.environ.get("CALLAI_LORA_TAGS")
                                 or (_LORA_FILE.read_text(encoding="utf-8") if _LORA_FILE.exists() else "")).split(",")
             if x.strip()}                           # e.g. "pick,pick_retry" or "*"; empty = base model only
if LORA_TAGS:
    print(f"tuned LoRA on for: {sorted(LORA_TAGS)}", flush=True)


def _llm(msgs: list[dict], max_tokens: int = 110, schema: dict | None = None, judge: bool = False,
         tag: str | None = None) -> str:
    if MODE == "gpu":
        enc = L_TOK.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_dict=True,
                                        return_tensors="pt")      # a dict in every transformers version (v5 changed it)
        ids = enc["input_ids"].to(DEV)
        from contextlib import nullcontext
        # the verdict is a judge's job, not an agent's: the base weights do it, without the reply adapter
        ctx = L_MODEL.disable_adapter() if (judge and not BASE_MODEL) else nullcontext()
        with torch.no_grad(), ctx:
            g = L_MODEL.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens,
                                 do_sample=False, repetition_penalty=1.1, pad_token_id=L_TOK.eos_token_id)
        return L_TOK.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
    body = {"model": "local", "messages": msgs, "max_tokens": max_tokens, "temperature": 0.2}
    if tag and (tag in LORA_TAGS or "*" in LORA_TAGS):
        body["lora"] = [{"id": 0, "scale": 1.0}]
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}}
    r = http.post(f"{LLM}/chat/completions", json=body)
    if r.status_code >= 400 and "lora" in body:
        print(f"llm refused the LoRA request ({r.status_code}): sent without it", flush=True)
        body.pop("lora")
        r = http.post(f"{LLM}/chat/completions", json=body)
    r.raise_for_status()
    j = r.json()
    ch = j["choices"][0]
    if ch.get("finish_reason") != "stop":
        u = j.get("usage") or {}
        print(f"llm finish={ch.get('finish_reason')} prompt_tokens={u.get('prompt_tokens')} "
              f"completion_tokens={u.get('completion_tokens')} max_tokens={max_tokens}", flush=True)
    return (ch["message"].get("content") or "").strip()


OUT_OF_SCOPE = re.compile(r"\bsuper\s*tet\b|\bsupertet\b", re.I)   # KB case GEN-OOS-001: not this helpline's exam
NO_CASE_RULES = ("THERE IS NO KB CASE FOR THIS YET. You have NO official information about it. Do not state any rule, "
                 "eligibility, document requirement, fee, date or process - not even a guess. Either ask ONE short "
                 "question to understand the caller's problem (which exam, which step, what error), or say: 'Is baare "
                 "mein official jaankari mere paas nahi hai, main aapka sawaal team ko bhej raha hoon.'")
FALLBACK = "Is baare mein official jaankari mere paas nahi hai, isliye main andaza nahi lagaunga. Main aapka sawaal team ko bhej raha hoon."


def sentences(t: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.?!।])\s+", t) if x.strip()]


def _key(x: str) -> set[str]:
    return set(re.findall(r"\w+", x.lower()))


def no_repeat(reply: str, earlier: list[str]) -> str:
    """Cut every sentence the agent has already said (word overlap 80%+), so it never loops."""
    seen = [_key(x) for t in earlier for x in sentences(t)]
    keep = [x for x in sentences(reply)
            if not any(len(_key(x) & k) >= 0.8 * max(1, min(len(_key(x)), len(k))) for k in seen if k)]
    return " ".join(keep)


def grounded_only(reply: str) -> str:
    """No KB case: the agent may only ask, or say it will forward. Any sentence stating something is dropped."""
    qs = [x for x in sentences(reply) if x.endswith("?") or "jaankari mere paas nahi" in x.lower()
          or "team ko bhej" in x.lower()]
    return " ".join(qs) or FALLBACK


NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def grounded_numbers(reply: str, source: str) -> str:
    """Every number the agent says (fee, date, size, age) must appear in the KB material or the caller's words.
    A sentence with a number from nowhere is dropped: that is how a '₹1,000 fee' gets invented."""
    allowed = {n.replace(",", "") for n in NUMBER.findall(source)}
    keep = [x for x in sentences(reply) if all(n.replace(",", "") in allowed for n in NUMBER.findall(x))]
    return " ".join(keep)


OTHER_STATE = re.compile(
    r"\b(rajasthan|bihar|madhya\s*pradesh|mp|delhi|haryana|punjab|uttarakhand|uttaranchal|jharkhand|gujarat|"
    r"maharashtra|bengal|odisha|orissa|assam|karnataka|kerala|tamil\s*nadu|telangana|andhra|chhattisgarh|"
    r"himachal|jammu|kashmir|goa|nepal|bahar\s+ka|dusre\s+state|other\s+state|up\s+ka\s+nahi|up\s+se\s+nahi|"
    r"domicile\s+nahi|niwasi\s+nahi|nivasi\s+nahi)\b", re.I)


def safe(reply: str) -> str:
    """No invented contact details reach the caller: drop any sentence carrying a number or an e-mail."""
    reply = re.sub(r"\s*\((?:[A-Z]{1,4}-[A-Z0-9-]+(?:,\s*)?)+\)", "", reply)     # internal KB refs like (F-STET-04)
    sents = re.split(r"(?<=[.?!।])\s+", reply.strip())
    if sents and not re.search(r"[.?!।]$", sents[-1]):                        # cut off mid-sentence: drop the stub
        sents = sents[:-1]
    keep = [s for s in sents if s and not (NUM.search(s) or EMAIL.search(s))][:3]   # spoken: three sentences at most
    return " ".join(keep).strip() or "Main aapki details aage bhej raha hoon, team aapse sampark karegi."


def speak(sid: str, n: int, text: str) -> str | None:
    try:
        if MODE == "gpu":
            if TTS_MOD is None:
                return None
            with TTS_MOD.LOCK:
                wav = TTS_MOD.speak(text, lang_of(text))
        else:
            r = http.post(TTS, json={"text": text, "lang": lang_of(text)}, timeout=60)
            r.raise_for_status()
            wav = r.content
    except Exception:  # noqa: BLE001 - no voice: the demo still works as text
        return None
    p = OUT / sid / f"{n:02d}.wav"
    p.write_bytes(wav)
    return f"/audio/{sid}/{n:02d}.wav"


def wav_to_float(b: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(b)) as wf:
        x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        sr = wf.getframerate()
    if sr != 16000:
        x = np.interp(np.arange(0, len(x), sr / 16000), np.arange(len(x)), x).astype(np.float32)
    return x


_warm()
print("ready", flush=True)
app = FastAPI()
DEMO_KEY = os.environ.get("CALLAI_DEMO_KEY", "")   # set when the demo is reachable through a public tunnel


@app.middleware("http")
async def require_key(request: Request, call_next):
    """Through the tunnel only someone holding the full link (with ?key=...) gets in; the key is then kept as a
    cookie, so the page's own requests and audio work without it."""
    if not DEMO_KEY:
        return await call_next(request)
    given = request.query_params.get("key")
    if given != DEMO_KEY and request.cookies.get("demo_key") != DEMO_KEY:
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse("This demo link needs its key.", status_code=403)
    resp = await call_next(request)
    if given == DEMO_KEY:
        resp.set_cookie("demo_key", DEMO_KEY, httponly=True, samesite="lax", max_age=12 * 3600)
    return resp


@app.get("/")
def index():
    return HTMLResponse((ROOT / "scripts/agent_demo.html").read_text(encoding="utf-8"))


@app.get("/audio/{sid}/{name}")
def audio(sid: str, name: str):
    p = OUT / re.sub(r"[^\w-]", "", sid) / re.sub(r"[^\w.-]", "", name)
    return FileResponse(p, media_type="audio/wav")


@app.get("/api/info")
def info():
    if MODE == "gpu":
        voice = "Pratham (Piper)" if TTS_MOD else "off"
    else:
        try:
            voice = "Pratham (Piper)" if http.get(TTS.replace("/speak", "/"), timeout=2).status_code == 200 else "off"
        except Exception:  # noqa: BLE001
            voice = "off (start scripts/tts_server.py)"
    return {"asr": ASR_NAME, "llm": (f"approved KB lines, chosen by {LLM_NAME}" if THINK else "approved KB lines only") if REPLY_MODE == "kb" else LLM_NAME, "voice": voice,
            "labels": f"{len(G_ROWS):,} Gemini-labelled calls", "kb": f"{len(CASES)} KB cases"}


@app.post("/api/start")
def start():
    sid = uuid.uuid4().hex[:10]
    (OUT / sid).mkdir(parents=True, exist_ok=True)
    SESS[sid] = {"turns": [("Agent", GREETING)], "n": 0, "t0": time.time(), "labels": None, "case": None, "sid": sid}
    t = time.time()
    url = speak(sid, 0, GREETING)
    return {"sid": sid, "agent": GREETING, "audio": url, "acks": ack_urls(), "timings": {"voice": round(time.time() - t, 2)}}


ACK_TEXTS = ["Ji.", "Haan ji.", "Achha ji.", "Hmm, ji."]


def ack_urls() -> list[str]:
    """Short acknowledgements the page plays the instant the caller stops talking, recorded once."""
    (OUT / "_ack").mkdir(parents=True, exist_ok=True)
    urls = []
    for i, text in enumerate(ACK_TEXTS):
        if not (OUT / "_ack" / f"{i:02d}.wav").exists():
            speak("_ack", i, text)
        if (OUT / "_ack" / f"{i:02d}.wav").exists():
            urls.append(f"/audio/_ack/{i:02d}.wav")
    return urls


ACK_LEAD = re.compile(r"^\s*(ji[,.]?\s+)?(samajh\s+(gaya|gayi|sakta\s+hoon|sakti\s+hoon)|theek\s+hai|achha|accha|"
                      r"ji\s+haan|badhiya|koi\s+baat\s+nahi)[,.!]?\s+", re.I)


MALE_VOICE = [(re.compile(p, re.I), r) for p, r in [   # KB lines were written by agents of both genders; our
    (r"\bsamajh\s+gayi\b", "samajh gaya"), (r"\b(\w+)ti\s+hoon\b", r"\1ta hoon"),   # voice is one man
    (r"\brahi\s+hoon\b", "raha hoon"), (r"\bsakti\s+hoon\b", "sakta hoon"), (r"\b(\w+)ungi\b", r"\1unga"),
    (r"\b(\w+)oongi\b", r"\1oonga"), (r"\bsakti\b(?=\s*[.,?!]|\s*$)", "sakta")]]


def male_voice(t: str) -> str:
    """First-person verbs in one gender: 'samajh gayi' -> 'samajh gaya', 'bhej rahi hoon' -> 'bhej raha hoon'."""
    def sub(m, rep):
        out = m.expand(rep)
        return out[:1].upper() + out[1:] if m.group(0)[:1].isupper() else out
    for pat, rep in MALE_VOICE:
        t = pat.sub(lambda m, rep=rep: sub(m, rep), t)
    return t


def humanize(s: dict, text: str) -> str:
    """Say "Samajh gaya" once per call, as a person would; after that go straight to the point."""
    text = male_voice(text)
    if ACK_LEAD.match(text):
        if s.get("acked"):
            rest = ACK_LEAD.sub("", text, count=1)
            if len(rest.split()) >= 3:
                text = rest[0].upper() + rest[1:]
        s["acked"] = True
    return text


REPLY_MODE = os.environ.get("CALLAI_DEMO_REPLY", "kb")      # kb: approved KB lines only | llm: generated
THINK = os.environ.get("CALLAI_DEMO_THINK", "1") == "1"       # the LLM chooses which KB lines; 0 = similarity only
REASON = os.environ.get("CALLAI_DEMO_REASON", "1") == "1"     # a short note before choosing (better, ~1-2 s slower on CPU)
PICK_LOG = (ROOT / "out/swarm/pick_log.jsonl") if os.environ.get("CALLAI_LOG_PICKS", "1") == "1" else None
PICK_LOCK = threading.Lock()
LLM_LOG = (ROOT / "out/swarm/llm_log.jsonl") if PICK_LOG else None
PLACEHOLDER = re.compile(r"\[[^\]]*\]")
GENERIC_ASK = ["Aap kis step par atke hain: registration, documents upload, payment ya form lock?",
               "Thoda detail mein bataiye, screen par kya message ya error aa raha hai?"]
_UNITS: dict[str, tuple[list[str], np.ndarray]] = {}


_TEXTS: dict[str, list[str]] = {}
NUMS = re.compile(r"\d[\d,./:-]*\d|\d")
EXAM_WORDS = re.compile(r"assistant\s+professor|assistant\s+teacher|\bpgt\b|lecturer|special\s+tet|\buptet\b|\bctet\b|"
                        r"\bprimary\b|\batp\b|\bap\b", re.I)
NOTED = re.compile(r"\bnote\s+kar\s+(liya|li|lee|liye)\b|\bdarj\s+kar\s+(liya|li)\b", re.I)


def _nums(t: str) -> set[str]:
    return {x.strip(".,") for x in NUMS.findall(str(t))}


def _scenario_free(text: str, caller_nums: set[str], fact_nums: set[str]) -> str:
    """A model-dialogue agent turn without the clauses that only fit that sample call."""
    keep = []
    for sent in sentences(text):
        parts = [x.strip() for x in sent.split(";")]
        good = [x for x in parts if x and not NOTED.search(x)
                and not any(n in caller_nums and n not in fact_nums for n in _nums(x))]
        if good:
            out = "; ".join(good)
            keep.append(out if out[-1] in ".?!।" else out + ".")
    return " ".join(keep)


def unit_texts(cid: str) -> list[str]:
    """The case's approved spoken lines, in the KB's own order: its model dialogue (agent turns), its
    clarification questions, then any approved-reply sentence the dialogue does not already say; then the lines
    the swarm drafted from this case's facts (checked, pending ops review)."""
    if cid not in _TEXTS:
        c, row = CASES.get(cid) or {}, FIRST_ROW.get(cid) or {}
        units: list[str] = []

        def same(t: str, u: str) -> bool:
            if _nums(t) != _nums(u) or {x.lower() for x in EXAM_WORDS.findall(t)} != {x.lower() for x in EXAM_WORDS.findall(u)}:
                return False
            return len(_key(t) & _key(u)) >= 0.8 * min(len(_key(t)), len(_key(u)))

        def add(t: str):
            t = " ".join(PLACEHOLDER.sub("official helpline ya email", str(t or "")).split())
            if len(t.split()) >= 3 and not any(same(t, u) for u in units):
                units.append(t)
        dialogue = c.get("sample_dialogue") or []
        caller_nums = {n for d in dialogue if str(d.get("speaker", "")).lower() not in ("ai", "agent")
                       for n in _nums(d.get("text", ""))}
        fact_nums = _nums(" ".join(str(c.get(k, "")) for k in ("verified_resolution", "step_by_step", "intent",
                                                               "what_candidate_means", "escalation_condition")))
        for d in dialogue:
            if str(d.get("speaker", "")).lower() in ("ai", "agent"):
                add(_scenario_free(str(d.get("text") or ""), caller_nums, fact_nums))
        for q in c.get("clarification_questions") or []:
            add(q)
        for x in sentences(str(row.get("reply") or "")):
            add(_scenario_free(x, caller_nums, fact_nums))
        for x in EXTRA.get(cid, []):
            add(x)
        _TEXTS[cid] = units
    return _TEXTS[cid]


def case_units(cid: str) -> tuple[list[str], np.ndarray]:
    if cid not in _UNITS:
        units = unit_texts(cid)
        vecs = np.zeros((0, 1024), dtype=np.float32)
        if units:
            with EMB_LOCK:
                vecs = np.asarray(EMB_MODEL.encode(units, normalize_embeddings=True, show_progress_bar=False),
                                  dtype=np.float32)
        _UNITS[cid] = (units, vecs)
    return _UNITS[cid]


def kb_reply(s: dict, cid: str | None, caller: str) -> str:
    """Pick the approved line that answers what the caller just said. Nothing is generated, so nothing can be
    invented: every word the agent speaks is in the KB."""
    said = s.setdefault("said", set())
    if not cid:
        k = s.setdefault("generic", 0)
        s["generic"] = k + 1
        return GENERIC_ASK[k] if k < len(GENERIC_ASK) else FALLBACK
    units, vecs = case_units(cid)
    free = [i for i in range(len(units)) if (cid, i) not in said]
    if not free:
        return "Is baare mein aur koi sawaal hai? Agar nahi, to main aapki details team ko bhej deta hoon."
    started = any(c == cid for c, _ in said)
    last = s.get("last_unit", (None, -1))
    nxt = next((i for i in free if last[0] == cid and i > last[1]), free[0])
    if not started or len(caller.split()) <= 3:        # first turn on this case, or "haan / ji / theek hai"
        pick = nxt
    else:                                              # a real question: the line that answers it
        sims = vecs[free] @ embed(caller)
        sims = sims + np.array([0.06 if i == nxt else 0.0 for i in free])
        pick = free[int(np.argmax(sims))]
    said.add((cid, pick))
    s["last_unit"] = (cid, pick)
    return units[pick]


FILLER_WORDS = set("sir madam maam mam ji haan han ha haa hello hallo helo hi hey namaste namaskar ok okay theek thik "
                   "achha accha acha hmm hm haanji yes no nahi na bolo boliye suniye sunao main hoon hu ek minute "
                   "awaz aawaz aa rahi hai".split())
HUMAN = re.compile(r"\b(human|insaan|insan|kisi\s+(aur\s+)?se\s+baat|kisi\s+(aur\s+)?(bande|aadmi|person|agent)|agent\s+se|senior\s+se|"
                   r"officer\s+se|manager\s+se|real\s+person|asli\s+(insaan|aadmi))\b", re.I)
GREET_ASK = "Ji, bataiye, aapko kis cheez mein dikkat aa rahi hai?"
VAGUE_OPENER = re.compile(r"\b(query|sawaal|sawal|question|problem|samasya|dikkat|pareshani|jaankari|janakari|puchna|"
                          r"poochna|baat\s+karni)\s*(thi|hai|tha|thi\s+ek|hai\s+ek|ek)?\b", re.I)
PROBLEM_WORDS = re.compile(r"\b(otp|password|login|fee|fees|payment|paisa|photo|signature|certificate|praman|form|"
                           r"lock|correction|sudhar|naam|name|dob|janm|category|domicile|exam|admit|result|refund|"
                           r"receipt|upload|error|aadhaar|aadhar|mobile|email|marksheet|degree|tet|registration)\b", re.I)
HUMAN_REPLY = ("Ji, main aapki details senior team ko bhej raha hoon. Apna OTR ID aur problem bata dijiye, "
               "taaki team aapse sampark kar sake.")
NEGATIVE = re.compile(r"^\W*(nahi|nahin|nai|na|no|nope|galat|wo\s+nahi|aisa\s+nahi)\b", re.I)


def _as_list(v):
    return v if isinstance(v, list) else ([v] if v else [])


def _case_index(name: str, build):
    f = ROOT / "models" / name
    if f.exists():
        z = np.load(f)
        return z["emb"], [str(x) for x in z["key"]]
    texts, keys = build()
    with EMB_LOCK:
        emb = np.asarray(EMB_MODEL.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False),
                         dtype=np.float32)
    np.savez_compressed(f, emb=emb, key=np.array(keys))
    return emb, keys


def _say(v) -> list[str]:
    """KB fields are strings, lists of strings, or lists of {"text": ...} dicts: the words only."""
    return [str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in _as_list(v)]


def _build_cards_v2():
    ids = list(CASES)
    def tx(v):
        return " ".join(str(x) for x in _as_list(v))
    return ([f"{CASES[i]['sub_category']}. {CASES[i].get('intent', '')} {tx(CASES[i].get('what_candidate_means'))} "
             f"{tx(CASES[i].get('candidate_may_ask'))}"[:1500] for i in ids], ids)


def _build_cards():
    ids = list(CASES)
    return ([f"{CASES[i]['sub_category']}. {CASES[i].get('intent', '')} {' '.join(_say(CASES[i].get('what_candidate_means')))} "
             f"{' | '.join(_say(CASES[i].get('candidate_may_ask')))}"[:1500] for i in ids], ids)


def _build_asks():
    texts, keys = [], []
    for cid, c in CASES.items():
        lines = [str(x) for x in _as_list(c.get("candidate_may_ask"))]
        lines += [str(d.get("text", "")) for d in c.get("sample_dialogue") or []
                  if str(d.get("speaker", "")).lower() == "candidate"][:1]
        for x in lines:
            if len(x.split()) >= 3:
                texts.append(x)
                keys.append(cid)
    return texts, keys


print("loading KB case descriptions and sample questions...", flush=True)
CARDS_V = os.environ.get("CALLAI_CARDS", "v3")
CARD_EMB, CARD_KEY = _case_index(f"kb_case_cards_{CARDS_V}.npz", _build_cards if CARDS_V == "v3" else _build_cards_v2)
if os.environ.get("CALLAI_CARDS_COMPARE") == "1":     # both indexes, for /api/debug_route
    CARD_ALT = {"v2": _case_index("kb_case_cards_v2.npz", _build_cards_v2), "v3": _case_index("kb_case_cards_v3.npz", _build_cards)}


def _build_asks_v2():
    texts, keys = [], []
    for cid, c in CASES.items():
        for x in _say(c.get("candidate_may_ask")):
            if len(x.split()) >= 3:
                texts.append(x)
                keys.append(cid)
    return texts, keys


ASK_EMB, ASK_KEY = _case_index("kb_case_asks_v2.npz", _build_asks_v2)


KB_ASK_FIRST = float(os.environ.get("CALLAI_KB_ASK_FIRST", "0.85"))    # tuned on the user's test questions
KB_ASK_SWITCH = float(os.environ.get("CALLAI_KB_ASK_SWITCH", "0.92"))


def ask_candidates(v: np.ndarray, n: int = 3) -> list[str]:
    """The cases whose example caller questions are closest to this caller line."""
    out: list[str] = []
    for i in np.argsort(-(ASK_EMB @ v))[:60]:
        if ASK_KEY[i] not in out:
            out.append(ASK_KEY[i])
        if len(out) >= n:
            break
    return out


def kb_candidates(text: str, n: int = 6) -> list[str]:
    """Three views of the KB, fused by rank: the nearest real caller queries (voted per case), the cases' own
    sample questions, and the case descriptions. One short spoken sentence is too little for any single view."""
    # measured on 16 typical spoken questions: case descriptions 15/16 right first time (16/16 in the top 3),
    # nearest example queries 10/16, sample questions 7/16, a fusion of all three 11/16 -> descriptions alone
    v = embed(" ".join(text.split()[-80:]))
    return [CARD_KEY[i] for i in np.argsort(-(CARD_EMB @ v))[:n]]


def _confirms_topic(line: str) -> bool:
    return bool(re.search(r"\b(na|naa)\s*[?,]|baat kar rahe|hai na\b|hain na\b", line, re.I))


GLOBAL_LINES = [   # KB-wide answers (from the KB's own replies and do-not-say rules), usable in any case
    "Naya OTR mat banaiye, ek identity document par ek hi account hota hai.",
    "Iska koi official samay mere paas nahi hai, isliye main andaza nahi lagaunga.",
    "Main aapki details team ko escalate kar raha hoon.",
    "Thoda detail mein bataiye, screen par kya message ya error aa raha hai?",
    "Aur koi sawaal hai?",
    "Is baare mein official jaankari mere paas nahi hai, isliye main andaza nahi lagaunga. Main aapka sawaal team ko bhej raha hoon.",
    "Is baare mein mere paas jaankari nahi hai. Kripya Aayog ki official website par iski jaankari dekh lijiye.",
]
DONT_KNOW = GLOBAL_LINES[6]                          # the user's wording for "not in the KB" (3 Oct)
SYNONYMS = [(re.compile(p, re.I), r) for p, r in [
    (r"\botr\s*(number|no\.?|num)\b|\bregistration\s*(number|no\.?)\b|\bo\s*t\s*r\s*i\s*d\b", "OTR ID"),
    (r"\b(yaad\s+nahi|yad\s+nahi|bhul\s+gay[ai]|bhool\s+gay[ai]|kho\s+gay[ai]|pata\s+nahi)\b", "bhool gaya"),
    (r"\bpee\s+receipt\b", "fee receipt"), (r"\bdomisile\b", "domicile"), (r"\bpasword\b", "password")]]


def normalise(t: str) -> str:
    for p, r in SYNONYMS:
        t = p.sub(r, t)
    return t


ACK_ONLY = re.compile(r"^\W*(?:(?:ji|haan|han|achha|accha|theek\s+hai|thik\s+hai|ok|okay|bilkul)\W*)*"
                      r"(?:samajh\s+gay[ai]|samajh\s+sakt[ai]\s+hoon|badhiya|koi\s+baat\s+nahi|note\s+kar\s+liya|"
                      r"(?:main\s+)?aapki\s+(?:baat|pareshani|chinta|dikkat)\s+samajh\s+(?:raha|rahi|sakta|sakti)\s+hoon)?\W*$", re.I)


def case_lines(cid: str) -> list[str]:
    """Every approved spoken sentence of a case, in the KB's order (dialogue, questions, approved reply)."""
    out: list[str] = []
    for u in unit_texts(cid):
        for x in sentences(u):
            if len(x.split()) >= 3 and not ACK_ONLY.match(x) and x not in out:   # bare "Samajh gaya." is not an answer
                out.append(x)
    return out[:50]


EXTRA_FILE = ROOT / "products/otr/kb_extra_lines.json"   # lines the swarm drafted from KB facts (pending ops review)
MEM_FILE = ROOT / "out/swarm/memory.jsonl"                # situations a reviewer corrected: caller said X, say Y


def _load_extra() -> dict[str, list[str]]:
    if not EXTRA_FILE.exists():
        return {}
    d = json.loads(EXTRA_FILE.read_text(encoding="utf-8"))
    return {c: [x["text"] for x in v if x.get("status") in ("ai-drafted", "approved")] for c, v in d.items()}


EXTRA = _load_extra()


def _norm_line(t: str) -> str:
    return " ".join(str(t).split()).strip()


def _approved_sentences() -> set[str]:
    out = {_norm_line(x) for g in GLOBAL_LINES for x in sentences(g)}
    for cid in CASES:
        for u in unit_texts(cid):
            out |= {_norm_line(x) for x in sentences(u)}
    return out


def is_approved(t: str) -> bool:
    """True when every sentence is a KB line, a KB-wide line or a checked AI-drafted line."""
    ss = [_norm_line(x) for x in sentences(t)]
    return bool(ss) and all(x in APPROVED for x in ss)


def _load_memory() -> tuple[list[dict], np.ndarray]:
    rows = []
    if MEM_FILE.exists():
        for line in MEM_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("good_reply") and r.get("caller"):
                    rows.append(r)
    if not rows:
        return [], np.zeros((0, 1024), dtype=np.float32)
    with EMB_LOCK:
        emb = np.asarray(EMB_MODEL.encode([r["caller"] for r in rows], normalize_embeddings=True, batch_size=32,
                                          show_progress_bar=False), dtype=np.float32)
    return rows, emb


def lessons(v: np.ndarray, cid: str | None, k: int = 3) -> list[dict]:
    """The corrected situations most like this caller turn (same case preferred)."""
    if not len(MEM_ROWS):
        return []
    sims = MEM_EMB @ v + np.array([0.05 if r.get("case") == cid else 0.0 for r in MEM_ROWS], dtype=np.float32)
    out: list[dict] = []
    for i in np.argsort(-sims)[:10]:
        if sims[i] < 0.62:
            break
        r = MEM_ROWS[int(i)]
        if all(r["good_reply"] != o["good_reply"] for o in out):
            out.append(r)
        if len(out) >= k:
            break
    return out


APPROVED = _approved_sentences()
MEM_ROWS, MEM_EMB = _load_memory()
FLOW_FILE = ROOT / "out/swarm/flow_table.jsonl"


def _load_flow():
    """Judged situations: (caller said, agent said just before) -> the reply the judges approved. Embeddings are
    cached next to the table and rebuilt when the table changes."""
    import hashlib
    if not FLOW_FILE.exists():
        return [], np.zeros((0, 1024), np.float32), np.zeros((0, 1024), np.float32)
    raw = FLOW_FILE.read_bytes()
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    cache = FLOW_FILE.with_suffix(".npz")
    h = hashlib.md5(raw).hexdigest()
    if cache.exists():
        z = np.load(cache)
        if str(z["h"]) == h:
            return rows, z["c"], z["p"]
    with EMB_LOCK:
        ce = np.asarray(EMB_MODEL.encode([r["caller"] for r in rows], normalize_embeddings=True, batch_size=64,
                                         show_progress_bar=False), np.float32)
        pe = np.asarray(EMB_MODEL.encode([r["prev_agent"] or "-" for r in rows], normalize_embeddings=True,
                                         batch_size=64, show_progress_bar=False), np.float32)
    np.savez_compressed(cache, c=ce, p=pe, h=np.array(h))
    return rows, ce, pe


def _kb_flow_rows() -> list[dict]:
    """Every model conversation of the KB as steps: what the caller says (after the agent's previous line) ->
    the agent's next line, with the sample call's own numbers taken out of the agent lines."""
    rows = []
    for cid, c in CASES.items():
        dlg = c.get("sample_dialogue") or []
        caller_nums = {n for d in dlg if str(d.get("speaker", "")).lower() not in ("ai", "agent")
                       for n in _nums(d.get("text", ""))}
        fact_nums = _nums(" ".join(str(c.get(k, "")) for k in ("verified_resolution", "step_by_step", "intent",
                                                               "what_candidate_means", "escalation_condition")))
        turns = []
        for d in dlg:
            ai = str(d.get("speaker", "")).lower() in ("ai", "agent")
            t = " ".join(PLACEHOLDER.sub("official helpline ya email", str(d.get("text") or "")).split())
            turns.append((ai, _scenario_free(t, caller_nums, fact_nums) if ai else t))
        prev = ""
        for i, (ai, t) in enumerate(turns):
            if not ai and t and i + 1 < len(turns) and turns[i + 1][0] and turns[i + 1][1]:
                rows.append({"caller": t, "prev_agent": prev, "reply": turns[i + 1][1], "case": cid, "src": "kb"})
            if ai and t:
                prev = t
    return rows


def _load_flows():
    judged, jc, jp = _load_flow()
    kb = _kb_flow_rows()
    with EMB_LOCK:
        kc = np.asarray(EMB_MODEL.encode([r["caller"] for r in kb], normalize_embeddings=True, batch_size=64,
                                         show_progress_bar=False), np.float32)
        kp = np.asarray(EMB_MODEL.encode([r["prev_agent"] or "-" for r in kb], normalize_embeddings=True,
                                         batch_size=64, show_progress_bar=False), np.float32)
    rows = [{**r, "src": "judged"} for r in judged] + kb
    return rows, np.concatenate([jc, kc]) if len(jc) else kc, np.concatenate([jp, kp]) if len(jp) else kp


FLOW_ROWS, FLOW_C, FLOW_P = _load_flows()
APPROVED_M = {_norm_line(male_voice(x)) for x in APPROVED}
print(f"decision table: {len(FLOW_ROWS)} judged situations", flush=True)


def flow_reply(s: dict, caller: str) -> tuple[str, str] | None:
    """The judge-approved reply when this turn is a judged situation (same words, same previous agent line)."""
    if not FLOW_ROWS or len(re.findall(r"[a-z']+", caller.lower())) < 5:
        return None
    vc = embed(normalise(caller))
    i = int(np.argmax(FLOW_C @ vc))
    r = FLOW_ROWS[i]
    kb = r.get("src") == "kb"                        # the KB's own model conversation: slightly looser
    if float(FLOW_C[i] @ vc) < (0.90 if kb else 0.93) or len(r["caller"].split()) < (4 if kb else 6):
        return None
    prev = next((t for sp, t in reversed(s["turns"][:-1]) if sp == "Agent"), "") if len(s["turns"]) > 2 else ""
    if bool(prev) != bool(r["prev_agent"]):
        return None
    if prev and float(FLOW_P[i] @ embed(prev)) < (0.85 if kb else 0.90):
        return None
    sents = [_norm_line(x) for x in sentences(r["reply"])]
    said = {_norm_line(x) for sp, t in s["turns"][:-1] if sp == "Agent" for x in sentences(t)}
    if not sents or any(x not in APPROVED and x not in APPROVED_M for x in sents) or any(x in said for x in sents):
        return None
    return r["reply"], r.get("case", "")
print(f"learning: {len(APPROVED)} approved sentences, {len(MEM_ROWS)} corrected situations, "
      f"{sum(len(v) for v in EXTRA.values())} AI-drafted lines", flush=True)


ROUTE = {"type": "object", "properties": {"case": {"type": "string"}}, "required": ["case"], "additionalProperties": False}
PICK = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
        "required": ["lines"], "additionalProperties": False}


def _conv(s: dict, n: int = 12) -> str:
    return "\n".join(f"{'Caller' if sp == 'Caller' else 'Agent'}: {mask(x)}" for sp, x in s["turns"][-n:])


ASK_TIME = re.compile(r"\b(kitne\s+din|kitna\s+(time|samay|waqt)|kab\s+tak|kab\s+(hoga|aayega|aaega|milega|theek)|"
                      r"how\s+long|when\s+will)\b", re.I)
NEW_ACCOUNT = re.compile(r"\b(naya|nayi|naye|dusra|doosra|dusri|new|another)\s+(otr|account|registration|id|form)\b|"
                         r"\b(dobara|phir\s+se)\s+(register|registration|otr)\b", re.I)
TRIED = re.compile(r"\b(try\s+kiya|try\s+kar\s+(liya|chuka|chuki)|kar\s+(liya|chuka|chuki)|nahi\s+hua|ab\s+bhi|"
                   r"abhi\s+bhi|phir\s+bhi|\d+\s+din\s+se|(do|teen|char|kai)\s+din\s+se|bahut\s+baar|kai\s+baar|"
                   r"baar\s+baar|already\s+tried|tried)\b", re.I)
FOLLOW = re.compile(r"^\W*(toh|to|ab|aur|haan|han|ha|ji|nahi|nahin|theek|achha|ok|okay|so|and|but|lekin|par|"
                    r"matlab)\b|\b(kya\s+karun|kya\s+karu|kitne\s+din|kab\s+tak|dobara|phir\s+se|agar)\b", re.I)
NEW_REG = re.compile(r"\b(otr\s+kaise\s+ban\w*|otr\s+(banana|banwana)\s+hai|otr\s+banta\s+kaise|registration\s+kaise|"
                     r"(naya|nayi)\s+(otr|account|registration)\s+kaise|account\s+(kaise|kahan\s+se)\s+ban\w*|"
                     r"how\s+(do\s+i|to)\s+(register|create)|pehli\s+baar\s+(otr|registration|account|form))", re.I)
CLOSING = re.compile(r"\b(thank|thanks|dhanyavaad|dhanyawad|shukriya|bas\s+itna|bas\s+itna\s+hi|bye|"
                     r"aur\s+kuch\s+nahi|that'?s\s+all|theek\s+hai\s+sir|ok\s+sir|ho\s+gaya\s+sir)\b", re.I)
QUESTION = re.compile(r"\?|\b(kya|kaise|kab|kitn\w*|kahan|kyun|kaun\w*|kis|can\s+i|how|what|when|where|why|should)\b",
                      re.I)
REASK = re.compile(r"samjh?a\s+nahi|samajh\s+nahi\s+aaya|phir\s+se\s+bata|dobara\s+bata|kya\s+matlab|matlab\s+kya|"
                   r"repeat|ek\s+baar\s+aur\s+bata|didn'?t\s+understand|say\s+again|kya\s+bola", re.I)


QWORD = re.compile(r"\b(kya|kaise|kab|kitn\w*|kahan|kyun|kaun\w*|kis|can\s+i|how|what|when|where|why|should)\b", re.I)
WHAT_NOW = re.compile(r"^\W*(sir|madam|ji|toh|to|ab|toh\s+ab|to\s+ab|phir|fir)?\W*(ab\s+)?(main\s+|hum\s+)?kya\s+"
                      r"(karun|karu|karoon|karein|kare|karna\s+(hai|hoga|padega|chahiye)|hoga|kiya\s+jaye)\W*$", re.I)


def question_parts(t: str) -> list[str]:
    """The separate things the caller asks in one turn ("fee kitni hai? aur certificate kab ka chahiye?")."""
    out = []
    for seg in re.split(r"(?<=\?)", t):             # each "?" stays with its own sentence
        for x in re.split(r"\baur\s+(?=\w+\s+\w+)|\balso\b|\bsaath\s+hi\b", seg, flags=re.I):
            x = x.strip()
            if len(x.split()) >= 3 and (x.endswith("?") or QWORD.search(x)) and not WHAT_NOW.match(x):
                out.append(x.rstrip("?").strip())
    return out


def n_questions(t: str) -> int:
    return max(1, min(3, len(question_parts(t))))


CONTINUE = re.compile(r"^\W*(ji\s+|haan\s+|ok\s+|achha\s+|theek\s+hai\s+)?(uske|iske|us\s+ke|is\s+ke)\s+baad|"
                      r"^\W*(aur|phir|fir|aage|next|then)\W*(kya|kya\s+karun|kya\s+karu|kya\s+karna\s+hai)?\W*$", re.I)
_LINE_EMB: dict[str, np.ndarray] = {}


def closest_lines(cid: str, inv: dict[str, str], v: np.ndarray, n: int = 3) -> list[str]:
    """The case lines closest in meaning to the caller's question (bge-m3 is trained to match questions with
    answers): a hint against simply taking the next line in the KB's order."""
    keys = [k for k in inv if k.startswith("K")]
    if not keys:
        return []
    if cid not in _LINE_EMB:                        # K numbering is fixed per case, so one encoding per case
        with EMB_LOCK:
            _LINE_EMB[cid] = np.asarray(EMB_MODEL.encode([inv[k] for k in keys], normalize_embeddings=True,
                                                         batch_size=32, show_progress_bar=False), dtype=np.float32)
    sims = _LINE_EMB[cid] @ v
    return [keys[i] for i in np.argsort(-sims)[:n]]


OWN_ESC = re.compile(r"escalat|team\s+ko\s+bhej|aage\s+bhej|team\s+ko\s+de", re.I)
PICK_SYSTEM = (
    "You are the brain of a polite Hindi/Hinglish phone agent for the UPESSC myOTR portal. You never write "
    "sentences: you choose which APPROVED LINES the agent says next. Choose 1 or 2 lines that respond to the "
    "caller's LAST message. Rules: answer the caller's CURRENT question first, with the line that answers it, "
    "even if that line comes later in the list; never ask for something the caller already told; ask a clarifying "
    "question only if its answer is still unknown and you cannot answer without it; never put a question and an "
    "escalation in the same reply; never add a line about something the caller did not ask; never choose a line "
    "the agent already said. If no unsaid line answers the caller, choose the KB-wide line that fits (escalation, "
    "no official time, 'Aur koi sawaal hai?') rather than an unrelated line. If a case line gives the date, "
    "deadline or amount the caller asks about, choose it, never the 'no official time' line. Prefer the KB's lines "
    "over generic "
    "lines. Only when the caller "
    "says 'uske baad?', 'aur?', 'phir?' continue with the next unsaid step in the listed order. Lines marked "
    "[only for <exam>] apply to that exam only: if the caller's exam is unknown, ask which exam instead. Never "
    "answer a direct question with 'Aur koi sawaal hai?' or a bare escalation when a line answers it. Natural and "
    "short, like a real agent.")

EXAM_TAGS = [("AP", re.compile(r"assistant\s+professor|asst\.?\s*prof", re.I)),
             ("ATP", re.compile(r"assistant\s+teacher|sahayak\s+adhyapak|primary\s+teacher", re.I)),
             ("PGT", re.compile(r"\bpgt\b|lecturer|pravakta", re.I)),
             ("STET", re.compile(r"special\s+tet", re.I)),
             ("UPTET", re.compile(r"\buptet\b", re.I))]
_CASE_TAGS: dict[str, set] = {}


def case_exams(cid: str) -> set:
    """The exams a KB case applies to; empty means all exams."""
    if cid not in _CASE_TAGS:
        ex = (CASES.get(cid) or {}).get("exam")
        txt = " ".join(map(str, ex)) if isinstance(ex, list) else str(ex or "")
        _CASE_TAGS[cid] = set() if re.search(r"all\s+exams", txt, re.I) else {t for t, rx in EXAM_TAGS if rx.search(txt)}
    return _CASE_TAGS[cid]


def mentioned_exams(text: str) -> set:
    return {t for t, rx in EXAM_TAGS if rx.search(text)}


def exam_fits(cid: str, ex: set) -> bool:
    """A case written for another exam must not answer this caller (an AP rule to an Assistant Teacher)."""
    tags = case_exams(cid)
    return not ex or not tags or bool(tags & ex)


YES_NO = {"type": "object", "additionalProperties": False, "required": ["answer"],
          "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}}}
LINE_EXAMS = {"AP": "Assistant Professor", "ATP": "Assistant Teacher", "PGT": "PGT", "STET": "Special TET"}


def _yes(r: str) -> bool:
    j = extract_json(r) or {}
    return bool(re.match(r"\W*yes\b", str(j.get("answer", "")) if j else r, re.I))   # JSON (llama-server) or text


def line_exams(t: str) -> set:
    """The exams a single line is written for (none, or three and more, means a general line)."""
    tags = {x for x in mentioned_exams(t) if x in LINE_EXAMS}
    return tags if len(tags) <= 2 else set()


KNOWN_BY_RULE = [   # (the agent's question, what in the caller's words already answers it, skip "kab/when" questions)
    (re.compile(r"kaun(sa|si)\s+exam|kis\s+exam|exam\s+kaun|\bpgt\s+ya\b|teacher,?\s+pgt|ya\s+assistant\s+professor\s*\?|"
                r"(assistant\s+teacher|assistant\s+professor|pgt)[^?]{0,40}baat\s+kar\s+rahe", re.I),
     re.compile(r"assistant\s+(teacher|professor)|\bpgt\b|lecturer|pravakta|sahayak\s+adhyapak|special\s+tet|\b(up)?tet\b|"
                r"\bctet\b|\btgt\b|\blt\s+grade\b|primary\s+teacher", re.I), True),
    (re.compile(r"\b(category|shreni|varg)\b", re.I),
     re.compile(r"\b(obc|sc|st|ews|general|gen|unreserved|pwd|divyang|viklang|pichhda|anusuchit)\b", re.I), True),
    (re.compile(r"\block\b|final\s+submit", re.I),
     re.compile(r"\block\b|final\s+submit|submit\s+(ho|kar)\s+(gaya|diya|chuka|di)|lock\s+nahi", re.I), True),
    # "jaati praman patra ki baat hai na, EWS ki nahi?" after "mera OBC certificate"
    (re.compile(r"jaati\s+praman\s+patra\s+ki\s+baat|caste[^?]{0,30}certificate\s+ki\s+baat|ews\s+ki\s+nahi|ews\s+ya\s+niwas", re.I),
     re.compile(r"\b(obc|sc|st)\b[^.?!]{0,30}(certificate|praman)|caste\s+certificate|jaati|jati\s+praman|caste\s+c", re.I), True),
    # paid or not, after "paisa kat gaya" / "payment kar di" / "payment pending"
    (re.compile(r"payment\s+(ho\s+chuk|kar\s+di|kiya\s+hai|hua)|paisa\s+kata|fees?\s+(ho\s+gayi|pay\s+ho|paid\s+dikh|bhar\s+di)|"
                r"lock\s+aur\s+fees?\s+ho", re.I),
     re.compile(r"(payment|fees?)\s+(bhi\s+)?(kar|ho|bhar|pay)\s*(di|diya|chuki|chuka|gaya|gayi|kiya|kar\s+di)|paisa\s+(bhi\s+)?kat|"
                r"kat\s+gay|payment\s+pending|pay\s+kar\s+di|paid\s+(hai|ho)", re.I), True),
    # "kab kiya / kitni der pehle?" after "20 minute ho gaye", "kal kiya tha"
    (re.compile(r"kab\s+kiya|kitni\s+der|kitne\s+din\s+(pehle|se)|kab\s+banaya", re.I),
     re.compile(r"\b\d+\s*(minute|min|ghante|ghanta|hour|din|days?|mahine)\b|\b(kal|parson|aaj\s+(hi|subah)|abhi\s+abhi)\b", re.I), False),
    # which ID document, after the caller named Aadhaar / PAN / driving licence
    (re.compile(r"kaun(sa|se)\s+(id\s+)?document|kis\s+document", re.I),
     re.compile(r"aadha?a?r|adhar|\bpan\b|driving\s+licen", re.I), True),
    # UP domicile, after the caller said UP or named another state
    (re.compile(r"mool\s+ni[vw]asi|\bup\s+ke\s+(hain|ho)\b", re.I),
     re.compile(r"\bup\s+(ka|ki|ke|se)\b|uttar\s+pradesh|mool\s+ni[vw]asi|\b(rajasthan|bihar|madhya\s+pradesh|delhi|haryana|"
                r"uttarakhand|jharkhand|punjab|gujarat|maharashtra|bengal)\b", re.I), True),
    # portal status, after "Pay Now dikha raha" / "pending dikha raha"
    (re.compile(r"(exact\s+)?status\s+kya\s+hai|kya\s+dikh\s+raha\s+hai[^?]*(due|pending|unpaid|paid)", re.I),
     re.compile(r"pay\s+now|pending|\bdue\b|unpaid|paid\s+dikh|status", re.I), True),
]
ASKS_WHEN = re.compile(r"\bkab\b|\bpehle\b|\bbaad\b|\bwhen\b", re.I)   # "lock kab hua?" is not answered by "locked"


def known_by_rule(s: dict, question: str) -> bool:
    said = " ".join(x for sp, x in s["turns"] if sp == "Caller")
    return any(q.search(question) and ans.search(said) and not (skip_when and ASKS_WHEN.search(question))
               for q, ans, skip_when in KNOWN_BY_RULE)


def already_answered(s: dict, question: str, known: str = "") -> bool:
    """Before asking, check the caller has not already told us (the most common complaint of the reviewers). The
    whole conversation, not only the caller's words: a bare "haan" or "PGT" means something only after the
    agent's question."""
    r = llm([{"role": "system", "content": "You check a phone call between a helpline agent and a caller. Answer yes or no."},
             {"role": "user", "content": f"CONVERSATION:\n{_conv(s, 16)[-2200:]}\n\n"
                                         + (f"Note on what the caller has told: {known}\n\n" if known else "")
                                         + f"The agent is about to ask: \"{question}\"\nHas the caller ALREADY given "
                                           f"this information or answered this, even in other words? Answer yes or no."}],
            max_tokens=24, schema=YES_NO, judge=True, tag="already_answered")
    return _yes(r)


def same_problem(s: dict, cid: str, caller: str) -> bool:
    """Before moving a follow-up to another case, one yes/no question: is it still about the current problem? The
    small model gets this right far more often than a choice among seven look-alike cases (round 7: a forgotten-
    password call drifted to the email-OTP case on "naya OTR bana loon?")."""
    c = CASES.get(cid) or {}
    asks = "; ".join(_say(c.get("candidate_may_ask"))[:6])
    last_agent = next((x for sp, x in reversed(s["turns"][:-1]) if sp == "Agent"), "")
    r = llm([{"role": "system", "content": "You check a phone call to the UPESSC myOTR helpline. Answer yes or no."},
             {"role": "user", "content": f"Topic of the call so far: {c.get('sub_category', cid)}\n"
                                         f"Questions this topic covers: {asks[:600]}\n\n"
                                         f"Agent's last reply: {mask(last_agent)}\nCaller's new message: {mask(caller)}\n\n"
                                         "Is the caller's new message still about this same topic (an answer, a detail, "
                                         "a worry or a follow-up question about the same problem)? Answer no if it asks "
                                         "about a different matter (another process, fee, document, exam rule or date)."}],
            max_tokens=24, schema=YES_NO, judge=True, tag="same_problem")
    return _yes(r)


STAGES = {"registration": re.compile(r"registration|register|naya\s+account|otr\s+bana|sign\s*up", re.I),
          "login": re.compile(r"\blogin\b|log\s+in|sign\s*in|password", re.I),
          "payment": re.compile(r"payment|\bfees?\b|paisa|debit|refund|receipt", re.I),
          "upload": re.compile(r"upload|photo|signature|document|certificate|marksheet", re.I)}


def stage_clash(cid: str, caller: str) -> bool:
    """The caller names a stage (registration, login, payment, upload) that the current case is not about."""
    title = f"{cid} {(CASES.get(cid) or {}).get('sub_category', '')}"
    named = [k for k, rx in STAGES.items() if rx.search(caller)]
    return bool(named) and not any(STAGES[k].search(title) for k in named)


def lesson_case(v: np.ndarray, ex: set) -> str | None:
    """The judged case for a caller line that is almost word for word a corrected situation."""
    if not len(MEM_ROWS):
        return None
    i = int(np.argmax(MEM_EMB @ v))
    r = MEM_ROWS[i]
    return r["case"] if float(MEM_EMB[i] @ v) >= 0.92 and r.get("case") in CASES and exam_fits(r["case"], ex) else None


AB = {"type": "object", "additionalProperties": False, "required": ["better"],
      "properties": {"better": {"type": "string", "enum": ["A", "B"]}}}


def better_than_no_info(s: dict, caller: str, reply: str) -> bool:
    """A: the chosen reply, B: the honest 'no official information, I am forwarding your question'. True = A."""
    prev = next((t for sp, t in reversed(s["turns"][:-1]) if sp == "Agent"), "")
    r = llm([{"role": "system", "content": "You compare two replies of a phone helpline agent. Answer A or B."},
             {"role": "user", "content": f"Agent's previous reply: {mask(prev)}\nCaller now says: {mask(caller)}\n\n"
                                         f"Reply A: \"{reply}\"\nReply B: \"{DONT_KNOW}\"\n\n"
                                         "Which reply is better for this caller right now? A reply that answers the "
                                         "question, or asks something needed to answer it, is better than B. A reply "
                                         "about a different matter than the caller's question is worse than B."}],
            max_tokens=24, schema=AB, judge=True, tag="relevance")
    j = extract_json(r) or {}
    return str(j.get("better", "A")).upper() != "B"


TOPICS = {
    "Registration & Portal": "creating the OTR account, mobile/email OTP, login and password, filling, submitting, "
                             "editing or correcting the form, lock, print, portal errors",
    "Identity & Documents": "Aadhaar / ID document, name, father's name or DOB mismatch, photo, signature, "
                            "declaration and certificate uploads, which documents are needed, marksheets",
    "Eligibility & Qualifications": "who can apply, age limit and relaxation, qualifications (B.Ed, D.El.Ed, TET, "
                                    "NET, PhD), category / reservation, domicile, other states",
    "Fees & Payment": "how much fee, payment failed or debited, paid twice, refund, receipt, payment modes",
    "General Queries": "exam date, result, admit card, exam centre, other exams, follow-up on an earlier complaint",
}
TOPIC_CASES = {t: [cid for cid, c in CASES.items() if c.get("category") == t] for t in TOPICS}


def route_tree(s: dict, caller: str, ex: set, can_ask: bool) -> str | None:
    """Topic first (5 choices), then the exact case among ALL cases of that topic. Returns a case id, "ASK"
    (no problem said yet) or None."""
    conv = _conv(s, 8)
    menu = "\n".join(f"{k}: {v}" for k, v in TOPICS.items()) + \
        ("\nNOT_SAID_YET: the caller has not yet said what the problem or question is" if can_ask else "")
    enum = list(TOPICS) + (["NOT_SAID_YET"] if can_ask else [])
    r1 = llm([{"role": "system", "content": "You sort a call to the UPESSC myOTR exam-registration helpline into a "
                                            "topic. Answer with the topic only."},
              {"role": "user", "content": f"TOPICS:\n{menu}\n\nCONVERSATION:\n{conv}\n\nCaller's LAST message: "
                                          f"{mask(caller)}\nWhich topic is the caller's last message about?"}],
             max_tokens=24, schema={"type": "object", "additionalProperties": False, "required": ["topic"],
                                    "properties": {"topic": {"type": "string", "enum": enum}}}, judge=True, tag="route_topic")
    topic = (extract_json(r1) or {}).get("topic") or next((t for t in enum if t in r1), None)
    if topic == "NOT_SAID_YET":
        return "ASK"
    cands = [c for c in TOPIC_CASES.get(topic, []) if exam_fits(c, ex) and c not in s.get("rejected", set())]
    if not cands:
        return None
    menu2 = "\n".join(f"{c}: {CASES[c]['sub_category']}" for c in cands)
    r2 = llm([{"role": "system", "content": "You route a call to the UPESSC myOTR helpline to the knowledge-base case "
                                            "that answers the caller's question. Answer with the case id only, or "
                                            f"NONE if no case fits.\n\nCASES ({topic}):\n{menu2}"},
              {"role": "user", "content": f"CONVERSATION:\n{conv}\n\nCaller's LAST message: {mask(caller)}\n"
                                          "Which case answers the caller's last message?"}],
             max_tokens=32, schema={"type": "object", "additionalProperties": False, "required": ["case"],
                                    "properties": {"case": {"type": "string", "enum": cands + ["NONE"]}}},
             judge=True, tag="route_case")
    got = (extract_json(r2) or {}).get("case") or next((c for c in cands if c in r2), "")
    print(f"route tree: {topic} -> {got or 'NONE'}", flush=True)
    return got if got in cands else None


def kb_llm_turn(s: dict, caller: str) -> str | None:
    """The LLM reads the whole conversation and CHOOSES; only approved KB lines are SPOKEN (it outputs line ids, so
    it cannot invent a word). The topic is locked: follow-ups ("toh ab kya karun", "haan", "kitne din") never move
    the call to another case; only a sentence that clearly describes a different problem is re-routed."""
    _CTX.s = s
    fr = flow_reply(s, caller)
    if fr:                                           # a judged situation: the approved reply, no LLM needed
        if fr[1] in CASES and fr[1] != s.get("case"):
            s["case"], s["case_turns"] = fr[1], 0
        s["case_turns"] = s.get("case_turns", 0) + 1
        print(f"flow table answered ({fr[1]})", flush=True)
        return fr[0]
    rejected = s.setdefault("rejected", set())
    text = normalise(caller)
    words = re.findall(r"[a-z']+", caller.lower())
    cur = s.get("case")
    if cur is None and len(words) < 5:               # short turns with no case yet: everything the caller said
        text = normalise(" ".join(x for sp, x in s["turns"] if sp == "Caller"))
    v = embed(" ".join(text.split()[-80:]))
    sims = CARD_EMB @ v
    ex = mentioned_exams(" ".join(x for sp, x in s["turns"] if sp == "Caller"))
    top = [CARD_KEY[i] for i in np.argsort(-sims)[:10] if CARD_KEY[i] not in rejected and exam_fits(CARD_KEY[i], ex)][:6]
    if OTHER_STATE.search(caller) and "ELG-CAT-001" not in top:
        top = ["ELG-CAT-001"] + top[:5]              # another state: a strong hint, the router decides
    hinted = [r["case"] for r in lessons(v, None, 3) if r.get("case") in CASES and exam_fits(r["case"], ex)]
    asks = [c for c in ask_candidates(embed(normalise(caller)), 3) if c not in rejected and exam_fits(c, ex)]
    top = list(dict.fromkeys(hinted[:2] + top[:4] + asks + top[4:]))[:9]   # reviewers' cases, descriptions, questions
    if OUT_OF_SCOPE.search(caller) and "GEN-OOS-001" not in top:
        top = ["GEN-OOS-001"] + top[:6]              # Super TET is not this helpline's exam: a strong hint only
    forced = None
    if not forced and NEW_REG.search(caller) and cur != "REG-NEWREG-001":
        forced = "REG-NEWREG-001"                     # a first-timer: the registration steps, not "don't make a new OTR"
    if not forced and cur is None and (lc := lesson_case(v, ex)):
        forced = lc                                   # a situation the judges already corrected
    if not forced and len(words) >= 4:                # the KB's own example questions: the case at once
        va = embed(normalise(caller))
        sa = ASK_EMB @ va
        bi = int(np.argmax(sa))
        if exam_fits(ASK_KEY[bi], ex) and ASK_KEY[bi] not in rejected and (
                (cur is None and float(sa[bi]) >= KB_ASK_FIRST) or (cur and ASK_KEY[bi] != cur and float(sa[bi]) >= KB_ASK_SWITCH)):
            forced = ASK_KEY[bi]
            print(f"kb question match {float(sa[bi]):.2f} -> {forced}", flush=True)
    need_route = cur is None or bool(OUT_OF_SCOPE.search(caller)) or bool(cur and stage_clash(cur, caller))
    if cur and not forced and (not exam_fits(cur, ex) or (len(words) >= 5 and top and top[0] != cur)
                               or (hinted and hinted[0] != cur and len(words) >= 4)):
        need_route = True                             # a follow-up can raise a new topic: the router decides
    if forced:
        cid = forced
    elif need_route:
        allc = normalise(" ".join(x for sp, x in s["turns"] if sp == "Caller"))
        cands = [c for c in dict.fromkeys(([cur] if cur else []) + top + kb_candidates(allc, 3)) if exam_fits(c, ex)][:9]
        if not cands:
            cands = top[:5] or ([cur] if cur else [])
        menu = "\n".join(f"{c}: {CASES[c]['sub_category']}" for c in cands)
        asked = {x.strip() for sp, t in s["turns"][:-1] if sp == "Agent" for x in sentences(t)}
        can_ask = cur is None and not (GREET_ASK in asked and GLOBAL_LINES[3] in asked)
        tree = route_tree(s, caller, ex, can_ask) if cur is None else None   # a new call: the whole KB tree
        if tree == "ASK":
            return GREET_ASK if GREET_ASK not in asked else GLOBAL_LINES[3]
        if tree:
            cands = list(dict.fromkeys([tree] + cands))
        route = "" if tree else llm([{"role": "system", "content": (
            "You route a UPESSC myOTR helpline call to the knowledge-base case for the caller's problem. Look at "
            "the caller's LAST message: if it raises a different problem or question than the current case, choose "
            "the case for that new question; if it continues the same problem (answers, details, follow-up on the "
            "same thing), keep the current case. Answer with the case id only, or NONE if no case fits."
            + (" If the caller has NOT yet said what the problem or question is (only a greeting, the exam or form "
               "name, 'ek query thi', or an unfinished sentence), answer ASK." if can_ask else ""))},
            {"role": "user", "content": f"CONVERSATION:\n{_conv(s)}\n\nCurrent case: {cur or 'none'}\n\n"
                                        f"Caller's LAST message: {mask(caller)}\n\nCASES:\n{menu}\n\nWhich case?"}],
            max_tokens=32, schema={**ROUTE, "properties": {"case": {"type": "string",
                                                                    "enum": cands + ["NONE"] + (["ASK"] if can_ask else [])}}},
            judge=True, tag="route")
        got = tree or (extract_json(route) or {}).get("case") or next((c for c in cands + ["NONE", "ASK"] if c in route), "")
        if got == "ASK" and can_ask:                  # no problem stated yet: ask for it, never guess a case
            print("route: ASK (no problem stated yet)", flush=True)
            return GREET_ASK if GREET_ASK not in asked else GLOBAL_LINES[3]
        cid = got if got in cands else (cur or (cands[0] if cands else None))
        if got == "NONE" and not cur:
            cid = None
    else:
        cid = cur
    if cid != cur:
        print(f"route: {cur} -> {cid}" + (" (forced)" if forced else ""), flush=True)
        s["case_turns"] = 0
    s["case"], s["case_score"] = cid, 1.0
    s["case_turns"] = s.get("case_turns", 0) + 1
    prev_callers = [x for sp, x in s["turns"][:-1] if sp == "Caller"]
    reask = bool(REASK.search(caller)) or any(len(set(re.findall(r"\w+", caller.lower())) & set(re.findall(r"\w+", x.lower())))
                                              >= 0.8 * max(1, len(set(re.findall(r"\w+", caller.lower())))) for x in prev_callers[-2:])
    said_all = {x.strip() for sp, t in s["turns"][:-1] if sp == "Agent" for x in sentences(t)}
    said = set() if reask else said_all
    prev_agent = next((t for sp, t in reversed(s["turns"][:-1]) if sp == "Agent"), "")
    blocked = said                                   # round 8: repeated lines were judged lame 55% of the time
    case_inv = {f"K{i}": x for i, x in enumerate(case_lines(cid), 1)} if cid else {}
    nq = n_questions(caller)
    second = None
    if nq > 1 and cid:
        parts = question_parts(caller)
        ranked = [[CARD_KEY[i] for i in np.argsort(-(CARD_EMB @ embed(normalise(x))))[:8] if exam_fits(CARD_KEY[i], ex)]
                  for x in parts]
        main = min(range(len(parts)), key=lambda j: ranked[j].index(cid) if cid in ranked[j] else 99)
        j = next((j for j in range(len(parts)) if j != main and cid not in ranked[j][:2]), None)
        cands2 = [c for c in ranked[j][:4] if c != cid] if j is not None else []
        if cands2:                                   # the part the current case does not cover: its own case
            menu2 = "\n".join(f"{c}: {CASES[c]['sub_category']}" for c in cands2)
            r2 = llm([{"role": "system", "content": "You match a caller's question to a helpline knowledge-base case. "
                                                    "Answer with the case id only, or NONE if none fits."},
                      {"role": "user", "content": f"Question: {mask(parts[j])}\n\nCASES:\n{menu2}\n\nWhich case answers "
                                                  f"this question?"}],
                     max_tokens=32, schema={**ROUTE, "properties": {"case": {"type": "string", "enum": cands2 + ["NONE"]}}},
                     judge=True, tag="second")
            got2 = (extract_json(r2) or {}).get("case") or next((c for c in cands2 if c in r2), "")
            second = got2 if got2 in cands2 else None
            print(f"second question {parts[j][:60]!r} -> {second} (from {cands2})", flush=True)
    if second:                                       # the second question's own case, offered as R lines
        for i, x in enumerate(case_lines(second)[:12], 1):
            if x.strip() not in blocked:
                case_inv[f"R{i}"] = x
    ex4 = ex & set(LINE_EXAMS)
    other_exam = {k for k, x in case_inv.items() if ex4 and line_exams(x) and not (line_exams(x) & ex4)}
    only_for = {} if ex4 else {k: ", ".join(LINE_EXAMS[t] for t in sorted(line_exams(x)))
                               for k, x in case_inv.items() if line_exams(x)}
    extra = {}
    since = " ".join(x for sp, x in s["turns"][-2 * s["case_turns"]:] if sp == "Caller")
    if NEW_ACCOUNT.search(caller) and not NEW_REG.search(caller) and cid != "REG-NEWREG-001":
        extra["G1"] = GLOBAL_LINES[0]
    if ASK_TIME.search(caller):
        extra["G2"] = GLOBAL_LINES[1]
    own_esc = any(OWN_ESC.search(x) for x in case_inv.values())
    if cid and not own_esc and (TRIED.search(since) or s["case_turns"] >= 3):   # the case's own escalation first
        extra["G3"] = GLOBAL_LINES[2]
    if not cid:                                      # only while the problem is still unknown
        extra["G4"] = GLOBAL_LINES[3]
    if CLOSING.search(caller) and not QUESTION.search(caller):   # "Aur koi sawaal hai?" only when they wrap up
        extra["G5"] = GLOBAL_LINES[4]
    if not cid:
        extra["G7"] = DONT_KNOW
    lesson_txt = ""
    for n, r in enumerate(lessons(v, cid), 1):
        good = r["good_reply"]
        mid = f"M{n}"
        if is_approved(good) and (r.get("case") == cid or good in GLOBAL_LINES):   # never another case's line
            extra[mid] = good
        lesson_txt += (f"- Caller said: {r['caller']}\n  Wrong reply: {r.get('bad_reply', '')}\n  Right reply: {good}"
                       + (f" (= {mid})" if mid in extra else "") + "\n")
    extra = {k: t for k, t in extra.items() if not any(y.strip() in said for y in sentences(t))}
    near = ([k for k in closest_lines(cid, case_inv, v) if k not in other_exam]
            if cid and QUESTION.search(caller) and not CONTINUE.search(caller) and not reask else [])
    facts = str((CASES.get(cid) or {}).get("verified_resolution", ""))[:700] if cid else "No KB case fits: answer no facts."
    # stable first (case lines, facts), then the growing conversation, then what changes every turn: the
    # local LLM server reuses its cache for everything up to the new turn
    user = (f"CASE {cid or 'none'} LINES:\n" + "\n".join(f"{k}: {v}" + (f"  [only for {only_for[k]}]" if k in only_for else "")
                                                         for k, v in case_inv.items() if k not in other_exam) +
            f"\n\nCASE FACTS (for understanding only): {facts}\n\nCONVERSATION:\n{_conv(s, 16)}\n\n"
            "EXTRA LINES FOR THIS TURN:\n" + ("\n".join(f"{k}: {v}" for k, v in extra.items()) or "(none)") +
            f"\n\nAlready said by the agent (never choose again): " +
            (", ".join(k for k, v in case_inv.items() if v.strip() in blocked and k not in other_exam) or "nothing") +
            (f"\n\nLESSONS FROM PAST CALLS (a reviewer corrected these; follow them):\n{lesson_txt}" if lesson_txt else "") +
            (f"\n\nThe caller asked {nq} separate things: choose one line that answers EACH of them"
             + (f" (R lines belong to case {second}, for the other question)." if second else ".") if nq > 1 else "") +
            (f"\n\nThe caller did not understand and is asking again: choose a line that explains the same thing "
             f"more simply if there is one, otherwise repeat the clearest line." if reask else "") +
            (f"\n\nCase lines closest in meaning to the caller's question (check them first): {', '.join(near)}"
             if near else "") +
            f"\n\nCaller's last message: {mask(caller)}\nChoose the line ids, in speaking order.")
    early = s["case_turns"] <= 1 and not TRIED.search(since)   # first turn on the case, nothing tried yet:
    allowed = [k for k, v in case_inv.items()
               if v.strip() not in blocked and k not in other_exam and not (early and OWN_ESC.search(v))]
    allowed += list(extra)                                       # give the steps before escalating
    if not allowed:
        return None
    lines_schema = {"type": "array", "minItems": 1, "maxItems": 3 if nq > 1 else 2, "items": {"type": "string", "enum": allowed}}
    if REASON:   # a short note first (what the caller wants, what they already said), then the choice. Plain
        # text, not JSON: forced into a JSON grammar the small model pads whitespace until it runs out of tokens
        user += ("\nAnswer in exactly three lines:\nWANTS: <what the caller wants now, a few English words>\n"
                 "KNOWN: <what the caller already told, a few English words>\nLINES: <"
                 + ("1 to 3" if nq > 1 else "1 or 2") + " line ids, comma separated>")
        pick = llm([{"role": "system", "content": PICK_SYSTEM}, {"role": "user", "content": user}],
                   max_tokens=90, judge=True, tag="pick")
    else:
        pick = llm([{"role": "system", "content": PICK_SYSTEM}, {"role": "user", "content": user}],
                   max_tokens=30, schema={**PICK, "properties": {"lines": lines_schema}}, judge=True)
    inv = {**case_inv, **extra}
    m = re.search(r"lines\W*:?(.*)$", pick, re.I | re.S)
    got = (extract_json(pick) or {}).get("lines") or re.findall(r"\b[KGMR]\d+\b", m.group(1) if m else pick)
    raw_ids = list(dict.fromkeys(got))
    ids = [x for x in raw_ids if x in allowed]
    if not ids and raw_ids:                          # it chose lines already said: tell it, and ask once more
        retry = llm([{"role": "system", "content": PICK_SYSTEM},
                     {"role": "user", "content": user + f"\n\n{', '.join(raw_ids)} cannot be used now (already said "
                                                        f"or not allowed). Choose ONLY from: {', '.join(allowed)}"}],
                    max_tokens=90, judge=True, tag="pick_retry")
        m2 = re.search(r"lines\W*:?(.*)$", retry, re.I | re.S)
        ids = [x for x in dict.fromkeys(re.findall(r"\b[KGMR]\d+\b", m2.group(1) if m2 else retry)) if x in allowed]
    if not ids:                                      # still nothing: the case's next unsaid step in KB order,
        order = [k for k in case_inv                 # never another case's line
                 if k in allowed and k.startswith("K") and case_inv[k].strip() not in said_all]
        ids = order[:1] or [k for k in ("G3", "G5", "G6") if k in allowed][:1]
        print(f"kb-llm fell back to the next step {ids}; raw: {pick[:160]!r}", flush=True)
    if ids and len(words) >= 4 and QUESTION.search(caller) and not CONTINUE.search(caller) and not reask \
            and not all(x.strip() in said_all for x in sentences(DONT_KNOW)):
        if not better_than_no_info(s, caller, " ".join(inv[x] for x in ids)):   # an answer about another matter
            inv["G7"] = DONT_KNOW
            ids = ["G7"]
            allowed = list(dict.fromkeys(allowed + ["G7"]))
            print("relevance check: 'not in the KB, see the Aayog website' instead of an off-topic line", flush=True)
    km = re.search(r"known\W*:?\s*(.*)", pick, re.I)
    known = km.group(1).split("\n")[0].strip()[:240] if km else ""
    dropped = [x for x in ids if inv[x].rstrip().endswith("?")
               and (known_by_rule(s, inv[x]) or already_answered(s, inv[x], known))]
    if dropped:
        ids = [x for x in ids if x not in dropped]
        if not ids:                                  # the next step that is not a question already answered
            nxt = [k for k in case_inv if k in allowed and k not in dropped and k.startswith("K")
                   and case_inv[k].strip() not in said_all and not inv[k].rstrip().endswith("?")]
            ids = nxt[:1] or [k for k in ("G3", "G5") if k in allowed][:1]
    if len(ids) > 1 and any(x == "G3" or OWN_ESC.search(inv[x]) for x in ids):   # escalating: no question too
        ids = [x for x in ids if x == "G3" or OWN_ESC.search(inv[x]) or not inv[x].rstrip().endswith("?")]
    qs = [x for x in ids if inv[x].rstrip().endswith("?")]
    esc = [x for x in ids if x == "G3" or OWN_ESC.search(inv[x])]
    ids = [x for x in ids if x not in qs[1:] and x not in esc[1:]]   # one question, one escalation at most
    ids.sort(key=lambda x: inv[x].rstrip().endswith("?"))            # the answer first, the question last
    if not ids:
        return None
    if PICK_LOG:                                     # every choice, for training the chooser on judged replies
        with PICK_LOCK, PICK_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"sid": s.get("sid", ""), "turn": len(s["turns"]), "caller": caller, "case": cid,
                                 "system": PICK_SYSTEM, "user": user, "allowed": allowed,
                                 "inventory": {k: inv[k] for k in allowed}, "pick": pick, "chosen": ids},
                                ensure_ascii=False) + "\n")
    out: list[str] = []                              # a lesson and a KB line can carry the same sentence
    for x in ids:
        for y in sentences(inv[x]):
            if all(_norm_line(y) != _norm_line(z) for z in out):
                out.append(y)
    if not reask:
        kept = [y for y in out if not (y.strip() in said_all and (y.rstrip().endswith("?") or OWN_ESC.search(y)))]
        if not kept and all(OWN_ESC.search(y) for y in out) and GLOBAL_LINES[4] not in said_all:
            kept = [GLOBAL_LINES[4]]                 # already escalated: offer help with anything else instead
        out = kept or out
    return " ".join(out)


def kb_turn(s: dict, caller: str) -> str:
    """One caller turn, answered only with approved KB lines. Greetings, a request for a person, other states
    and out-of-scope exams have their own rules; a "nahi" to the agent's "is this your problem?" question moves
    on to the next most likely case, the way a person would."""
    words = re.findall(r"[a-z']+", caller.lower())
    vague = all(w in FILLER_WORDS for w in words) or len(words) <= 2
    rejected = s.setdefault("rejected", set())
    if HUMAN.search(caller):
        return HUMAN_REPLY
    if s.get("case") is None and vague and not NEGATIVE.match(caller):
        return GREET_ASK
    last = s.get("last_unit")
    if (s.get("case") and last and last[0] == s["case"] and len(words) <= 4 and NEGATIVE.match(caller)
            and _confirms_topic(case_units(s["case"])[0][last[1]])):
        rejected.add(s["case"])                      # "nahi": wrong case, try the next one
        nxt = [c for c in s.get("cands", []) if c not in rejected]
        s["case"] = nxt[0] if nxt else None
        return kb_reply(s, s["case"], caller) if s["case"] else GENERIC_ASK[0]
    if OUT_OF_SCOPE.search(caller):
        s["case"], s["case_score"] = "GEN-OOS-001", 9.0
    elif OTHER_STATE.search(caller):
        s["case"], s["case_score"] = "ELG-CAT-001", 9.0
    elif s.get("case") and len(words) <= 8 and s["turns"][-2][1].rstrip().endswith("?"):
        pass                                         # a short answer to the agent's question: same topic
    elif not vague:
        cands = [c for c in kb_candidates(caller) if c not in rejected]
        s["cands"] = cands
        if cands and (s.get("case") is None or s["case"] not in cands[:3]):   # stay on topic unless it moved
            s["case"], s["case_score"] = cands[0], 1.0
    return kb_reply(s, s.get("case"), caller)


@app.post("/api/debug_route")
async def debug_route(request: Request):
    """Top cases per text from each card index (CALLAI_CARDS_COMPARE=1): for measuring retrieval offline."""
    texts = (await request.json()).get("texts", [])
    alt = globals().get("CARD_ALT") or {CARDS_V: (CARD_EMB, CARD_KEY)}
    out = []
    for t in texts:
        v = embed(normalise(t))
        out.append({k: [kk[i] for i in np.argsort(-(e @ v))[:5]] for k, (e, kk) in alt.items()})
    return {"top": out}


@app.get("/api/spoken_lines")
def spoken_lines():
    """Every sentence the agent can say, as it says it (male voice): the list a pre-rendered voice must cover."""
    out: set[str] = set()
    fixed = [GREETING, GREET_ASK, HUMAN_REPLY, "Is baare mein aur koi sawaal hai? Agar nahi, to main aapki details team ko bhej deta hoon."]
    for x in list(APPROVED) + [y for t in fixed + GLOBAL_LINES for y in sentences(t)]:
        out |= {_norm_line(x), _norm_line(male_voice(x))}
    return {"lines": sorted(x for x in out if x)}


@app.get("/api/debug_ask")
def debug_ask(text: str):
    """The closest KB example questions to a caller line, with their cases and similarity (threshold tuning)."""
    v = embed(normalise(text))
    sa = ASK_EMB @ v
    return {"top": [{"case": ASK_KEY[i], "sim": round(float(sa[i]), 3)} for i in np.argsort(-sa)[:6]]}


@app.get("/api/lines")
def lines(case: str):
    """A case's approved spoken lines exactly as the agent can say them, plus the KB-wide lines (for reviewers)."""
    return {"case": case, "title": (CASES.get(case) or {}).get("sub_category", ""),
            "lines": case_lines(case) if case in CASES else [], "global": GLOBAL_LINES}


@app.post("/api/approved")
async def approved(request: Request):
    """Which of the given texts the agent is allowed to speak (every sentence an approved line)."""
    texts = (await request.json()).get("texts", [])
    return {"approved": [is_approved(t) for t in texts]}


@app.post("/api/turn")
async def turn(request: Request, sid: str):
    from starlette.concurrency import run_in_threadpool
    if request.headers.get("content-type", "").startswith("application/json"):
        payload = ("text", str((await request.json()).get("text", "")).strip())
    else:
        payload = ("audio", await request.body())
    return await run_in_threadpool(_turn, sid, payload)


def _turn(sid: str, payload: tuple):
    s = SESS[sid]
    tm = {}
    if payload[0] == "text":
        caller = payload[1]
    else:
        t = time.time()
        x = wav_to_float(payload[1])
        caller = collapse_loops(transcribe(x)).strip()
        tm["asr"] = round(time.time() - t, 2)
        tm["audio_s"] = round(len(x) / 16000, 1)
    if not caller:
        return {"empty": True, "timings": tm}
    s["turns"].append(("Caller", caller))
    caller_all = " ".join(x for sp, x in s["turns"] if sp == "Caller")
    conv_all = " ".join(x for _, x in s["turns"])

    t = time.time()
    label_job = POOL.submit(gemini_labels, " ".join(conv_all.split()[-250:]))   # runs while the LLM thinks
    if REPLY_MODE == "kb":
        words = re.findall(r"[a-z']+", caller.lower())
        words_all = re.findall(r"[a-z']+", caller_all.lower())
        quick = HUMAN.search(caller) or (s.get("case") is None and (all(w in FILLER_WORDS for w in words_all) or len(words_all) <= 2))
        smart = None
        opener = (s.get("case") is None and len(words) <= 14 and VAGUE_OPENER.search(caller)
                  and len(PROBLEM_WORDS.findall(re.sub(r"\botr\b", "", caller, flags=re.I))) == 0)
        if opener:                                   # "OTR se related ek query thi": ask what the problem is
            smart, quick = GREET_ASK, True
        if THINK and not quick:
            try:
                smart = kb_llm_turn(s, caller)
            except Exception as e:  # noqa: BLE001 - the LLM is down or slow: the plain KB picker answers
                print(f"kb-llm turn failed: {e!r}", flush=True)
        if THINK and not quick and not smart and s.get("case"):   # the case's lines are all said: wrap up,
            smart = "Is baare mein aur koi sawaal hai? Agar nahi, to main aapki details team ko bhej deta hoon."
        s["last_source"] = "llm" if smart else ("rule" if quick else "similarity")   # never jump case
        reply = humanize(s, smart if smart else kb_turn(s, caller))
        tm["kb"] = round(time.time() - t, 2)
        case = CASES.get(s["case"]) if s["case"] else None
        score = s.get("case_score", 0.0)
        tm["llm"] = 0.0
    elif OUT_OF_SCOPE.search(caller):               # exams this helpline does not serve: the KB's own case
        cid, score = "GEN-OOS-001", 9.0
    else:
        cid, score = kb_case(caller)                 # a clear new problem in the latest sentence wins at once
        if not cid and s["case"] is None:
            cid, score = kb_case(caller_all)         # otherwise the whole problem so far, until a case is found
    if REPLY_MODE != "kb" and cid:                   # a vague sentence ("haan sir") finds no case: topic kept
        s["case"], s["case_score"] = cid, score
    if REPLY_MODE != "kb":
        case = CASES.get(s["case"]) if s["case"] else None
        tm["kb"] = round(time.time() - t, 2)

    t = time.time()
    if REPLY_MODE == "kb":
        pass                                         # answered above from the KB
    else:
        row = FIRST_ROW.get(s["case"]) if s["case"] else None
        if BASE_MODEL:   # an untuned model keeps memory far better with real chat turns than with a pasted transcript
            material = case_block(case, row) if case else NO_CASE_RULES
            if case:
                related = kb_related(caller, s["case"])
                if OTHER_STATE.search(caller) and s["case"] != "ELG-CAT-001":   # another state = the domicile rule
                    related = ["ELG-CAT-001"] + [r for r in related if r != "ELG-CAT-001"][:1]
                for rc in related:
                    material += f"\n\nRELATED KB CASE (use it if the caller's question is about this):\n" + \
                                case_block(CASES.get(rc), FIRST_ROW.get(rc))[:900]
            msgs = [{"role": "system", "content": SYSTEM + "\n\n" + material + "\n\n" + BASE_RULES}]
            for sp, x in s["turns"]:
                msgs.append({"role": "assistant" if sp == "Agent" else "user", "content": mask(x)})
        else:            # the fine-tuned model: exactly the prompt it was trained on
            msgs = messages(case, row, s["turns"], max_turns=40)
        if lang_of(caller) == "en":
            msgs[-1]["content"] += "\nThe caller is speaking English: reply in English."
        try:
            earlier = [x for sp, x in s["turns"][:-1] if sp == "Agent"]
            source = " ".join(m["content"] for m in msgs)
            reply = grounded_numbers(safe(llm(msgs)), source) or safe(llm(msgs))
            reply = grounded_numbers(reply, source) or FALLBACK
            if not case:
                reply = grounded_only(reply)
            fresh = no_repeat(reply, earlier)
            if not fresh:                              # everything was a repeat: ask once more, then fall back
                msgs[-1]["content"] += "\n(Do not repeat anything you already said. Answer what I just asked.)"
                reply = grounded_numbers(safe(llm(msgs)), source)
                reply = grounded_only(reply) if not case else reply
                fresh = no_repeat(reply, earlier) or (FALLBACK if not case else reply)
            reply = fresh
        except Exception as e:  # noqa: BLE001
            reply = f"(LLM not reachable: {type(e).__name__})"
    tm["llm"] = round(time.time() - t, 2)
    labels = label_job.result()
    labels.update({"kb_case": s["case"], "kb_case_name": (case or {}).get("sub_category", ""), "kb_score": score,
                   "language": "English" if lang_of(caller) == "en" else "Hindi / Hinglish"})
    s["labels"] = labels
    s["turns"].append(("Agent", reply))
    s["n"] += 1
    t = time.time()
    url = speak(sid, s["n"], reply)
    tm["voice"] = round(time.time() - t, 2)
    return {"caller": caller, "agent": reply, "audio": url, "labels": labels, "timings": tm,
            "source": s.get("last_source", "")}


VERDICT = {"type": "object", "properties": {
    "resolved": {"type": "string", "enum": ["Yes", "Partial", "No"]},
    "reason": {"type": "string"}}, "required": ["resolved", "reason"], "additionalProperties": False}


@app.post("/api/end")
def end(sid: str):
    s = SESS[sid]
    if not any(sp == "Caller" for sp, _ in s["turns"]):
        return JSONResponse({"verdict": {"resolved": "No", "reason": "The caller did not say anything."},
                             "labels": s["labels"] or {}, "turns": len(s["turns"]),
                             "duration_s": round(time.time() - s["t0"]), "timings": {}})
    conv = "\n".join(f"{sp}: {x}" for sp, x in s["turns"])
    t = time.time()
    msgs = [{"role": "system", "content": (
        "You review helpline calls for the UPESSC myOTR portal. Decide whether the caller's issue was resolved ON "
        "THIS CALL. Yes: the caller got a correct, complete answer or the problem was fixed. Partial: some help, "
        "or correctly escalated with details taken, but the caller still has to wait or act further. No: the "
        "caller's problem was not addressed or the call ended without help. Give a one-sentence reason in English.")},
        {"role": "user", "content": f"CALL:\n{conv}\n\nWas it resolved?"}]
    msgs[-1]["content"] += ' Answer as JSON: {"resolved": "Yes" | "Partial" | "No", "reason": "..."}'
    try:
        raw = llm(msgs, max_tokens=160, schema=VERDICT, judge=True)
        v = extract_json(raw) or {}
        word = re.search(r"(Yes|Partial|No)", str(v.get("resolved", "")) or raw, re.I)
        v = {"resolved": word[1].capitalize() if word else "?", "reason": str(v.get("reason") or raw)[:300]}
    except Exception as e:  # noqa: BLE001
        v = {"resolved": "?", "reason": f"LLM not reachable: {type(e).__name__}"}
    labels = gemini_labels(" ".join(x for _, x in s["turns"])) if len(s["turns"]) > 1 else (s["labels"] or {})
    out = {"verdict": v, "labels": {**(s["labels"] or {}), **labels}, "turns": len(s["turns"]),
           "duration_s": round(time.time() - s["t0"]), "timings": {"verdict": round(time.time() - t, 2)}}
    with (OUT / "sessions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"sid": sid, **out, "dialogue": s["turns"]}, ensure_ascii=False) + "\n")
    return JSONResponse(out)


if __name__ == "__main__":
    print("agent demo on http://127.0.0.1:8102", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("CALLAI_DEMO_PORT", "8102")), log_level="warning")
