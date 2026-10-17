"""Unattended accuracy search: run a matrix of configurations, score each on the tuned set (A)
and the held-out set (B), append every result to out/experiments.csv.

    python scripts/experiments.py llm        # classifier configs on existing transcripts
    python scripts/experiments.py asr        # other speech models on the held-out audio (slow)
    python scripts/experiments.py ensemble   # majority vote across saved runs

Each config is skipped if its results.csv already exists, so the script can be re-run after an
interruption. The llama.cpp server is restarted per model.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "out"
RESULTS = OUT / "experiments.csv"
PY = sys.executable

SETS = {
    "A": ("data/transcripts/connectview.jsonl", "data/labels/connectview_gold.csv"),
    "B": ("out/heldout/transcripts.jsonl", "data/labels/connectview_heldout_adjudicated.csv"),
    "R": ("out/heldout_routed/transcripts.jsonl", "data/labels/connectview_heldout_adjudicated.csv"),  # non-Hindi calls re-transcribed in-language
    "O": ("data/otr/test100_transcripts.jsonl", "data/otr/test_labels_human100.csv", "otr"),  # OTR: human-adjudicated reference (100 of the 300)
    "H": ("data/otr/test_transcripts.jsonl", "data/otr/test_labels_human300.csv", "otr"),
    "Q": ("data/otr/asr_test_ft_rom.jsonl", "data/otr/test_labels_human300.csv", "otr"),  # same 300 calls, OUR ASR transcripts: the real audio->ASR->LLM number  # OTR: all 300 test calls, human labels (set keys are single letters: configs name sets by character)
}
MODELS = {
    "qwen4b": ("models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf", []),
    "qwen8b": ("models/Qwen3-8B-Q4_K_M.gguf", ["--reasoning-budget", "0"]),
    "gemma12b": ("models/gemma-3-12b-it-Q4_K_M.gguf", []),
    "qwen14b": ("models/Qwen3-14B-Q4_K_M.gguf", ["--reasoning-budget", "0"]),
    "otr_ft": ("models/otr-ft-Q4_K_M.gguf", []),  # Qwen3-4B fine-tuned on Kaggle (kaggle/build_ft_notebook.py)
}
# name -> (model key, resegregate extra args)
CONFIG_TIMEOUT_S = 5 * 3600  # a config that has not finished in 5 h is stuck (server stall): kill it and move on

LLM_CONFIGS = [  # (name, model key, extra args, sets)
    # deadline 13:00: lead with the questions still open, all on the 4B (14B + retrieval twice hit the 5 h cap)
    ("otr_qwen4b_ftctl", "qwen4b", ["--no-answer", "--mode", "ft", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen4b_knnhyb_ft_portalpool", "qwen4b", ["--no-answer", "--mode", "knn_hybrid", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "Q"),
    ("otr_qwen4b_knnhyb_rom_asrpool", "qwen4b", ["--no-answer", "--mode", "knn_hybrid", "--retrieval", "data/otr/asr_pool_rom.jsonl,data/otr/asr_pool_human_labels.csv,6"], "Q"),
    ("cv_qwen4b_knnhyb_pool270", "qwen4b", ["--mode", "knn_hybrid", "--retrieval", "data/transcripts/connectview_gold_plus_pool.jsonl,data/labels/connectview_gold_plus_pool.csv,6"], "B"),
    ("otr_qwen4b_knnhyb_k10", "qwen4b", ["--no-answer", "--mode", "knn_hybrid", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,10"], "H"),
    ("otr_qwen4b_knnhyb_hpool_v2", "qwen4b", ["--no-answer", "--mode", "knn_hybrid", "--votes", "3", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen4b_knnhyb_asr_portalpool", "qwen4b", ["--no-answer", "--mode", "knn_hybrid", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "Q"),
    ("otr_qwen14b_knnhyb_hpool", "qwen14b", ["--no-answer", "--mode", "knn_hybrid", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen14b_knnhyb_k10", "qwen14b", ["--no-answer", "--mode", "knn_hybrid", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,10"], "H"),
    ("otr_ft4b", "otr_ft", ["--no-answer", "--mode", "ft"], "H"),
    ("otr_qwen4b_retr_hpool6_asr", "qwen4b", ["--no-answer", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "Q"),
    ("otr_ft4b_knnhyb", "otr_ft", ["--no-answer", "--mode", "ft", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen4b_retr_hpool6", "qwen4b", ["--no-answer", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen4b_reason_tax2", "qwen4b", ["--no-answer"], "H"),
    ("otr_qwen4b_knnhyb_hpool", "qwen4b", ["--no-answer", "--mode", "knn_hybrid", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen14b_retr_hpool6", "qwen14b", ["--no-answer", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen14b_reason_tax2", "qwen14b", ["--no-answer"], "H"),
    ("otr_qwen14b_two_stage_hpool", "qwen14b", ["--no-answer", "--mode", "two_stage", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("otr_qwen14b_rerank_hpool6", "qwen14b", ["--no-answer", "--mode", "rerank", "--retrieval", "data/otr/pool_transcripts.jsonl,data/otr/pool_human_labels.csv,6"], "H"),
    ("qwen4b_reason", "qwen4b", [], "AB"),
    ("qwen4b_fewshot", "qwen4b", ["--examples", "products/connectview/examples.yaml"], "AB"),
    ("gemma12b_reason", "gemma12b", [], "A"),
    ("qwen8b_reason", "qwen8b", [], "B"),
    ("qwen4b_single", "qwen4b", ["--mode", "single"], "B"),
    ("qwen4b_votes3", "qwen4b", ["--votes", "3"], "B"),
    ("qwen14b_reason", "qwen14b", [], "AB"),
    ("qwen14b_reason_r2", "qwen14b", [], "B"),
    ("qwen14b_fewshot", "qwen14b", ["--examples", "products/connectview/examples.yaml"], "B"),
    ("qwen4b_reason_r2", "qwen4b", [], "B"),
    ("qwen4b_retrieval6", "qwen4b", ["--retrieval", "data/transcripts/connectview.jsonl,data/labels/connectview_gold.csv,6"], "B"),
    ("qwen14b_retrieval6", "qwen14b", ["--retrieval", "data/transcripts/connectview.jsonl,data/labels/connectview_gold.csv,6"], "B"),
    ("qwen4b_rerank", "qwen4b", ["--mode", "rerank"], "B"),
    ("qwen14b_rerank", "qwen14b", ["--mode", "rerank"], "B"),
    ("qwen14b_rerank_fewshot", "qwen14b", ["--mode", "rerank", "--examples", "products/connectview/examples.yaml"], "B"),
    ("qwen14b_rerank_retrieval6", "qwen14b", ["--mode", "rerank", "--retrieval", "data/transcripts/connectview.jsonl,data/labels/connectview_gold.csv,6"], "B"),
    ("qwen4b_knn_hybrid", "qwen4b", ["--mode", "knn_hybrid", "--retrieval", "data/transcripts/connectview.jsonl,data/labels/connectview_gold.csv,6"], "B"),
    ("qwen14b_knn_hybrid", "qwen14b", ["--mode", "knn_hybrid", "--retrieval", "data/transcripts/connectview.jsonl,data/labels/connectview_gold.csv,6"], "B"),
    ("qwen14b_reason_v2", "qwen14b", [], "B"),
    ("qwen14b_retrieval6_v2", "qwen14b", ["--retrieval", "data/transcripts/connectview.jsonl,data/labels/connectview_gold.csv,6"], "B"),
    ("qwen4b_reason_v2", "qwen4b", [], "B"),
    ("qwen4b_rerank_v2", "qwen4b", ["--mode", "rerank"], "B"),
    ("qwen14b_rerank_v2", "qwen14b", ["--mode", "rerank"], "B"),
    ("qwen14b_rerank_fewshot_v2", "qwen14b", ["--mode", "rerank", "--examples", "products/connectview/examples.yaml"], "B"),
    ("otr_qwen4b_reason", "qwen4b", ["--no-answer"], "O"),
    ("otr_qwen14b_reason", "qwen14b", ["--no-answer"], "O"),
]
# name -> (asr backend, asr kwargs)
ASR_CONFIGS = [
    ("asr_qwen06b", "qwen", {"model": "Qwen/Qwen3-ASR-0.6B"}),
    ("asr_qwen17b_auto", "qwen", {"language": None}),
    ("asr_hinglish_swift", "whisper", {"model": str(ROOT / "models/hinglish-swift-ct2"), "language": "hi"}),
    ("asr_whisper_turbo", "whisper", {}),
    ("asr_qwen17b_ctx", "qwen", {"context": (ROOT / "products/connectview/asr_context.txt").read_text(encoding="utf-8").strip()}),
    ("asr_whisper_hindi_v2", "whisper", {"model": str(ROOT / "models/whisper-hindi-large-v2-ct2"), "language": "hi"}),
]


# ----------------------------------------------------------------------------- server
def server_model() -> str | None:
    try:
        return httpx.get("http://127.0.0.1:8080/props", timeout=3).json().get("model_path")
    except Exception:
        return None


def ensure_server(key: str) -> None:
    path, extra = MODELS[key]
    cur = server_model() or ""
    if Path(path).name in cur:
        return
    log(f"switching server to {key}")
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
    time.sleep(3)
    cmd = [str(ROOT / "bin/llama-server.exe"), "-m", str(ROOT / path), "--host", "127.0.0.1", "--port", "8080",
           "-c", "32768", "-ngl", "99", "--jinja", "--cache-reuse", "256", "-np", "2", "-t", "12", "--temp", "0"] + extra
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(120):
        time.sleep(3)
        try:
            if httpx.get("http://127.0.0.1:8080/health", timeout=3).json().get("status") == "ok":
                log(f"server up: {key}")
                return
        except Exception:
            pass
    raise RuntimeError(f"server for {key} did not come up")


# ----------------------------------------------------------------------------- scoring
def score(results_csv: str, gold: str) -> dict:
    cmd = [PY, str(ROOT / "scripts/eval.py"), results_csv, gold]
    if "otr" in gold:  # OTR is scored at resolution-group level too
        cmd += ["--groups", str(ROOT / "products/otr/groups.yaml")]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"confident gold only\s+issue acc ([\d.]+)\s+sub-issue acc ([\d.]+)\s+sub-issue acc incl\. secondary ([\d.]+)(?:\s+group acc ([\d.]+))?\s+\(n=(\d+)\)", p.stdout)
    m2 = re.search(r"all gold\s+issue acc ([\d.]+)\s+sub-issue acc ([\d.]+)\s+sub-issue acc incl\. secondary ([\d.]+)", p.stdout)
    if not m:
        return {"error": p.stdout[-300:] + p.stderr[-300:]}
    return {"cat": float(m.group(1)), "sub": float(m.group(2)), "sub_alt": float(m.group(3)), "n": int(m.group(5)),
            "group": float(m.group(4)) if m.group(4) else None,
            "all_cat": float(m2.group(1)), "all_sub": float(m2.group(2)), "all_sub_alt": float(m2.group(3))}


def record(name: str, set_name: str, out_dir: Path, gold: str, seconds: float | None) -> None:
    s = score(str(out_dir / "results.csv"), gold)
    row = {"config": name, "set": set_name, "out": str(out_dir.relative_to(ROOT)), "seconds": seconds,
           "when": time.strftime("%Y-%m-%d %H:%M"), **s}
    new = not RESULTS.exists()
    with RESULTS.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "set", "cat", "sub", "sub_alt", "n", "all_cat", "all_sub",
                                          "all_sub_alt", "seconds", "out", "when", "error", "group"])
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in w.fieldnames})
    log(f"{name} [{set_name}]  cat {s.get('cat')}  sub {s.get('sub')}  sub_alt {s.get('sub_alt')}"
        + (f"  group {s.get('group')}" if s.get("group") is not None else "") + f"  ({seconds}s)")


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M')} {msg}"
    print(line, flush=True)
    with (OUT / "experiments.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ----------------------------------------------------------------------------- phases
def psutil_procs(name: str):
    import psutil

    return [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower().startswith(name)]


def phase_llm(transcripts_override: dict[str, str] | None = None) -> None:
    for name, key, extra, sets in LLM_CONFIGS:
        if not Path(MODELS[key][0]).exists():
            log(f"skip {name}: model file missing")
            continue
        for set_name, entry in SETS.items():
            if set_name not in sets:
                continue
            transcripts, gold = entry[0], entry[1]
            product = entry[2] if len(entry) > 2 else "connectview"
            if transcripts_override and set_name in transcripts_override:
                transcripts = transcripts_override[set_name]
            out_dir = OUT / f"exp_{name}_{set_name}"
            if (out_dir / "results.csv").exists():
                continue
            ensure_server(key)
            t0 = time.time()
            try:
                subprocess.run([PY, str(ROOT / "scripts/resegregate.py"), transcripts, "--product", product,
                            "--out", str(out_dir)] + extra, check=False, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, cwd=ROOT, timeout=CONFIG_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                log(f"{name} [{set_name}] killed after {CONFIG_TIMEOUT_S // 3600} h (stuck); restarting the server")
                for p in psutil_procs("llama-server"):
                    p.kill()
            record(name, set_name, out_dir, gold, round(time.time() - t0))


def phase_asr() -> None:
    """Re-transcribe the held-out audio with other speech models, then classify with the
    default 4B reason config. Hours per model on this CPU."""
    from callai import Pipeline, PipelineConfig

    ensure_server("qwen4b")
    for name, backend, kw in ASR_CONFIGS:
        out_dir = OUT / f"exp_{name}_B"
        if (out_dir / "results.csv").exists():
            continue
        if backend == "whisper" and "model" in kw and not Path(kw["model"]).exists():
            log(f"skip {name}: model folder missing")
            continue
        t0 = time.time()
        log(f"transcribing held-out audio with {name}")
        try:
            pipe = Pipeline(PipelineConfig(product="connectview", asr=backend, asr_kwargs=kw))
            paths = sorted((ROOT / "data/recordings_heldout").glob("*.wav"))
            pipe.run_many(paths, out_dir=out_dir, free_asr=True)
        except Exception as e:
            log(f"{name} failed: {e}")
            continue
        record(name, "B", out_dir, SETS["B"][1], round(time.time() - t0))


def phase_ensemble() -> None:
    """Majority vote of the sub_issue across the saved runs of the three strongest configs."""
    import pandas as pd

    for set_name, entry in SETS.items():
        gold = entry[1]
        if set_name not in ("A", "B"):
            continue
        runs = [OUT / f"exp_{n}_{set_name}" / "results.csv" for n in ("qwen4b_reason", "gemma12b_reason", "qwen14b_reason")]
        runs = [r for r in runs if r.exists()]
        if len(runs) < 3:
            log(f"ensemble [{set_name}]: only {len(runs)} runs available, skipping")
            continue
        dfs = [pd.read_csv(r, dtype=str).fillna("").set_index("file") for r in runs]
        base = dfs[0].copy()
        for f in base.index:
            labels = [(d.loc[f, "issue"], d.loc[f, "sub_issue"]) for d in dfs if f in d.index]
            top = max(set(labels), key=labels.count)
            base.loc[f, ["issue", "sub_issue"]] = top
        out_dir = OUT / f"exp_ensemble3_{set_name}"
        out_dir.mkdir(exist_ok=True)
        base.reset_index().to_csv(out_dir / "results.csv", index=False, encoding="utf-8")
        record("ensemble3_reason", set_name, out_dir, gold, None)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    phase = sys.argv[1] if len(sys.argv) > 1 else "llm"
    if phase == "llm":
        phase_llm()
    elif phase == "asr":
        phase_asr()
    elif phase == "ensemble":
        phase_ensemble()
    elif phase == "all":
        phase_llm()
        phase_ensemble()
        phase_asr()
    log(f"phase {phase} done")
