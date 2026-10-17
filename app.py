"""Upload a recording → transcript, segregation, and (OTR) the spoken answer.

    python app.py --product otr --share

Flat, one column, no dashboard — that comes later on top of results.csv.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import gradio as gr

from callai import Pipeline, PipelineConfig


def build_app(pipe: Pipeline) -> gr.Blocks:
    def handle(path):
        if not path:
            return "", "", "", None, ""
        row = pipe.run_one(path, out_dir=tempfile.mkdtemp())
        s = row["segregation"]
        head = (f"**{s['issue_name']} → {s['sub_issue_name']}**  ·  confidence {s['confidence']:.2f}"
                + ("  ·  ⚠ needs review" if s["needs_review"] else "")
                + f"\n\n{s['summary']}\n\n*Evidence:* {s['evidence']}"
                + (f"\n\n*Note:* {s['note']}" if s.get("note") else ""))
        meta = f"{row['duration_s']} s · {'stereo' if row['stereo'] else 'mono'} · {row['words']} words · ASR {row['asr_backend']} {row['asr_seconds']} s"
        resp = row.get("response") or {}
        audio = resp.get("audio_path")
        return row["dialogue"], head, meta, audio, resp.get("text", "") if pipe.cfg.answer else ""

    with gr.Blocks(title="callai") as demo:
        gr.Markdown(f"## callai · {pipe.cfg.product}\nUpload a call recording (wav/mp3). Stereo with one party per channel works best.")
        inp = gr.Audio(type="filepath", label="Recording")
        btn = gr.Button("Run", variant="primary")
        meta = gr.Markdown()
        with gr.Row():
            dlg = gr.Textbox(label="Transcript (A / B by channel, time-ordered)", lines=14)
            with gr.Column():
                seg = gr.Markdown(label="Segregation")
                ans = gr.Textbox(label="Answer (OTR)", lines=6, visible=pipe.cfg.answer)
                aud = gr.Audio(label="Spoken answer", visible=pipe.cfg.answer and pipe.tts is not None)
        btn.click(handle, inputs=inp, outputs=[dlg, seg, meta, aud, ans])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", default="connectview", help="folder name under products/")
    ap.add_argument("--asr", default="qwen", choices=["qwen", "route", "indic", "whisper"])
    ap.add_argument("--llm", default="llama", choices=["llama", "openai", "hf"])
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--tts-ref-audio")
    ap.add_argument("--tts-ref-text")
    a = ap.parse_args()
    cfg = PipelineConfig(product=a.product, asr=a.asr, llm=a.llm, tts=bool(a.tts_ref_audio) or None,
                         tts_ref_audio=a.tts_ref_audio, tts_ref_text=a.tts_ref_text)
    build_app(Pipeline(cfg)).launch(share=a.share)
