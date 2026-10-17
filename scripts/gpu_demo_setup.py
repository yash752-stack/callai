"""One-time setup of the live agent demo on the rented GPU box (run from C:\\GPU_DEMO).

Checks the GPU and the disk, installs the four packages the demo needs, downloads only the weights of the
embedding model (bge-m3, 2.3 GB - not its ONNX copies), and checks that the fine-tuned models are where the
demo expects them. Prints the one command that starts the demo.

    python scripts\\gpu_demo_setup.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASR = Path(r"C:\GPU_V3\out\whisper_otr_ft")
ADAPTER = Path(r"C:\GPU_REPLY\out\reply_lora")


def free_gb():
    return shutil.disk_usage("C:\\").free / 2**30


print(f"free disk: {free_gb():.1f} GB")
for z in ("GPU_V3.zip", "GPU_REPLY.zip", "GPU_REPLY_FIX.zip", "GPU_DEMO.zip"):      # our own copies, already unpacked
    p = Path.home() / "Desktop" / z
    if p.exists():
        p.unlink()
        print(f"  removed {p.name} (already unpacked)")
data = Path(r"C:\GPU_REPLY\reply_ft_data")
if data.exists() and ADAPTER.exists():
    shutil.rmtree(data, ignore_errors=True)
    print("  removed C:\\GPU_REPLY\\reply_ft_data (training is done)")
print(f"free disk now: {free_gb():.1f} GB (the embedding model needs 2.4 GB)")
if free_gb() < 2.6:
    sys.exit("NOT ENOUGH DISK: paste this output to Claude before going further")

print("installing fastapi, uvicorn, sentence-transformers, piper-tts ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fastapi", "uvicorn", "sentence-transformers",
                "piper-tts"], check=True)

import torch  # noqa: E402

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - the demo needs CUDA")
from huggingface_hub import snapshot_download  # noqa: E402

bge = snapshot_download("BAAI/bge-m3", allow_patterns=["*.json", "model.safetensors", "sentencepiece.bpe.model",
                                                       "1_Pooling/*"])
(ROOT / "bge_path.txt").write_text(bge, encoding="utf-8")
print("embedding model:", bge)
print("speech model    :", "OK" if (ASR / "model.safetensors").exists() else f"MISSING {ASR}")
print("reply adapter   :", "OK (fine-tuned)" if (ADAPTER / "adapter_config.json").exists()
      else f"MISSING {ADAPTER} - the demo will use the base model")
print(f"free disk: {free_gb():.1f} GB")
print("\nSetup done. Start the demo with:\n    C:\\GPU_DEMO\\start_demo.cmd")
