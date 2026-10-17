#!/usr/bin/env bash
# Run once on a fresh g5.xlarge (Deep Learning OSS Nvidia Driver AMI, Ubuntu 22.04).
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -m pip install -q --upgrade pip
python3 -m pip install -q "transformers==4.57.6" silero-vad soundfile scipy pandas requests torch --extra-index-url https://download.pytorch.org/whl/cu121
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
echo "ready. next:  python3 run_asr.py --model ./whisper_otr_ft --recordings ./otr_recordings.csv --src . --limit 50"
