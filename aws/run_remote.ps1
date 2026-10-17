# End-to-end transcription of the OTR corpus on a rented Windows GPU box, over RDP.
#
# Run this ON THE REMOTE MACHINE. It checks every prerequisite before spending money, copies the
# model and code across the RDP drive share, runs a smoke test, verifies the output is real, then
# transcribes the corpus and copies the results back to the laptop as it goes.
#
#   powershell -ExecutionPolicy Bypass -File C:\callai\run_remote.ps1
#
# Everything is resumable: rerun the same command and it skips calls already transcribed, so a
# disconnect, a spot reclaim or a reboot costs at most one round of 300 calls.

param(
  [string]$Laptop  = "\\tsclient\C\Users\yash.chaudhary\Desktop\callai",  # "" for standalone
  [string]$Work    = "C:\callai",                                        # fast local disk on this box
  [double]$MaxHours = 8.5,                                               # stop cleanly before the RDP window closes
  [int]$SmokeCalls = 20
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false   # PS 5.1: python warnings on stderr
                                                    # must not abort the run
$started = Get-Date
function Say($m) {
  $line = "{0}  {1}" -f (Get-Date -Format "HH:mm:ss"), $m
  Write-Host $line
  try { Add-Content -Path "$Work\progress.log" -Value $line -Encoding utf8 } catch {}
  if ($script:HaveShare) { try { Copy-Item "$Work\progress.log" "$Laptop\out\remote_progress.log" -Force -ErrorAction Stop } catch {} }
}

New-Item -ItemType Directory -Force -Path $Work | Out-Null
Say "=== start ==="

# ---------------------------------------------------------------- 1. prerequisites, before any spend
$script:HaveShare = ($Laptop -ne "") -and (Test-Path $Laptop)
if ($script:HaveShare) {
  Say "laptop share visible; progress and results copy back automatically"
} else {
  Say "standalone mode: no laptop share, results stay in $Work and must be copied off at the end"
}

$gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) 2>$null
if (-not $gpu) { Say "FATAL: no NVIDIA GPU visible (nvidia-smi failed). Wrong AMI or driver."; exit 1 }
Say "gpu: $gpu"

$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { $py = (Get-Command python3 -ErrorAction SilentlyContinue).Source }
if (-not $py) { Say "FATAL: no python on PATH. Install Python 3.10+ first."; exit 1 }
Say "python: $py"

# ---------------------------------------------------------------- 2. bring the code, data and model over
if ($script:HaveShare) {
  foreach ($f in @("aws\run_asr.py", "kaggle\otr_data\otr_recordings.csv")) {
    Copy-Item (Join-Path $Laptop $f) $Work -Force
  }
  if (-not (Test-Path "$Work\callai")) { Copy-Item (Join-Path $Laptop "callai") $Work -Recurse -Force }
}
foreach ($n in @("run_asr.py", "otr_recordings.csv", "callai")) {
  if (-not (Test-Path (Join-Path $Work $n))) {
    Say "FATAL: $n is missing from $Work. Put the bundle there first, or reconnect RDP with Drives enabled."
    exit 1
  }
}
Say "code and recordings list present"

if (-not (Test-Path "$Work\whisper_otr_ft\model.safetensors")) {
  if (-not $script:HaveShare) { Say "FATAL: no model at $Work\whisper_otr_ft and no laptop share to copy it from."; exit 1 }
  Say "copying the fine-tuned model (1.6 GB over RDP, several minutes)..."
  Copy-Item (Join-Path $Laptop "models\whisper_otr_ft") $Work -Recurse -Force
}
$mb = [math]::Round((Get-Item "$Work\whisper_otr_ft\model.safetensors").Length / 1MB)
if ($mb -lt 500) { Say "FATAL: model.safetensors is only $mb MB - the copy is incomplete."; exit 1 }
Say "model present ($mb MB)"

# ---------------------------------------------------------------- 3. dependencies
$freeGB = [math]::Round((Get-PSDrive -Name ($Work.Substring(0,1))).Free / 1GB, 1)
Say "free disk on $($Work.Substring(0,1)): $freeGB GB"
if ($freeGB -lt 4) { Say "FATAL: under 4 GB free; the model and one round of audio will not fit."; exit 1 }

# The Deep Learning AMI usually ships torch+CUDA already. Reinstalling it needs ~3 GB we may not
# have, so only install what is actually missing.
$cuda = & $py -c "import torch;print(torch.cuda.is_available())" 2>$null
if ($cuda -ne "True") {
  if ($freeGB -lt 8) { Say "FATAL: torch has no CUDA and there is not enough disk to install it ($freeGB GB)."; exit 1 }
  Say "installing torch with CUDA..."
  & $py -m pip install -q torch --index-url https://download.pytorch.org/whl/cu121 2>&1 | Out-Null
  $cuda = & $py -c "import torch;print(torch.cuda.is_available())" 2>$null
}
if ($cuda -ne "True") { Say "FATAL: torch still cannot see the GPU."; exit 1 }
Say "torch sees the GPU"
$need = & $py -c "import importlib.util;print(','.join(m for m in ['transformers','silero_vad','soundfile','scipy','pandas','requests'] if importlib.util.find_spec(m) is None))" 2>$null
if ($need) {
  Say "installing: $need"
  & $py -m pip install -q --upgrade pip 2>&1 | Out-Null
  & $py -m pip install -q "transformers==4.57.6" silero-vad soundfile scipy pandas requests 2>&1 | Out-Null
} else { Say "all python packages already present" }

# ---------------------------------------------------------------- 4. smoke test: prove it works and time it
$out = "$Work\ft_transcripts.jsonl"
$smoke = "$Work\smoke.jsonl"
Remove-Item $smoke -ErrorAction SilentlyContinue
Say "smoke test on $SmokeCalls calls..."
& $py "$Work\run_asr.py" --model "$Work\whisper_otr_ft" --recordings "$Work\otr_recordings.csv" `
    --src $Work --tmp "$Work\rec" --out $smoke --limit $SmokeCalls 2>&1 | ForEach-Object { Say $_ }

if (-not (Test-Path $smoke)) { Say "FATAL: the smoke test wrote nothing."; exit 1 }
$check = & $py -c @"
import json,sys
rows=[json.loads(l) for l in open(r'$smoke',encoding='utf-8') if l.strip()]
ok=[r for r in rows if (r.get('dialogue') or '').strip()]
w=sum(len((r.get('dialogue') or '').split()) for r in rows)
print(f'{len(rows)} {len(ok)} {w}')
"@
$n, $nonEmpty, $words = $check.Trim().Split(" ")
Say "smoke: $n calls, $nonEmpty with text, $words words"
if ([int]$nonEmpty -lt [math]::Floor($SmokeCalls * 0.6)) {
  Say "FATAL: most smoke-test calls came back empty. Stopping before spending money."
  exit 1
}
$rate = [double]$n / ((New-TimeSpan -Start $started -End (Get-Date)).TotalMinutes)
Say ("smoke passed; about {0:N1} calls/min including setup" -f $rate)

# ---------------------------------------------------------------- 5. the real run
$budget = $MaxHours - ((New-TimeSpan -Start $started -End (Get-Date)).TotalHours)
Say ("starting the full corpus with a {0:N1} h budget" -f $budget)
& $py "$Work\run_asr.py" --model "$Work\whisper_otr_ft" --recordings "$Work\otr_recordings.csv" `
    --src $Work --tmp "$Work\rec" --out $out --max-hours $budget 2>&1 | ForEach-Object {
      Say $_
      if ($script:HaveShare -and $_ -match "^round ") { try { Copy-Item $out "$Laptop\data\otr\asr_all_whisperft_tx.jsonl" -Force } catch {} }
    }

# ---------------------------------------------------------------- 6. hand the results back
if (Test-Path $out) {
  if ($script:HaveShare) { Copy-Item $out "$Laptop\data\otr\asr_all_whisperft_tx.jsonl" -Force }
  $summary = & $py -c @"
import json
rows=[json.loads(l) for l in open(r'$out',encoding='utf-8') if l.strip()]
ok=[r for r in rows if (r.get('dialogue') or '').strip()]
err=[r for r in rows if r.get('error')]
print(f"{len(rows)} calls, {len(ok)} with text, {len(err)} errors, {sum(len((r.get('dialogue') or '').split()) for r in rows)} words")
"@
  Say "RESULT: $summary"
  if ($script:HaveShare) { Say "copied to the laptop" } else { Say "RESULT FILE: $out  <- copy this back to the laptop" }
} else {
  Say "FATAL: no output file at the end."
  exit 1
}
Say ("=== done in {0:N1} h ===" -f (New-TimeSpan -Start $started -End (Get-Date)).TotalHours)
