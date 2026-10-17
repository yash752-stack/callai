# Call AI (OTR helpline) on the GPU box, one command: download the recordings -> transcribe with our fine-tuned
# Whisper -> categorize with Qwen3-4B (category + sub-category). Transcription and categorization overlap on the GPU.
#   powershell -ExecutionPolicy Bypass -File C:\otr\run_all.ps1 -Limit 20   smoke test first (setup + 20 calls)
#   powershell -ExecutionPolicy Bypass -File C:\otr\run_all.ps1             full run; resumable: just run it again
# Result: C:\otr\out\otr_results.csv (+ .xlsx). Logs: C:\otr\logs. Everything stays inside C:\otr (own Python venv).
# Signals for the classroom-ai job on the same box: C:\otr\STAGE.txt = setup | whisper | llm | done ; C:\otr\DONE.txt.
param([int]$Limit = 0, [int]$Slots = 8, [switch]$KeepAudio, [double]$UsdPerHour = 1.2,
      [string]$Retrieval = "data/otr/pool_transcripts.jsonl,data/otr/pool_labels.csv,6")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$R = $PSScriptRoot
$smoke = $Limit -gt 0
$W = if ($smoke) { "$R\work_smoke" } else { "$R\work" }
$O = if ($smoke) { "$R\out_smoke" } else { "$R\out" }
New-Item -ItemType Directory -Force "$R\logs", $W, $O, "$R\models" | Out-Null
$runlog = "$R\logs\run.log"
$env:HF_HOME = "$R\hf"
$env:PYTHONIOENCODING = "utf-8"
$env:CALLAI_LLM_PARALLEL = "$Slots"
$env:OTR_RETRIEVAL = $Retrieval

function Log([string]$m) { $l = "{0} {1}" -f (Get-Date -Format "HH:mm:ss"), $m; Add-Content -Path $runlog -Value $l; Write-Host $l }
function Stage([string]$s) { if ($smoke) { $s = "setup" }; Set-Content -Path "$R\STAGE.txt" -Value $s; Log "STAGE = $s" }
function Check([string]$what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
function Fetch([string]$url, [string]$dst) {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) { & curl.exe -L --fail --retry 3 -s -o $dst $url; Check "download $url" }
    else { Invoke-WebRequest $url -OutFile $dst -UseBasicParsing }
}
function StopMine {   # only processes started from C:\otr: python (our venv) and llama-server
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -like "*$R\*" -and
        ($_.Name -eq "python.exe" -or $_.Name -eq "llama-server.exe") } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
function Up([string]$u) { try { (Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } catch { $false } }
function Py([string[]]$a, [string]$name) {
    Start-Process $script:vpy -ArgumentList $a -WindowStyle Hidden -PassThru -WorkingDirectory $R `
        -RedirectStandardOutput "$R\logs\$name.log" -RedirectStandardError "$R\logs\$name.err"
}
function Find-Python {
    $c = @()
    if (Test-Path "$R\py\python.exe") { $c += "$R\py\python.exe" }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in "3.12", "3.11", "3.10") { try { $p = & py "-$v" -c "import sys;print(sys.executable)" 2>$null; if ($p) { $c += "$p".Trim() } } catch {} }
    }
    $g = Get-Command python -ErrorAction SilentlyContinue
    if ($g -and $g.Source -notlike "*WindowsApps*") { $c += $g.Source }
    foreach ($p in $c) { try { $v = & $p -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null; if ("$v".Trim() -in @("3.10", "3.11", "3.12")) { return $p } } catch {} }
    return $null
}

$t0 = Get-Date
$failed = $false
try {
    Stage "setup"
    try { Log ("GPU: " + ((& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader) -join " | ")) } catch { Log "nvidia-smi not found" }
    # ---- Python + venv (C:\otr only; the machine's own Python and PATH are not touched) ----
    $py = Find-Python
    if (-not $py) {
        Log "no Python 3.10-3.12: installing a private Python 3.12 into $R\py (PATH untouched)"
        Fetch "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" "$R\py-setup.exe"
        Start-Process "$R\py-setup.exe" -Wait -ArgumentList "/quiet InstallAllUsers=0 TargetDir=`"$R\py`" Include_launcher=0 PrependPath=0 Shortcuts=0 Include_test=0 Include_doc=0 AssociateFiles=0"
        $py = "$R\py\python.exe"
    }
    Log "python: $py"
    $script:vpy = "$R\venv\Scripts\python.exe"
    if (-not (Test-Path $vpy)) { & $py -m venv "$R\venv"; Check "venv" }
    & $vpy -m pip install -q --disable-pip-version-check "httpx==0.28.1"; Check "pip httpx"
    # ---- recordings: download in the background while the rest installs ----
    $dl = Py @("`"$R\box\download.py`"", "`"$R\calls.csv`"", "`"$R\rec`"", "$Limit", "`"$W`"") "download"
    Log "downloading recordings in the background (logs\download.log)"
    # ---- libraries ----
    Log "installing torch (CUDA 12.6) + libraries"
    & $vpy -m pip install -q --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu126; Check "pip torch"
    & $vpy -m pip install -q --disable-pip-version-check "transformers==4.57.6" "sentence-transformers==3.4.1" "silero-vad==6.2.3" `
        "huggingface-hub>=0.34,<1.0" scipy soundfile pandas pyyaml openpyxl; Check "pip libraries"
    & $vpy -c "import torch; assert torch.cuda.is_available(), 'torch sees no CUDA GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"; Check "torch CUDA"
    # ---- llama.cpp (CUDA) and the Qwen3-4B file (identical to the laptop's, checked by sha256) ----
    $ls = Get-ChildItem "$R\llama" -Recurse -Filter llama-server.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $ls) {
        Log "llama.cpp b11064 (CUDA 12.4)"
        Fetch "https://github.com/ggml-org/llama.cpp/releases/download/b11064/llama-b11064-bin-win-cuda-12.4-x64.zip" "$R\llama.zip"
        Fetch "https://github.com/ggml-org/llama.cpp/releases/download/b11064/cudart-llama-bin-win-cuda-12.4-x64.zip" "$R\cudart.zip"
        Expand-Archive "$R\llama.zip" "$R\llama" -Force
        Expand-Archive "$R\cudart.zip" "$R\llama\cudart" -Force
        $ls = Get-ChildItem "$R\llama" -Recurse -Filter llama-server.exe | Select-Object -First 1
        Get-ChildItem "$R\llama\cudart" -Recurse -Filter *.dll | Copy-Item -Destination $ls.DirectoryName -Force
    }
    $gguf = "$R\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    if (-not (Test-Path $gguf)) {
        Log "Qwen3-4B Q4_K_M from Hugging Face"
        Fetch "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" "$gguf.part"
        $h = (Get-FileHash "$gguf.part" -Algorithm SHA256).Hash.ToLower()
        if ($h -ne "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597") { throw "Qwen file sha256 mismatch: $h" }
        Move-Item "$gguf.part" $gguf -Force
    }
    Log "bge-m3 (retrieval embeddings) from Hugging Face"
    & $vpy -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', device='cpu')"; Check "bge-m3"
    Log ("setup done in {0:N0} min" -f ((Get-Date) - $t0).TotalMinutes)

    # ---- GPU work: llama-server + transcription + categorization, overlapped ----
    Stage "whisper"
    $ctx = 16384 * $Slots
    $llama = Start-Process $ls.FullName -WindowStyle Hidden -PassThru -RedirectStandardOutput "$R\logs\llama.log" -RedirectStandardError "$R\logs\llama.err" `
        -ArgumentList "-m `"$gguf`" --host 127.0.0.1 --port 8080 -c $ctx -np $Slots -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --jinja --temp 0 -t 2 --cache-ram 0"
    for ($i = 0; $i -lt 60 -and -not (Up "http://127.0.0.1:8080/health"); $i++) { Start-Sleep -Seconds 5 }
    if (-not (Up "http://127.0.0.1:8080/health")) { throw "llama-server did not start (logs\llama.err)" }
    Log "llama-server up: $Slots slots x 16k, KV q8_0"
    $trArgs = @("`"$R\box\transcribe.py`"", "--calls", "`"$R\calls.csv`"", "--rec", "`"$R\rec`"", "--model", "`"$R\models\whisper_otr_ft`"", "--work", "`"$W`"", "--limit", "$Limit")
    $caArgs = @("`"$R\box\categorize.py`"", "--work", "`"$W`"", "--out", "`"$O`"", "--calls", "`"$R\calls.csv`"", "--limit", "$Limit")
    if ($smoke) { $caArgs += @("--chunk", "10") }
    $tr = Py $trArgs "transcribe"
    $ca = Py $caArgs "categorize"
    $trTries, $caTries, $wDone = 1, 1, $false
    while ($true) {
        Start-Sleep -Seconds 60
        $gpu = try { (& nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) -join " " } catch { "?" }
        $nRec = @(Get-ChildItem "$R\rec" -Filter *.wav -ErrorAction SilentlyContinue).Count
        $tl = Get-Content "$R\logs\transcribe.log" -Tail 1 -ErrorAction SilentlyContinue
        $cl = Get-Content "$R\logs\categorize.log" -ErrorAction SilentlyContinue | Where-Object { $_ -like "[llm]*" } | Select-Object -Last 1
        Log ("rec {0} | {1} | {2} | GPU {3} | {4:N0} min" -f $nRec, $tl, $cl, $gpu, ((Get-Date) - $t0).TotalMinutes)
        if (-not $wDone -and $tr.HasExited) {
            if (Test-Path "$W\whisper.done") { $wDone = $true; Stage "llm" }
            elseif ($trTries -lt 3) { $trTries++; Log "transcribe exited early: restarting (logs\transcribe.err)"; $tr = Py $trArgs "transcribe" }
            else { throw "transcribe failed 3 times (logs\transcribe.err)" }
        }
        if ($ca.HasExited) {
            if (Test-Path "$O\otr_results.csv") { break }
            elseif ($caTries -lt 3) { $caTries++; Log "categorize exited early: restarting (logs\categorize.err)"; $ca = Py $caArgs "categorize" }
            else { throw "categorize failed 3 times (logs\categorize.err)" }
        }
    }
    $mins = ((Get-Date) - $t0).TotalMinutes
    Log ("FINISHED in {0:N0} min (~USD {1:N2} at {2}/h): {3}" -f $mins, ($mins / 60 * $UsdPerHour), $UsdPerHour, (Get-Content "$R\logs\categorize.log" -Tail 1))
    Log "result: $O\otr_results.csv"
} catch {
    $failed = $true
    Log "FAILED: $_"
    Set-Content -Path "$R\FAILED.txt" -Value "$(Get-Date) $_"
} finally {
    StopMine
    if (-not $smoke -and -not $failed) {
        if (-not $KeepAudio) { Remove-Item "$R\rec" -Recurse -Force -ErrorAction SilentlyContinue; Log "recordings deleted (callers' personal data)" }
        Stage "done"
        Set-Content -Path "$R\DONE.txt" -Value "Call AI finished $(Get-Date); GPU free"
    }
    Log "processes stopped; GPU released"
}
