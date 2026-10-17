# Call AI on the GPU box - CHEAPEST path, one command: setup (if needed) -> transcripts already made are restored from
# Google Drive -> only the remaining calls transcribed (fine-tuned Whisper, faster prep) while their categories are
# computed on the GPU (bge-m3 + Gemini-labelled similar-calls vote, no LLM) -> results to Google Drive every 2 min ->
# ntfy message at the end. Resumable: run it again after any stop.
#   powershell -ExecutionPolicy Bypass -File D:\otr\run_fast.ps1
# Needs: rclone remote "yashdrive" (already configured on this box; the config lives on C: and survives a stop).
param([double]$UsdPerHour = 1.3, [string]$Drive = "yashdrive:CallAI_results",
      [string]$Ntfy = $env:CALLAI_NTFY_URL)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$R = $PSScriptRoot
$W = "$R\work"; $O = "$R\out"
New-Item -ItemType Directory -Force "$R\logs", $W, $O, "$R\tmp" | Out-Null
$runlog = "$R\logs\run_fast.log"
$env:TEMP = "$R\tmp"; $env:TMP = "$R\tmp"; $env:PIP_CACHE_DIR = "$R\pipcache"   # C: is full on this box
$env:HF_HOME = "$R\hf"; $env:PYTHONIOENCODING = "utf-8"

function Log([string]$m) { $l = "{0} {1}" -f (Get-Date -Format "HH:mm:ss"), $m; try { Add-Content -Path $runlog -Value $l -ErrorAction Stop } catch {}; Write-Host $l }   # a log write must never stop the run
function Stage([string]$s) { Set-Content -Path "$R\STAGE.txt" -Value $s; Log "STAGE = $s" }
function Check([string]$what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }
function Fetch([string]$url, [string]$dst) { & curl.exe -L --fail --retry 3 -s -o $dst $url; Check "download $url" }
function StopMine {
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -like "*$R\*" -and $_.Name -eq "python.exe" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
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
function Rcl([string[]]$a) {        # rclone prints notices on stderr: never let that stop the script
    $ErrorActionPreference = "Continue"; & rclone @a 2>&1 | Out-Null; return $LASTEXITCODE
}
function Upload([string]$why) {      # snapshots -> Google Drive (never fatal): transcripts, results, logs
    try {
        $snap = "$R\upload"            # copies first: Drive never gets a file that is being written
        New-Item -ItemType Directory -Force "$snap\partial", "$snap\logs" | Out-Null
        if (Test-Path "$W\whisper.jsonl") { Copy-Item "$W\whisper.jsonl" "$snap\partial\whisper.jsonl" -Force }
        Copy-Item "$R\logs\*" "$snap\logs" -Force -ErrorAction SilentlyContinue
        foreach ($f in "otr_results.csv", "otr_results.xlsx") { if (Test-Path "$O\$f") { Copy-Item "$O\$f" "$snap\$f" -Force } }
        $c = Rcl @("copy", $snap, $Drive)
        if ($c) { throw "rclone exit $c" }
        Log "uploaded to Google Drive ($why)"
    } catch { Log "upload failed ($why): $_" }
}

$t0 = Get-Date
$failed = $false
$msg = ""
try {
    Stage "setup"
    # ---- Python env (kept on D:) ----
    $script:vpy = "$R\venv\Scripts\python.exe"
    if (-not (Test-Path $vpy)) {
        $py = Find-Python
        if (-not $py) {
            Log "installing a private Python 3.12 into $R\py"
            Fetch "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" "$R\py-setup.exe"
            Start-Process "$R\py-setup.exe" -Wait -ArgumentList "/quiet InstallAllUsers=0 TargetDir=`"$R\py`" Include_launcher=0 PrependPath=0 Shortcuts=0 Include_test=0 Include_doc=0 AssociateFiles=0"
            $py = "$R\py\python.exe"
        }
        & $py -m venv "$R\venv"; Check "venv"
    }
    $have = $false
    try { $ErrorActionPreference = "Continue"; & $vpy -c "import torch, transformers, sentence_transformers, silero_vad, httpx" 2>&1 | Out-Null; $have = ($LASTEXITCODE -eq 0) } finally { $ErrorActionPreference = "Stop" }
    if (-not $have) {
        Log "installing torch (CUDA 12.6) + libraries"
        & $vpy -m pip install -q --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu126; Check "pip torch"
        & $vpy -m pip install -q --disable-pip-version-check "transformers==4.57.6" "sentence-transformers==3.4.1" "silero-vad==6.2.3" `
            "huggingface-hub>=0.34,<1.0" "httpx==0.28.1" scipy soundfile pandas pyyaml openpyxl; Check "pip libraries"
    }
    & $vpy -c "import torch; assert torch.cuda.is_available(), 'torch sees no CUDA GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"; Check "torch CUDA"
    & $vpy -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', device='cpu')"; Check "bge-m3"
    # ---- our fine-tuned Whisper: from Google Drive when the small bundle came without it ----
    if (-not (Test-Path "$R\models\whisper_otr_ft\model.safetensors")) {
        Log "fine-tuned Whisper from Google Drive (CallAI_bundle/models/whisper_otr_ft)"
        Rcl @("copy", "yashdrive:CallAI_bundle/models/whisper_otr_ft", "$R\models\whisper_otr_ft") | Out-Null
        if (-not (Test-Path "$R\models\whisper_otr_ft\model.safetensors")) { throw "fine-tuned Whisper not found on Google Drive: paste the full bundle instead" }
    }
    # ---- transcripts made earlier: restore from Drive so they are not done twice ----
    if (-not (Test-Path "$W\whisper.jsonl")) {
        Rcl @("copy", "$Drive/partial/whisper.jsonl", $W) | Out-Null
        if (Test-Path "$W\whisper.jsonl") { Log ("restored {0} earlier transcripts from Google Drive" -f @(Get-Content "$W\whisper.jsonl").Count) }
    }
    Remove-Item "$W\whisper.done", "$W\download.done" -ErrorAction SilentlyContinue
    Log ("setup done in {0:N0} min" -f ((Get-Date) - $t0).TotalMinutes)
    Upload "setup done"

    # ---- GPU: remaining transcription + categories (no LLM) ----
    Stage "whisper"
    $dl = Py @("`"$R\box\download.py`"", "`"$R\calls.csv`"", "`"$R\rec`"", "0", "`"$W`"") "download"
    $trArgs = @("`"$R\box\transcribe.py`"", "--calls", "`"$R\calls.csv`"", "--rec", "`"$R\rec`"", "--model", "`"$R\models\whisper_otr_ft`"", "--work", "`"$W`"")
    $knArgs = @("`"$R\box\knn_categorize.py`"", "--work", "`"$W`"", "--out", "`"$O`"", "--calls", "`"$R\calls.csv`"")
    $tr = Py $trArgs "transcribe"
    $kn = Py $knArgs "knn"
    $trTries, $knTries, $wDone, $last = 1, 1, $false, (Get-Date)
    while ($true) {
        Start-Sleep -Seconds 60
        $gpu = try { (& nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) -join " " } catch { "?" }
        $tl = Get-Content "$R\logs\transcribe.log" -Tail 1 -ErrorAction SilentlyContinue
        $kl = Get-Content "$R\logs\knn.log" -Tail 1 -ErrorAction SilentlyContinue
        Log ("{0} | {1} | GPU {2} | {3:N0} min" -f $tl, $kl, $gpu, ((Get-Date) - $t0).TotalMinutes)
        if (((Get-Date) - $last).TotalMinutes -ge 2) { Upload "every 2 min"; $last = Get-Date }
        if (-not $wDone -and $tr.HasExited) {
            if (Test-Path "$W\whisper.done") { $wDone = $true; Stage "llm"; Upload "transcription finished"; $last = Get-Date }
            elseif ($trTries -lt 3) { $trTries++; Log "transcribe exited early: restarting (logs\transcribe.err)"; $tr = Py $trArgs "transcribe" }
            else { throw "transcribe failed 3 times (logs\transcribe.err)" }
        }
        if ($kn.HasExited) {
            if ($wDone -and (Test-Path "$O\otr_results.csv")) { break }
            elseif ($knTries -lt 3) { $knTries++; Log "categories exited early: restarting (logs\knn.err)"; $kn = Py $knArgs "knn" }
            else { throw "categories failed 3 times (logs\knn.err)" }
        }
    }
    Upload "final"
    $mins = ((Get-Date) - $t0).TotalMinutes
    $sum = Get-Content "$R\logs\knn.log" -Tail 1
    Log ("FINISHED in {0:N0} min (~USD {1:N2} at {2}/h): {3}" -f $mins, ($mins / 60 * $UsdPerHour), $UsdPerHour, $sum)
    $msg = "Call AI DONE - results in Google Drive folder CallAI_results (otr_results.csv/.xlsx). Safe to stop the RDP box."
} catch {
    $failed = $true
    Log "FAILED: $_"
    Set-Content -Path "$R\FAILED.txt" -Value "$(Get-Date) $_"
    Upload "after failure"
    $msg = "Call AI FAILED - see D:\otr\logs\run_fast.log on the box. Partial transcripts are in Google Drive. Do NOT stop the box yet."
} finally {
    StopMine
    if (-not $failed) {
        Remove-Item "$R\rec" -Recurse -Force -ErrorAction SilentlyContinue
        Stage "done"
        Set-Content -Path "$R\DONE.txt" -Value "Call AI finished $(Get-Date); GPU free"
    }
    if ($msg -and $Ntfy) { try { Invoke-RestMethod -Method Post -Uri $Ntfy -Body $msg | Out-Null; Log "ntfy sent" } catch { Log "ntfy failed: $_" } }
    Log "processes stopped; GPU released"
}
