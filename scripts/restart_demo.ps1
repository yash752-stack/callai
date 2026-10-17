# Restart only the demo (new code) and keep the same public link: the Cloudflare tunnel keeps running and the
# key is read back from DEMO_LINK.txt, so the Chrome tab on the laptop just needs a reload.
#
#   powershell -ExecutionPolicy Bypass -File C:\GPU_DEMO\restart_demo.ps1
$ProgressPreference = 'SilentlyContinue'
$py = 'C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe'
$root = 'C:\GPU_DEMO'
$link = (Get-Content "$env:USERPROFILE\Desktop\DEMO_LINK.txt" -Raw).Trim()
$key = ($link -split 'key=')[1]
if (-not $key) { "no DEMO_LINK.txt: run start_public.ps1 instead"; return }
Get-NetTCPConnection -LocalPort 8102 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
$env:CALLAI_DEMO_KEY = $key
$env:CALLAI_DEMO_MODE = 'gpu'
$env:CALLAI_DEMO_BGE = (Get-Content "$root\bge_path.txt" -Raw).Trim()
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Start-Process -FilePath $py -ArgumentList "$root\scripts\agent_demo.py" -WorkingDirectory $root
"restarting the demo (about 60 s)..."
$t = Get-Date
do {
    Start-Sleep 3
    try { $ok = (Invoke-WebRequest "http://127.0.0.1:8102/api/info?key=$key" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $ok = $false }
} until ($ok -or ((Get-Date) - $t).TotalSeconds -gt 240)
if ($ok) { "READY - reload the page on the laptop. Same link: $link" } else { "DEMO DID NOT START - paste the python window to Claude" }
if (-not (Get-Process cloudflared -ErrorAction SilentlyContinue)) { "the tunnel is not running: run start_public.ps1 for a new link" }
