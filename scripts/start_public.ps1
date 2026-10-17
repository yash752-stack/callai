# Live OTR helpline agent on this GPU box, opened on your LAPTOP's Chrome through a temporary Cloudflare link.
# Your laptop microphone works natively there; the speech, the reply model and the voice run on this A10G.
# The link carries a random key: only someone with the full link gets in. Close the "cloudflared" window
# (or run this script again) and the old link stops working.
#
#   powershell -ExecutionPolicy Bypass -File C:\GPU_DEMO\start_public.ps1
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$py = 'C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe'
$root = 'C:\GPU_DEMO'

"stopping any earlier demo and tunnel..."
Get-NetTCPConnection -LocalPort 8102 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
Get-Process cloudflared -ErrorAction SilentlyContinue | Stop-Process -Force

$key = -join ((48..57) + (97..122) | Get-Random -Count 24 | ForEach-Object { [char]$_ })
$env:CALLAI_DEMO_KEY = $key
$env:CALLAI_DEMO_MODE = 'gpu'
$env:CALLAI_DEMO_BGE = (Get-Content "$root\bge_path.txt" -Raw).Trim()
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Start-Process -FilePath $py -ArgumentList "$root\scripts\agent_demo.py" -WorkingDirectory $root

"loading the models on the GPU (about 60 s)..."
$t = Get-Date
do {
    Start-Sleep 3
    try { $ok = (Invoke-WebRequest "http://127.0.0.1:8102/api/info?key=$key" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $ok = $false }
} until ($ok -or ((Get-Date) - $t).TotalSeconds -gt 240)
if (-not $ok) { "DEMO DID NOT START - paste the python window to Claude"; return }
"demo ready."

$cf = "$root\cloudflared.exe"
if (-not (Test-Path $cf)) {
    "downloading cloudflared (Cloudflare's official tunnel, about 60 MB)..."
    Invoke-WebRequest 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile $cf -UseBasicParsing
}
$log = "$root\tunnel.log"
Remove-Item $log -ErrorAction SilentlyContinue
Start-Process -FilePath $cf -ArgumentList 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8102', '--logfile', $log -WindowStyle Minimized

"opening the tunnel..."
$url = $null
$t = Get-Date
do {
    Start-Sleep 2
    if (Test-Path $log) { $m = Select-String -Path $log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1; if ($m) { $url = $m.Matches[0].Value } }
} until ($url -or ((Get-Date) - $t).TotalSeconds -gt 90)
if (-not $url) { "TUNNEL DID NOT OPEN - paste C:\GPU_DEMO\tunnel.log to Claude"; return }

$link = "$url/?key=$key"
Set-Content "$env:USERPROFILE\Desktop\DEMO_LINK.txt" $link
Set-Clipboard $link
""
"=================================================================="
" OPEN THIS IN CHROME ON YOUR LAPTOP (it is also on your clipboard):"
" $link"
"=================================================================="
"Keep the python window and the minimized cloudflared window open while you present."
