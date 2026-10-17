# After the Kaggle voice render (kaggle/build_tts_notebook.py): download tts_wav.zip + manifest.json, unpack them
# into models/tts_cache, restart the voice server so it plays the natural pre-rendered voice.
#   powershell -File scripts/use_tts_cache.ps1
$root = Split-Path -Parent $PSScriptRoot
$kaggle = "C:\Users\yash.chaudhary\AppData\Local\Programs\Python\Python312\Scripts\kaggle.exe"
$dst = Join-Path $root "models\tts_cache"
New-Item -ItemType Directory -Force (Join-Path $dst "wav") | Out-Null
Push-Location $dst
& $kaggle kernels output yash752/callai-tts-parler -p . 2>&1 | Select-Object -Last 2
Pop-Location
$zip = Join-Path $dst "tts_wav.zip"
if (-not (Test-Path $zip) -or (Get-Item $zip).Length -eq 0 -or -not (Test-Path (Join-Path $dst "manifest.json"))) { "voice render output missing or empty"; exit 1 }
Expand-Archive -Path $zip -DestinationPath (Join-Path $dst "wav") -Force
Remove-Item $zip
$n = (Get-ChildItem (Join-Path $dst 'wav') -Filter *.wav -Recurse).Count
if ($n -eq 0) { "voice render zip held no wav files"; exit 1 }
Set-Content (Join-Path $dst "installed.txt") "$(Get-Date) $n wav files"   # the autopilot retries until this exists
Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match 'tts_server' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
Start-Sleep -Seconds 2
Start-Process -FilePath (Join-Path $root ".venv-tts\Scripts\python.exe") -ArgumentList "scripts\tts_server.py" -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "out\tts_server.log") -RedirectStandardError (Join-Path $root "out\tts_server.err")
"natural voice installed: $((Get-ChildItem (Join-Path $dst 'wav') -Filter *.wav).Count) sentences; voice server restarted"
exit 0
