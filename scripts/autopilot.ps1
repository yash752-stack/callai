# callai autopilot - ONE pass; Windows runs it every 15 min (scheduled task "callai-autopilot"), or run it by hand.
# It keeps the OTR agent's improvement loop alive when Claude is not orchestrating it (out of tokens, app closed):
#   always            : llama-server (:8080) and the agent (:8102) are kept up; on battery -> warning in the log
#   Kaggle (always)   : when GPU quota is back and judged rounds exist that were never trained on -> rebuild the
#                       chooser data, version the dataset, push the QLoRA SFT+DPO notebook (max 2 runs a week)
#   Claude away only  : (no heartbeat for 60 min) a finished Kaggle run is adopted ONLY if it beats the base model
#                       on held-out turns (scripts/use_chooser_lora.ps1); an interrupted replay is resumed
# Judging needs Claude (the swarm workflow); everything Claude must do on return is in AUTOPILOT.md.
# Log out/autopilot/autopilot.log, state out/autopilot/state.json, summary out/autopilot/STATUS.md.
param([switch]$NoKaggle)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$py = "C:\Users\yash.chaudhary\AppData\Local\Programs\Python\Python312\python.exe"
$kaggle = "C:\Users\yash.chaudhary\AppData\Local\Programs\Python\Python312\Scripts\kaggle.exe"
$dir = Join-Path $root "out\autopilot"
New-Item -ItemType Directory -Force $dir | Out-Null
$logFile = Join-Path $dir "autopilot.log"
$env:PYTHONIOENCODING = "utf-8"

function Log([string]$m) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $logFile -Value $line -Encoding utf8
    Write-Output $line
}
function Up([string]$url) {
    try { return (Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 15).StatusCode -eq 200 } catch { return $false }
}
function AgeMin([string]$path) {
    if (Test-Path $path) { return ((Get-Date) - (Get-Item $path).LastWriteTime).TotalMinutes } else { return 1e9 }
}
function Procs([string]$name, [string]$match) {
    @(Get-CimInstance Win32_Process -Filter "name='$name'" | Where-Object { $_.CommandLine -match $match })
}

function RunScript([string]$name) {
    # a helper script's output goes through a file, not a pipe: a server it starts (voice, llama) inherits the pipe,
    # holds it open and the pass would hang forever (scheduled task: no new pass while one runs)
    $o = Join-Path $dir ("child_{0}_{1}.log" -f $name, (Get-Date -Format "MMdd-HHmmss"))
    $p = Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -PassThru -RedirectStandardOutput $o -RedirectStandardError "$o.err" `
        -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $root "scripts\$name.ps1")`""
    $null = $p.Handle                                # keeps ExitCode readable after the exit
    if (-not $p.WaitForExit(2400000)) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; return @{ code = 1; out = "$name timed out after 40 min" } }
    return @{ code = $p.ExitCode; out = "$(Get-Content $o -Raw -ErrorAction SilentlyContinue) $(Get-Content "$o.err" -Raw -ErrorAction SilentlyContinue)" }
}

$lock = Join-Path $dir "lock"
if ((AgeMin $lock) -lt 30) {                         # another pass is still running (a killed pass leaves a dead PID)
    $lp = "$(Get-Content $lock -ErrorAction SilentlyContinue)".Trim()
    if ($lp -match '^\d+$' -and (Get-Process -Id ([int]$lp) -ErrorAction SilentlyContinue)) { exit 0 }
}
Set-Content $lock $PID
$stateFile = Join-Path $dir "state.json"
$state = @{ trained_through = 0; kaggle_status = "idle"; kaggle_runs = 0; kaggle_failures = 0; last = "" }
if (Test-Path $stateFile) {
    (Get-Content $stateFile -Raw | ConvertFrom-Json).psobject.Properties | ForEach-Object { $state[$_.Name] = $_.Value }
}
function Save { $state | ConvertTo-Json | Set-Content $stateFile -Encoding utf8 }

try {
    $claudeActive = (AgeMin (Join-Path $dir "claude_heartbeat")) -lt 60
    $judging = Test-Path (Join-Path $dir "JUDGING")      # a local judge phase holds the RAM: no bot servers, no replays
    $jp = Procs "powershell.exe" "judge_phase|bot14b_phase"   # a phase holding the machine: local judge or 14B bot check
    if ($jp.Count -gt 0 -and (AgeMin (Join-Path $dir "JUDGING")) -gt 360) {   # a phase hung for 6 h: stop it, the next one resumes
        $jp | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
        $jp = @()
        Log "judge / 14B phase running for 6 h: stopped (the next one resumes)"
    }
    if ($jp.Count -eq 0) {                               # no phase: no judge server, no 14B bot server, no JUDGING flag
        Procs "llama-server.exe" "--port 8090|alias bot14b" | ForEach-Object {
            Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue; Log "leftover judge / 14B bot server stopped" }
        if ($judging) { Remove-Item (Join-Path $dir "JUDGING") -ErrorAction SilentlyContinue; $judging = $false; Log "JUDGING flag of a dead judge phase removed" }
    }

    # 1) llama-server: restart if down (with the adopted chooser LoRA, if any)
    if (-not $judging -and -not (Up "http://127.0.0.1:8080/health")) {
        $running = Procs "llama-server.exe" "."
        if ($running.Count -gt 0 -and (AgeMin (Join-Path $dir "llm_started")) -gt 10) {
            $running | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
            $running = @()
            Log "llama-server not answering for 10 min: killed"
        }
        if ($running.Count -eq 0) {
            $active = Join-Path $root "models\chooser_lora\active.txt"
            $cmd = Join-Path $root "scripts\llm_server.cmd"
            if ((Test-Path $active) -and (Test-Path ((Get-Content $active -Raw).Trim()))) {
                $g = (Get-Content $active -Raw).Trim()
                Start-Process -FilePath $cmd -ArgumentList "--lora", "`"$g`"", "--lora-init-without-apply" -WindowStyle Hidden
                Log "llama-server was down: started with the chooser LoRA $g"
            } else {
                Start-Process -FilePath $cmd -WindowStyle Hidden
                Log "llama-server was down: started"
            }
            Set-Content (Join-Path $dir "llm_started") (Get-Date)
        }
    }

    # 2) the agent: restart if down (a fresh start takes ~1-2 min to load its models)
    if (-not $judging -and -not (Up "http://127.0.0.1:8102/")) {
        $running = Procs "python.exe" "agent_demo"
        if ($running.Count -gt 0 -and (AgeMin (Join-Path $dir "agent_started")) -gt 10) {
            $running | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
            $running = @()
            Log "agent not answering for 10 min: killed"
        }
        if ($running.Count -eq 0) {
            Start-Process -FilePath $py -ArgumentList "scripts/agent_demo.py" -WorkingDirectory $root -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $root "out\agent_autopilot.log") -RedirectStandardError (Join-Path $root "out\agent_autopilot.err")
            Set-Content (Join-Path $dir "agent_started") (Get-Date)
            Log "agent was down: started"
        }
    }

    # 3) power
    $b = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
    if ($b -and $b.BatteryStatus -ne 2) { Log ("WARNING: on battery, {0}% left" -f $b.EstimatedChargeRemaining) }

    # 4) Claude (this pipeline's orchestrator) away: the loop goes on with the external judge (JUDGE_RUNBOOK.md)
    if (-not $claudeActive -and -not $judging) {
        # 4a) a fully judged round: merge, score + learn (lessons, checked lines), add new callers, reload the agent
        $ingested = $false
        $agentUp = Up "http://127.0.0.1:8102/"           # the ingest checks lines with the agent: after a judge phase it is still loading
        foreach ($rd in (Get-ChildItem (Join-Path $root "out\swarm") -Directory -Filter "round_*" | Sort-Object { [int]($_.Name -replace "round_", "") })) {
            $n = [int]($rd.Name -replace "round_", "")
            if ($agentUp -and (Test-Path (Join-Path $rd.FullName "judged")) -and -not (Test-Path (Join-Path $root "out\swarm_round$n.json"))) {
                $mo = (& $py (Join-Path $root "scripts\swarm_merge_judged.py") --round $n 2>&1 | Out-String)
                if ($mo -match "complete:") {
                    Log "round $n fully judged: $($mo.Trim())"
                    $bk = Join-Path $root "out\swarm\backup\before_round$n"   # roll back by copying these two files back
                    New-Item -ItemType Directory -Force $bk | Out-Null
                    Copy-Item (Join-Path $root "out\swarm\memory.jsonl"), (Join-Path $root "products\otr\kb_extra_lines.json") $bk -Force -ErrorAction SilentlyContinue
                    & $py (Join-Path $root "scripts\swarm_ingest.py") --round $n --result (Join-Path $root "out\swarm_round$n.json") 2>&1 | ForEach-Object { Log "  $_" }
                    & $py (Join-Path $root "scripts\swarm_seed.py") (Join-Path $root "out\swarm_round$n.json") 2>&1 | ForEach-Object { Log "  $_" }
                    $ingested = $true
                }
            }
        }
        if ($ingested) {                                 # the agent reads lessons and lines when it starts
            Procs "python.exe" "agent_demo" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 3
            Start-Process -FilePath $py -ArgumentList "scripts/agent_demo.py" -WorkingDirectory $root -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $root "out\agent_autopilot.log") -RedirectStandardError (Join-Path $root "out\agent_autopilot.err")
            Set-Content (Join-Path $dir "agent_started") (Get-Date)
            Log "agent restarted with the new lessons"
        }
        # 4c) the local judge (opt-in: out/autopilot/LOCAL_JUDGE): the newest replayed round nobody has judged - a main
        #     round or a 14B bot check round (1000 + main round) - gets a judge phase
        $phaseStarted = $false
        if ((Test-Path (Join-Path $dir "LOCAL_JUDGE")) -and $jp.Count -eq 0 -and (Procs "python.exe" "swarm_replay").Count -eq 0) {
            $nr = Get-ChildItem (Join-Path $root "out\swarm") -Directory -Filter "round_*" | ForEach-Object { [int]($_.Name -replace "round_", "") } |
                Sort-Object -Descending | Where-Object {
                    $rl = Join-Path $root "out\swarm\replay$_.log"
                    $rd = Join-Path $root "out\swarm\round_$_"         # all slices judged: 4a merges it once the agent is up
                    $pending = @(Get-ChildItem $rd -Filter "slice_*.jsonl" | Where-Object { $_.Length -gt 0 -and -not (Test-Path (Join-Path $rd "judged\$($_.BaseName).json")) }).Count
                    (Test-Path $rl) -and (Select-String -Path $rl -Pattern "^replayed" -Quiet) -and -not (Test-Path (Join-Path $root "out\swarm_round$_.json")) -and $pending -gt 0 } |
                Select-Object -First 1
            if ($nr) {
                Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $root 'scripts\judge_phase.ps1')`" -Round $nr"
                Log "round ${nr}: local judge phase started"
                $phaseStarted = $true
            }
        }
        # 4d) the 14B bot check after every 3rd main round (scripts/bot14b_phase.ps1): the real callers replayed with the big
        #     local model as the bot, judged like any round -> scoreboard row "10NN real callers" next to the 4B's "NN real callers"
        if (-not $phaseStarted -and (Test-Path (Join-Path $dir "LOCAL_JUDGE")) -and $jp.Count -eq 0 -and
            (Procs "python.exe" "swarm_replay").Count -eq 0 -and -not (Test-Path (Join-Path $dir "PAUSE"))) {
            $mainLast = Get-ChildItem (Join-Path $root "out\swarm") -Directory -Filter "round_*" | ForEach-Object { [int]($_.Name -replace "round_", "") } |
                Where-Object { $_ -lt 1000 } | Sort-Object | Select-Object -Last 1
            if ($mainLast -and ($mainLast % 3 -eq 0) -and (Test-Path (Join-Path $root "out\swarm_round$mainLast.json"))) {
                $ev = 1000 + $mainLast
                $evLog = Join-Path $root "out\swarm\replay$ev.log"
                $tf = Join-Path $root "out\swarm\bot14b_tries_$ev.txt"
                $tries = if (Test-Path $tf) { [int](Get-Content $tf -Raw) } else { 0 }
                $evDone = (Test-Path (Join-Path $root "out\swarm_round$ev.json")) -or ((Test-Path $evLog) -and (Select-String -Path $evLog -Pattern "^replayed" -Quiet))
                if (-not $evDone -and $tries -lt 3) {
                    Set-Content $tf ($tries + 1)
                    Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $root 'scripts\bot14b_phase.ps1')`" -Round $ev"
                    Log "round ${ev}: 14B bot check started (try $($tries + 1))"
                    $phaseStarted = $true
                }
            }
        }
        # 4b) replays: resume an interrupted one; start the next round once the latest one is judged
        if (-not $phaseStarted -and (Up "http://127.0.0.1:8102/") -and (Procs "python.exe" "swarm_replay").Count -eq 0 -and
            -not (Test-Path (Join-Path $dir "PAUSE"))) {   # PAUSE file: the user is testing the bot, keep the LLM free
            $last = Get-ChildItem (Join-Path $root "out\swarm") -Directory -Filter "round_*" |
                Where-Object { [int]($_.Name -replace "round_", "") -lt 1000 } |   # main rounds only
                Sort-Object { [int]($_.Name -replace "round_", "") } | Select-Object -Last 1
            $n = [int]($last.Name -replace "round_", "")
            $rlog = Join-Path $root "out\swarm\replay$n.log"
            $done = (Test-Path $rlog) -and (Select-String -Path $rlog -Pattern "^replayed" -Quiet)
            $start = $null
            if (-not $done) { $start = $n; if (Test-Path $rlog) { Move-Item $rlog "$rlog.$(Get-Date -Format HHmmss)" -Force } }
            elseif (Test-Path (Join-Path $root "out\swarm_round$n.json")) { $start = $n + 1 }
            if ($start) {
                $slog = Join-Path $root "out\swarm\replay$start.log"
                Start-Process -FilePath $py -ArgumentList "scripts/swarm_replay.py --round $start --workers 3 --slices 12" -WorkingDirectory $root `
                    -WindowStyle Hidden -RedirectStandardOutput $slog -RedirectStandardError "$slog.err"
                Log "replay round $start started"
            }
        }
    }

    # 5) Kaggle: train the chooser on judged rounds it has not seen; adopt the result only if it wins
    if (-not $NoKaggle) {
        if ($state.kaggle_status -eq "running") {
            $st = (& $kaggle kernels status yash752/callai-chooser-ft 2>&1 | Out-String)
            # match only Kaggle's own status word: a network error's traceback also says "Error"
            if ($st -match "KernelWorkerStatus\.COMPLETE") {
                $state.kaggle_status = "complete"
                Log "Kaggle chooser run finished"
            } elseif ($st -notmatch "KernelWorkerStatus\.") {
                Log ("Kaggle status check could not reach Kaggle, still waiting: " + ($st -replace "\s+", " ").Trim())
            } elseif ($st -match "KernelWorkerStatus\.(ERROR|CANCEL)") {
                $state.kaggle_status = "failed"; $state.kaggle_failures = [int]$state.kaggle_failures + 1
                $state.trained_through = 0                   # retried on the next pass (at most 2 failures)
                Log ("Kaggle chooser run FAILED ({0} failures): {1}" -f $state.kaggle_failures, $st.Trim())
            }
            Save
        }
        if ($state.kaggle_status -eq "complete" -and -not $claudeActive -and -not $judging -and -not $phaseStarted) {   # adoption restarts every llama-server
            $r = RunScript "use_chooser_lora"
            Log ("adoption check: " + ($r.out -replace "\s+", " ").Trim())
            if ($r.code -eq 0) {
                Procs "python.exe" "agent_demo" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue }
                Start-Sleep -Seconds 3
                Start-Process -FilePath $py -ArgumentList "scripts/agent_demo.py" -WorkingDirectory $root -WindowStyle Hidden `
                    -RedirectStandardOutput (Join-Path $root "out\agent_autopilot.log") -RedirectStandardError (Join-Path $root "out\agent_autopilot.err")
                Set-Content (Join-Path $dir "agent_started") (Get-Date)
                $state.kaggle_status = "adopted"
                Log "chooser LoRA adopted; agent restarted (the next replayed round measures it)"
            } else {
                $state.kaggle_status = "not_adopted"
            }
            Save
        }
        $rounds = @(Get-ChildItem (Join-Path $root "out") -Filter "swarm_round*.json" |
            ForEach-Object { [int]($_.BaseName -replace "swarm_round", "") } | Where-Object { $_ -ge 8 -and $_ -lt 1000 } | Sort-Object)
        $maxRound = if ($rounds.Count) { $rounds[-1] } else { 0 }
        $canPush = ($state.kaggle_status -ne "running") -and ($state.kaggle_status -ne "complete") -and
                   ($maxRound -ge [int]$state.trained_through + 3) -and ([int]$state.kaggle_runs -lt 3) -and ([int]$state.kaggle_failures -lt 2)
        # run 3 (week of 2026-10-04): SFT only, 200 min, so it fits the 7.6 GPU h left before the 2026-10-10 reset
        if ($canPush) {
            $q = (& $kaggle quota 2>&1 | Out-String)
            $m = [regex]::Match($q, "GPU\s+[\d.]+h\s+([\d.]+)h")
            $left = if ($m.Success) { [double]$m.Groups[1].Value } else { 0 }
            if (-not $m.Success) { Log ("quota check: could not read GPU hours: " + ($q -replace "\s+", " ").Trim()) }
            if ($left -ge 6.5) {
                Log "Kaggle GPU quota $left h: training the chooser on rounds $($rounds -join ',')"
                & $py (Join-Path $root "scripts\build_chooser_data.py") --rounds $rounds 2>&1 | ForEach-Object { Log "  $_" }
                & $py (Join-Path $root "scripts\prep_chooser_upload.py") 2>&1 | ForEach-Object { Log "  $_" }
                & $py (Join-Path $root "kaggle\build_chooser_notebook.py") --budget-min 200 --dpo-epochs 0 2>&1 | Out-Null
                Push-Location (Join-Path $root "kaggle\chooser_data")
                & $kaggle datasets version -p . -m "judged rounds $($rounds -join ',')" 2>&1 | Select-Object -Last 2 | ForEach-Object { Log "  $_" }
                Pop-Location
                for ($i = 0; $i -lt 40; $i++) {
                    if ((& $kaggle datasets status yash752/callai-chooser-data 2>&1 | Out-String) -match "ready") { break }
                    Start-Sleep -Seconds 15
                }
                Push-Location (Join-Path $root "kaggle\chooser")
                $push = (& $kaggle kernels push -p . 2>&1 | Out-String)
                Pop-Location
                Log ("  push: " + ($push -replace "\s+", " ").Trim())
                if ($push -match "(?i)error|quota|fail") {
                    $state.kaggle_failures = [int]$state.kaggle_failures + 1
                } else {
                    $state.kaggle_status = "running"; $state.trained_through = $maxRound
                    $state.kaggle_runs = [int]$state.kaggle_runs + 1
                }
                Save
            }
        }
    }

    # 5b) the natural voice: install the Kaggle pre-render once it is finished
    if (-not $NoKaggle -and -not (Test-Path (Join-Path $root "models\tts_cache\installed.txt"))) {   # written only by a finished install
        $vs = (& $kaggle kernels status yash752/callai-tts-parler 2>&1 | Out-String)
        if ($vs -match "KernelWorkerStatus\.COMPLETE") {
            $r = RunScript "use_tts_cache"
            Log ("voice render: " + ($r.out -replace "\s+", " ").Trim())
        }
    }

    # 6) status page for whoever looks next
    $board = if (Test-Path (Join-Path $root "out\swarm\scoreboard.md")) { (Get-Content (Join-Path $root "out\swarm\scoreboard.md") -Tail 8) -join "`n" } else { "" }
    $tail = if (Test-Path $logFile) { (Get-Content $logFile -Tail 15) -join "`n" } else { "" }
    $mf = Join-Path $root "models\chooser_lora\metrics.json"
    $lora = if (Test-Path $mf) {
        $mm = Get-Content $mf -Raw | ConvertFrom-Json
        $fmt = { param($x) if ($x) { "pick {0:N3}, route {1:N3}" -f [double]$x.pick, [double]$x.route } else { "n/a" } }
        "held-out exact match - base: $(& $fmt $mm.base) | SFT: $(& $fmt $mm.sft) | SFT+DPO: $(& $fmt $mm.sft_dpo) | tags in use: $(if (Test-Path (Join-Path $root 'models\chooser_lora\tags.txt')) { (Get-Content (Join-Path $root 'models\chooser_lora\tags.txt') -Raw).Trim() } else { 'none (base model)' })"
    } else { "no finished training run yet" }
    @"
# callai autopilot status - $(Get-Date -Format "yyyy-MM-dd HH:mm")

- llama-server: $(if (Up "http://127.0.0.1:8080/health") { "up" } else { "DOWN" }) | agent: $(if (Up "http://127.0.0.1:8102/") { "up" } else { "DOWN" }) | Claude orchestrating: $claudeActive
- Kaggle chooser: $($state.kaggle_status), trained through round $($state.trained_through), runs $($state.kaggle_runs), failures $($state.kaggle_failures)
- Tuned chooser: $lora

## Scoreboard (latest rows)
$board

## Last autopilot events
$tail
"@ | Set-Content (Join-Path $dir "STATUS.md") -Encoding utf8
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
}
