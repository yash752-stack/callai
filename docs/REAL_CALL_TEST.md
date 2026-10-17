# Real call test (internet to internet)

Goal: a real voice call between two internet endpoints, recorded on this laptop as a
two-channel WAV (you on the left, the other party on the right), filed by the pipeline
while you watch. No telephony account, no cloud, no cost.

How the recording works: `scripts/record_call.py` records the default microphone as channel
A and a WASAPI loopback of the default speakers as channel B. Whatever app plays the
other party through the speakers gets captured, so the calling app can be anything.

## 0. One-time setup

- Headset on this laptop (otherwise the mic also hears the speakers and both channels mix).
- Windows → Settings → System → Sound: set the headset as the default output **and** default
  input. The recorder follows the Windows defaults.
- Calling app, pick one:
  - **SIP, closest to the ConnectView VoIP phones.** Create two free SIP accounts at
    https://www.linphone.org (sip.linphone.org), one per endpoint. Install Linphone or
    MicroSIP on this laptop and Linphone on the other laptop / phone, register each with its
    account, and call the other account's address (`sip:<user>@sip.linphone.org`). This goes
    over the internet through their server.
  - **Same Wi-Fi only, no accounts:** MicroSIP on both PCs, no account, dial the other PC's
    IP (`sip:192.168.x.y`) — allow MicroSIP through the Windows firewall on both.
  - **Quickest:** any web / desktop call (WhatsApp, Google Meet, Teams) between two machines.
- Python deps are already installed (`pyaudiowpatch`, `soundfile`, `fastapi`, `faster-whisper`).

## 1. Start the two services (two PowerShell windows)

```powershell
cd C:\Users\yash.chaudhary\Desktop\callai
scripts\llm_server.cmd            # window 1: LLM on :8080, leave it running
```

```powershell
cd C:\Users\yash.chaudhary\Desktop\callai
$env:PYTHONIOENCODING = "utf-8"
python serve.py --product connectview --watch data\inbox     # window 2: intake on :8090
```

Check both are up:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8090/health
```

## 2. One command: listen, then show the result (third PowerShell window)

```powershell
cd C:\Users\yash.chaudhary\Desktop\callai; python scripts\live_call.py --name test01
```

Start it, place the call, talk, hang up, press Enter. It records the call, sends it to the
running service, waits, and prints the transcript and the category in the same window.
Add `--silence 20` to have it stop by itself after 20 s of silence once the call was heard.
Recordings go to `data\live\`, results are appended to `data\live\live_results.jsonl`.

## 2b. Record only (if you prefer to watch results in the browser)

```powershell
cd C:\Users\yash.chaudhary\Desktop\callai
python scripts\record_call.py --name test01
```

Now place the call in the app. Act out a ConnectView call, for example the control room
asking a centre "present count kya hai?", "CCTV wala aaya kya?", "2013 pe call back karo",
or a centre reporting "login nahi ho raha lab 5 mein". Hang up, then press Enter in the
recorder window. It prints the file it saved and the level of each channel; if the remote
channel shows below -60 dBFS the call audio was not going through the default speakers.

The file lands in `data\inbox`, `serve.py` picks it up within ~10 s, and processing takes
about 1.5× the call length (Qwen3-ASR on CPU) plus ~10 s for the LLM.

## 3. Read the result

```powershell
Invoke-RestMethod http://127.0.0.1:8090/calls | Format-Table status,file,duration_s,issue,sub_issue,confidence,summary -AutoSize
```

Full transcript and evidence for one call (take the id from the list above):

```powershell
$c = Invoke-RestMethod http://127.0.0.1:8090/calls/<id>
$c.dialogue
$c.segregation | Format-List issue_name,sub_issue_name,confidence,evidence,summary,needs_review
```

Everything so far as a spreadsheet:

```powershell
Invoke-WebRequest http://127.0.0.1:8090/results.csv -OutFile results_live.csv
```

## 4. Make it a real accuracy test

Record 10–20 short calls, one scenario each, and note the intended category before each
call. Put them in a csv (`file,issue,sub_issue,confidence`) and score:

```powershell
python scripts\eval.py results_live.csv data\labels\live_gold.csv
```

## Gotchas

- Anything else that plays through the speakers (notifications, music) lands on the remote
  channel. Mute other apps during the test.
- Channel A is always this laptop's side. If you play the control room, A = control room.
- Transcription is Qwen3-ASR on the CPU (about 1.5× the call length). `--asr whisper` on serve.py is
  faster but rougher. Speak clearly, keep the headset mic close.
- `record_call.py --no-wait --max-seconds 120` records a fixed length without the Enter key.
