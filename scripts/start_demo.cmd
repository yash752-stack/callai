@echo off
rem Live OTR helpline agent on the GPU box: open http://127.0.0.1:8102 in the browser INSIDE this RDP session.
set ROOT=%~dp0
set CALLAI_DEMO_MODE=gpu
set /p CALLAI_DEMO_BGE=<"%ROOT%bge_path.txt"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set PY=C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe
start "" cmd /c "timeout /t 75 >nul & start http://127.0.0.1:8102"
"%PY%" "%ROOT%scripts\agent_demo.py"
