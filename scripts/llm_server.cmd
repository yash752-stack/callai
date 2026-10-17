@echo off
rem Local LLM: llama.cpp server with Qwen3-4B-Instruct (Q4_K_M, ~2.5 GB) on port 8080.
rem   scripts\llm_server.cmd            -> tries the GPU (Vulkan) first
rem   scripts\llm_server.cmd -ngl 0     -> CPU only
rem The classification prompt (taxonomy tree) is the same for every call, so with
rem --cache-reuse the server keeps it in KV cache and only the transcript is new work.
set ROOT=%~dp0..
set MODEL=%ROOT%\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf
if not "%CALLAI_LLM_MODEL%"=="" set MODEL=%CALLAI_LLM_MODEL%
rem   set CALLAI_LLM_MODEL=models\Qwen3-8B-Q4_K_M.gguf  -> the 8B model (add --reasoning-budget 0: it is a thinking model)
"%ROOT%\bin\llama-server.exe" -m "%MODEL%" --host 127.0.0.1 --port 8080 ^
  -c 16384 -ngl 99 --jinja --cache-reuse 256 -np 2 -t 12 --temp 0 --cache-ram 2048 %*
rem -np 2 = two slots (two calls in flight, each with the tree cached); -c is the total across slots
rem --cache-ram 2048: the prompt cache kept in normal RAM (default 8 GB) grew the server to 13-15 GB and swapped the laptop
