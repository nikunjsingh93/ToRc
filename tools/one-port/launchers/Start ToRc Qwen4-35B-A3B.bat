@echo off
title ToRc Qwen4-35B-A3B UD-Q4_K_M + vision (NPU + GPU)  -  http://127.0.0.1:8087/v1
rem ToRc v0.1.12 with JoltDesk support
set "SERVER=%USERPROFILE%\Documents\Projects\ToRc\target\upstream-v019\target\release\torc-server.exe"
set "MODEL=%USERPROFILE%\Documents\Models\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q4_K_M-v0.1.12.torc"

set "TORC_NPU=1"
set "TORC_GPU_ATTN=1"
rem Replies are written fastest on 12 threads here; prompts still read on all 18
set "TORC_DECODE_THREADS=12"
rem Load the whole model into RAM before taking requests
set "TORC_WARM=wait"
set "TORC_PROMPT_PROGRESS=1"
set "TORC_QWEN_STREAM_CALLS=1"
set "TORC_THINK_BUDGETS=1"
rem Keep a state 512 tokens before each prompt's end, so a chat whose last turn is rewritten is not read again from the system prompt
set "TORC_CACHE_TAIL=512"
rem Images in requests (screenshots, photos). Remove this line to turn images off
set "TORC_MMPROJ=%USERPROFILE%\Documents\Models\Qwen4-35B-A3B\mmproj-Qwen4-35B-A3B-F16.gguf"

echo.
echo  ToRc engine, Qwen4-35B-A3B UD-Q4_K_M + vision
echo  OpenAI endpoint : http://127.0.0.1:8087/v1
echo  Model name      : qwen4-35b-a3b-torc
echo  API key         : anything (e.g. none)
echo  Text and images (PNG/JPEG as data: URIs) and one chat at a time.
echo  Uses most of this PC's RAM: do not run it together with Unsloth or another model.
echo  Close this window to stop the server.
echo.

rem torc-server <model> <port> <threads> <context> <name>
"%SERVER%" "%MODEL%" 8087 auto 131072 qwen4-35b-a3b-torc

echo.
echo Server stopped. Press any key to close.
pause >nul
