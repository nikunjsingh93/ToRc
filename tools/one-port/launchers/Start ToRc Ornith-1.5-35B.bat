@echo off
title ToRc Ornith-1.5-35B Q4_K_M + vision (NPU + GPU)  -  http://127.0.0.1:8084/v1
rem ToRc with JoltDesk support. SERVER is the build of a plain clone; change it if yours is elsewhere
set "SERVER=%USERPROFILE%\Documents\Projects\ToRc\target\release\torc-server.exe"
set "MODEL=%USERPROFILE%\Documents\Models\Ornith-1.5-35B\Ornith-1.5-35B-Q4_K_M.torc"

set "TORC_NPU=1"
set "TORC_GPU_ATTN=1"
rem Load the whole model into RAM before taking requests
set "TORC_WARM=wait"
set "TORC_PROMPT_PROGRESS=1"
set "TORC_QWEN_STREAM_CALLS=1"
set "TORC_THINK_BUDGETS=1"
rem Keep a state 512 tokens before each prompt's end, so a chat whose last turn is rewritten (reasoning dropped) is not read again from the system prompt
set "TORC_CACHE_TAIL=512"
rem Images in requests (screenshots, photos). Remove this line to turn images off
set "TORC_MMPROJ=%USERPROFILE%\Documents\Models\Ornith-1.5-35B\mmproj-Ornith-1.5-35B-BF16.gguf"

echo.
echo  ToRc engine, Ornith-1.5-35B-A3B Q4_K_M + vision + MTP drafts
echo  OpenAI endpoint : http://127.0.0.1:8084/v1
echo  Model name      : ornith-1.5-35b-torc
echo  API key         : anything (e.g. none)
echo  Text and images (PNG/JPEG as data: URIs) and one chat at a time.
echo  Uses about 22 GB of RAM: do not run it together with another ToRc launcher.
echo  Close this window to stop the server.
echo.

rem torc-server <model> <port> <threads> <context> <name>
"%SERVER%" "%MODEL%" 8084 auto 131072 ornith-1.5-35b-torc

echo.
echo Server stopped. Press any key to close.
pause >nul
