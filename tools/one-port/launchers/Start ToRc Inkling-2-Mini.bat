@echo off
title ToRc Inkling-2-Mini IQ4_NL + vision  -  http://127.0.0.1:8085/v1
rem ToRc with JoltDesk support. SERVER is the build of a plain clone; change it if yours is elsewhere
set "SERVER=%USERPROFILE%\Documents\Projects\ToRc\target\release\torc-server.exe"
set "MODEL=%USERPROFILE%\Documents\Models\Inkling-2-Mini\Inkling-2-Mini-IQ4_NL.torc"

rem Images in requests (screenshots, photos). Remove this line to turn images off
set "TORC_MMPROJ=%USERPROFILE%\Documents\Models\Inkling-2-Mini\mmproj-F16.gguf"
rem Load the whole model into RAM before taking requests
set "TORC_WARM=wait"
set "TORC_PROMPT_PROGRESS=1"
set "TORC_INK_CACHE_CHECKPOINTS=1"
set "TORC_INKLING_STREAM_CALLS=1"
set "TORC_THINK_BUDGETS=1"

echo.
echo  ToRc engine, Inkling-2-Mini (128x1.8B MoE) IQ4_NL + vision
echo  OpenAI endpoint : http://127.0.0.1:8085/v1
echo  Model name      : inkling-2-mini-torc
echo  API key         : anything (e.g. none)
echo  Text and images (PNG/JPEG as data: URIs), one chat at a time.
echo  Reasoning effort: low / medium / high (low and medium cap the thinking; default: the model's 0.9).
echo  Context 128k. Uses about 20 GB of RAM, growing to about 35 GB if a chat fills the whole 128k:
echo  do not run it together with another ToRc launcher.
echo  Close this window to stop the server.
echo.

rem torc-server <model> <port> <threads> <context> <name>
"%SERVER%" "%MODEL%" 8085 auto 131072 inkling-2-mini-torc

echo.
echo Server stopped. Press any key to close.
pause >nul
