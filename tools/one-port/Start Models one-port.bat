@echo off
title One-port model router  -  http://127.0.0.1:8080/v1
echo.
echo  One endpoint for all models : http://127.0.0.1:8080/v1
echo  Model names                 : ornith-1.5-35b , qwen4-35b-a3b , inkling-2-mini
echo  Pick the model with the "model" field in each request.
echo  The first request to a model starts its ToRc launcher (takes a while to load).
echo  Only one model is kept in RAM: asking for the other one swaps them.
echo  A model is unloaded after 10 idle minutes (change in models.json).
echo  Add more models by editing one-port\models.json.
echo  Close this window to stop everything.
echo.
python "%~dp0one-port\router.py"
echo.
echo Router stopped. Press any key to close.
pause >nul


