# One-port model router

One local endpoint, `http://127.0.0.1:8080/v1`, for several ToRc models. The files are in
[tools/one-port/](../tools/one-port/); the copies actually run on the main machine live in `Documents\Models\`, outside
the repo. When you change one, change the other.

## What it does

- Reads the `model` field of each request and starts that model's launcher `.bat` if it is not running.
- Keeps one model in RAM: asking for another stops the first. Unloads after `idle_unload_minutes` (10).
- Proxies the request, streaming included. Python standard library only.
- Adds `max_tokens` (`max_output_tokens` for the Responses API) when a request names none, `default_max_tokens`
  (131072). Without this torc-server stops at 4096 tokens. The router lists its models as `owned_by: local`, so
  JoltDesk with "auto" max output sends no limit, and a long `write` tool call was cut off and reported as
  "Inkling generated an incomplete or invalid tool call".
- On Windows puts itself in a job object with kill-on-close: closing its window (or ending it any way) also ends every
  server it started, freeing the port and the RAM. Before this, a closed window left `torc-server` running and the
  next router adopted it.
- A server already listening on a model's port that the router did not start is adopted, and is not stopped by the
  router.

- Reports each model's window in `/v1/models` (`context_window`, `meta.n_ctx`) from `context` in `models.json`; keep
  it equal to the launcher's context argument. Without it JoltDesk treats the size as an estimate and hides the used
  and remaining context.

- Also reports `vision` as `input_modalities` and `reasoning_efforts` as `supports_reasoning` /
  `reasoning_effort_levels`, so JoltDesk offers images and the thinking control. Set `vision` only for a launcher with
  `TORC_MMPROJ`.

## Set it up on a new PC

Needs: Git, Python 3, Rust (`rustup`), Visual Studio Build Tools with the C++ ARM64 component (on Windows ARM64; see
AGENTS.md section 2 for x86). For `TORC_NPU=1` (Ornith and Qwen4 launchers) also Qualcomm's GenieX CLI, installed with its own
installer; remove the line on a machine without a Snapdragon NPU.

1. Clone the fork (its `main` equals `codex/upstream-joltdesk`) to `%USERPROFILE%\Documents\Projects\ToRc`:

       git clone https://github.com/nikunjsingh93/ToRc.git "$env:USERPROFILE\Documents\Projects\ToRc"

2. Build, with the GPU tier (the Ornith and Qwen4 launchers use it):

       cd "$env:USERPROFILE\Documents\Projects\ToRc"
       cargo build --release --workspace --features torc-model/gpu

3. Models. Make `Documents\Models\Inkling-2-Mini\`, `Documents\Models\Ornith-1.5-35B\` and
   `Documents\Models\Qwen4-35B-A3B\`, get the GGUFs and convert each (model files are not in git):

       .\target\release\torc.exe convert-gguf <model.gguf> <name.torc>
       .\target\release\torc.exe check <name.torc> --against <model.gguf>

   File names the launchers expect: `Inkling-2-Mini-IQ4_NL.torc` (from `ggml-org/Inkling-2-Mini-GGUF`, IQ4_NL) with
   `mmproj-F16.gguf`; `Ornith-1.5-35B-Q4_K_M.torc` with `mmproj-Ornith-1.5-35B-BF16.gguf`. Where the F16 projector and
   the Ornith files were downloaded from is not recorded; ggml-org's Inkling repo lists BF16 and Q8_0 projectors.
   `Qwen4-35B-A3B-UD-Q4_K_M.torc` comes from `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_M, split: name the first part). Edit
   the `.bat` if a name differs.

4. Copy the router files:

       $m = "$env:USERPROFILE\Documents\Models"
       New-Item -ItemType Directory -Force "$m\one-port" | Out-Null
       Copy-Item tools\one-port\router.py, tools\one-port\models.json "$m\one-port\"
       Copy-Item "tools\one-port\Start Models one-port.bat" $m
       Copy-Item "tools\one-port\launchers\Start ToRc Inkling-2-Mini.bat" "$m\Inkling-2-Mini\"
       Copy-Item "tools\one-port\launchers\Start ToRc Ornith-1.5-35B.bat" "$m\Ornith-1.5-35B\"
       Copy-Item "tools\one-port\launchers\Start ToRc Qwen4-35B-A3B.bat" "$m\Qwen4-35B-A3B\"

5. Tune each model on that machine (idle machine, ten minutes to most of an hour each); the result is per machine and
   not in git:

       .\target\release\torc-tune.exe "<model.torc>" auto 131072

   Then check the speed through the router, not only from a console (see "Unpinned threads" below).

6. Start `Start Models one-port.bat`. In the client (JoltDesk) add an OpenAI-compatible connection with base URL
   `http://127.0.0.1:8080/v1`; model names `inkling-2-mini`, `ornith-1.5-35b` and
   `qwen4-35b-a3b`.

The router listens on this machine only. To reach it from elsewhere it needs a reverse proxy with its own
authentication: the router itself checks no key.

## Add a model

Add its launcher `.bat` and an entry in `models.json`: `name`, `aliases`, `backend_model` (the name the launcher gives
torc-server), `port` (the launcher's), `context` (the launcher's), `vision`, `reasoning_efforts`, `cmd`. Restart the router.

## Troubleshooting

- A reply cut off or an "incomplete tool call": check the router is the current copy (the reply limit above).
- Very slow after a restart: look for a second or leftover `torc-server.exe` in Task Manager and end it.
- **Unpinned threads:** the Inkling tune on the main machine chose unpinned threads. Launched the router's way (no
  window) on fresh servers it is still faster than `TORC_PIN=1` (prompt about 11.0 s against 14.4 s, writing median
  19.2 against 16.6 tok/s). About 2 tok/s was seen once, from a server left over by a closed router window; that state
  was not reproduced. If it returns with no leftover process, try `set "TORC_PIN=1"` in the launcher.
