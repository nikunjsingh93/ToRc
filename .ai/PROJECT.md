# Project Knowledge

Lasting knowledge about this fork. Current progress lives in [HANDOFF.md](HANDOFF.md).

## Overview

ToRc is a CPU-first inference engine for mixture-of-experts language models, written in Rust by Rendeverance
(upstream: https://github.com/Rendeverance/ToRc). It serves an OpenAI-style API (`torc-server`) and is tuned for
Snapdragon X machines, where it also uses the Hexagon NPU for reading prompts and the Adreno GPU for part of long
prompts' attention. Upstream's own docs (README.md, GUIDE.md, SPEC.md, SWITCHES.md, CONTRIBUTING.md) describe the
engine in depth.

This fork (https://github.com/nikunjsingh93/ToRc) exists to run ToRc as a local coding backend for chat/agent apps
(JoltDesk) on a Snapdragon X2 Elite Extreme laptop (Windows 11 ARM64, 48 GB), and adds what that needed:

- tool calls streamed while the model writes them (chat completions API, Qwen-format models);
- the model unloaded after an idle time and loaded again on the next request (`TORC_IDLE_UNLOAD`);
- a configurable reply limit for requests that send no `max_tokens` (`TORC_MAX_TOKENS`).
- images in chat requests for Qwen3.6-35B-A3B (`TORC_MMPROJ`; see VISION.md).
- Inkling 2 Mini (`inkling2`, models/inkling) and the NVFP4 quant type; see HANDOFF.md.
- PrismML's Hadamard-folded weights (`prism.hadamard.*`, Ternary Bonsai 2.5 27B Q2_0): `layers/hadamard.rs`
  transforms each folded matmul's quantised input; the f32 rows (`xn`) stay in the primal basis. A faster Q2_0
  decode kernel came with it.

## Technology Stack

For JoltDesk's live prompt counter, `TORC_PROMPT_PROGRESS=1` adds llama.cpp-style `prompt_progress` events to
streaming chat completions for Inkling and Qwen. The completed count includes the cached prefix. The Qwen engine
reports only the initial prompt, so resuming after a thinking cap cannot restart the counter. File metrics remain
available independently through `TORC_METRICS`.

The separate `codex/upstream-joltdesk` worktree starts from upstream v0.1.9. Its Inkling IQ4_NL build keeps
upstream's shared attention and int8 KV cache. JoltDesk features are opt-in on that branch through
`TORC_PROMPT_PROGRESS`, `TORC_INKLING_STREAM_CALLS`, `TORC_QWEN_STREAM_CALLS`, `TORC_MMPROJ`, and
`TORC_THINK_BUDGETS`. An explicit `thinking_budget_tokens` supplies the request's hard reasoning cap.
Inkling vision is single-machine and disables on-disk chat snapshots while its projector is loaded.

- Language: Rust, edition 2024, Cargo workspace (`hwscan`, `format`, `kernels`, `model`). The desktop app
  (`desktop/`, Tauri + `ui/renderer/` web page) is a separate workspace and is not built or changed by this fork.
- Windows ARM64 build: MSVC toolchain (`stable-aarch64-pc-windows-msvc`) with Visual Studio Build Tools and their
  ARM64 C++ component (`Microsoft.VisualStudio.Component.VC.Tools.ARM64`).
- GPU tier: `wgpu` (Vulkan), behind the `torc-model/gpu` feature (the release zips are built with it).
- NPU tier: loads a ggml build with the Hexagon backend at run time (from Qualcomm's GenieX CLI); not linked.
- Key crates: image (png + jpeg only, for vision), serde_json (with `preserve_order`: tool-call argument objects keep the model's order), rayon, memmap2,
  blake3, wgpu.

## Project Structure

- `model/src/bin/torc-server.rs` - the HTTP server (one request at a time) and, in this fork, the idle-unload
  supervisor and the streamed tool-call chunks.
- `model/src/chat/serve.rs` - the `Serve` trait every model family implements; this fork adds `CallPiece` and
  `Serve::reply_calls`.
- `model/src/chat/api/` - request parsing for the three APIs (chat completions in `mod.rs`, Anthropic messages,
  OpenAI Responses) and their stream writers.
- `model/src/chat/format.rs` - shared prompt/tool helpers (`props`, `value`, and this fork's `is_text`).
- `model/src/models/qwen/` - the engine most models run on: `serve.rs` (the generation loop, `run_seq`) and
  `chat.rs` (Qwen3.5/3.6 prompt format and tool-call reader `read`; this fork's `args_so_far` / `CallStream`).
- `model/src/models/{gemma,gptoss,glm,lfm2,ernie,moonlight}` - other families.
- `model/src/models/qwen/vision.rs` - this fork's vision tower, image ids and M-RoPE positions (see Architecture).
- `kernels/src/switches.rs` - the only way to read `TORC_*` switches; `model/tests/switches.rs` fails if
  `SWITCHES.md` and the code disagree.

## Architecture

- `torc-server <model.torc> [port] [threads|auto] [ctx] [name]` loads one model and serves it on 127.0.0.1 (unless
  `TORC_HOST`), one connection at a time. Each family answers through `Serve`; the server writes the replies in the
  shape of the API they came by.
- Generation (qwen `run_seq`): tokens are decoded one at a time (with MTP drafting); text goes out through
  `emit(reasoning, text)`; tokens between `<tool_call>` and `</tool_call>` are collected as a call body and parsed
  after the reply by the family's `read`.
- Fork addition - streamed tool calls: on `<tool_call>` the loop starts a `CallStream`; after each token it re-reads
  the body so far with `args_so_far`, which builds the longest prefix of the finished arguments' JSON
  (`Value::Object(args).to_string()`) that is certain, and hands the new part to `Serve::reply_calls`' callback.
  torc-server sends llama-server-style chunks: `{"index","id":"call_N","type":"function","function":{"name",
  "arguments":""}}`, then `{"index","function":{"arguments":piece}}`. At the end it sends only what the finished calls
  add to what was streamed (normally nothing), and a whole call that was not streamed.
- Fork addition - idle unload: with `TORC_IDLE_UNLOAD=N`, torc-server becomes a supervisor. It listens on the port,
  answers `/health` and `/v1/models` itself while no model is loaded, and on a request that needs the model starts a
  child `torc-server` (same args, a free local port, `TORC_SUPERVISED=1`, `TORC_HOST=127.0.0.1`, no API key), waits
  for its `/health`, and relays the raw request and reply. After N seconds without a model request it kills the child.
  On Windows the child is assigned to a kill-on-job-close job object, so it dies with the supervisor however that ends.
- Fork addition - `TORC_MAX_TOKENS`: `api::default_max()` replaces the fixed 4096 for requests without a limit, in
  all three APIs.
- Fork addition - vision (`TORC_MMPROJ=<mmproj.gguf>`, `model/src/models/qwen/vision.rs`): the tower is the model's
  `qwen3vl_merger` projector (27-block ViT, 2-D RoPE, 2 x 2 merger, outputs d_model-wide rows). An image part in a
  request becomes the chat template's `<|vision_start|><|image_pad|><|vision_end|>` in the prompt text (only while the
  tower is loaded: `content_text` checks `vision::enabled()`); `run_seq` expands the pad token into one id per row. Row
  ids have the top bit set and carry a hash of the image plus the row number, so prompt reuse (which compares ids) tells
  images apart; `std_embed` swaps such an id for its encoded row (registry of the last 32 images; `embed` encodes each
  distinct image once). The language model's attention layers get interleaved M-RoPE positions through
  `vision::rope_slot(slot)`: a slot map built by `set_positions(ids)` at the start of each request gives each slot a
  (time, height, width) triple (text: all equal to slot + a running delta; image rows: grid; after an image the text
  continues from base + max(rows, cols)); with no image in the sequence it is exactly the old `rope_row`. The MTP block
  sees row ids as the pad token. Images cost about 1.2 s (small) to 3.9 s (558 rows) to encode, once per image.

## Development Commands

Run from the repository root (PowerShell; `$env:USERPROFILE\.cargo\bin` must be on PATH):

- Build (as the launchers use it): `cargo build --release --workspace --features torc-model/gpu`
  (output: `target\release\torc-server.exe` and the other tools).
- Tests: `cargo test --release -p torc-model --lib --features gpu`, `cargo test --release -p torc-model --test
  switches`, `cargo test --release -p torc-model --bin torc-server --features gpu`. The full upstream suite is
  `cargo test --release`.
- Format: `cargo fmt --all` (CI runs `cargo fmt --all -- --check`).
- Lint: `cargo clippy --release --workspace --features torc-model/gpu --all-targets -- -D warnings`
  (see the pitfall about the toolchain below).
- Updating from upstream: `git fetch upstream`, fast-forward or merge `upstream/main` into `main`, then rebase
  `custom` onto `main` and rebuild.

## Important Decisions

- Branches: `main` mirrors upstream exactly; all fork work is on `custom`. Keeps upstream merges clean.
- Every addition is off by default behind a documented switch, as upstream's CONTRIBUTING.md requires, so the fork's
  build behaves like upstream unless the switches are set. `TORC_MAX_TOKENS` keeps upstream's 4096 default.
- Idle unload ends a whole process instead of dropping the model inside the server: only a process exit is sure to
  give back everything, including NPU driver buffers and large-page memory held in statics.
- Streaming re-parses the whole body after each token (quadratic in the body's length) instead of an incremental
  parser: it reuses the exact rules of `read`/`value`, so the streamed pieces always join to the finished arguments.
  Measured fast enough (a ~2 KB call streamed in 552 pieces with no visible slowdown).
- Text arguments (schema type string, or no schema) stream character by character; other types are sent whole when
  their `</parameter>` arrives, because `value` parses them as JSON only then.
- Only the chat completions API streams calls; Anthropic messages and OpenAI Responses still send calls at the end
  (`reply_calls` has a default that ignores the callback). Only the Qwen chat format streams; GLM, LFM2, ERNIE and
  Moonlight formats do not.
- The fork's agent instructions are appended to upstream's `AGENTS.md` (not a rewrite) to keep merges simple.
- PrismML's Hadamard transform (`layers/hadamard.rs`) has no switch: it turns on only for a file with
  `prism.hadamard.*` metadata, which is useless without it, so other files behave exactly as before. It is applied
  where each folded weight's input is quantised (one global, set at load: one model per process), and load refuses a
  file whose folded-weight list differs from the weights on the transformed paths, rather than serve wrong output.
- Q2_0 decode (`q2_0_matmul`, one vector) runs 2 rows a pass with a 768-byte software prefetch. In cache the 4-row
  pass was fastest, but from DRAM it read too many streams per core (82 vs ~100 GB/s); prompts (several vectors) keep
  the unpack-once `q2_0_dotv`, because the deinterleaved-activation layout is slower there. Both give the same bits.

## Known Issues and Pitfalls

- Clippy with `-D warnings` fails on this machine's newer toolchain (rustc 1.100) because of lints in upstream code
  (`manual_is_multiple_of` in kernels; collapsible-if, `map_or`, range patterns and a redundant guard in `moe.rs`,
  `repack.rs`, `weights.rs`, `gpu.rs`). None are in files the fork changed. Upstream's CI presumably uses an older
  clippy. Don't "fix" upstream files for this in the fork unless upstreaming the fix.
- GitHub CI's Windows job runs Clippy for x64, where the NEON-only lints above do not apply; reproduce it here with
  `cargo clippy --release --workspace --all-targets --target x86_64-pc-windows-msvc -- -D warnings` (after
  `rustup target add x86_64-pc-windows-msvc`). `cargo test --release --workspace --target x86_64-pc-windows-msvc` runs
  the x64 tests under Windows' emulation, which is what the Linux and sanitizer jobs check. CI also fails on any
  comment line over 120 bytes (its awk counts bytes, so non-ASCII characters count more than once).
- `kernels/tests/parity.rs` lists the NEON-only types in `TYPES` on every target (their reference dequantisers are
  tested everywhere); `NEON_ONLY` skips them in the kernel tests off Arm64.
- A duplicate parameter name in one call, or a call cut off by `max_tokens` inside a parameter, can make the streamed
  arguments differ from the finished ones; the server then logs a warning and sends nothing more for that call.
- The NPU tier fails with `cannot load ...\GenieX CLI\llama_cpp\ggml.dll (error 126)` unless Qualcomm's GenieX CLI is
  installed with its installer (`geniex-cli-setup-windows-arm64-*.exe`). Copying the libraries from the GenieX
  "bench" zip into that folder and adding it to PATH was not enough (ToRc loads with LOAD_LIBRARY_SEARCH flags, which
  ignore PATH); the cause was not pinned down. The installer made it work.
- `TORC_MTP_FILE` must name a file, not a folder, and is only read when the model file has no MTP layer of its own.
  bartowski's Qwen3.6-35B Q4_0 GGUF already contains it (`blk.40.nextn.*`).
- Upstream torc-server's default reply limit is 4096 tokens including thinking; clients that send no `max_tokens`
  get cut off. Set `TORC_MAX_TOKENS`.
- torc-server serves one conversation at a time.
- Vision limits: data: URIs only (no http(s) image URLs), PNG and JPEG only, no two-machine pipeline, chats with images
  are not saved to disk, the registry keeps the last 32 images (see HANDOFF.md, Known Issues).
- Two copies of the 35B (about 22-26 GB each with the NPU) do not fit in 48 GB with Windows; run one ToRc server at a
  time and close the desktop app's model before starting a launcher.
- Inkling 2 drafts: checking k guesses reads the experts of k + 1 tokens (128 experts, 8 each), so a check of 8 costs
  ~3 steps; drafting only pays with the confidence cutoff (`TORC_MTP_PMIN`). Keep blocks under `TILE_MIN` (16) on the
  row-at-a-time paths, or drafted greedy replies stop matching undrafted ones.
- Inkling 2 GPU kernel: workgroup memory rows must be padded (33 vec4) or bank conflicts halve its speed.
- Inkling 2: the shared MoE code got `situ`, `gu_scale` and `ff_real` on MoeLayer (all off for other models). Its
  tests that touch the pool must hold `pool::one_caller()`, or the parallel test run crashes (STATUS_STACK_BUFFER_OVERRUN).
  The experts' padded rows (1152 -> 1280) are skipped when reading gate/up (`mats_trimmed`), worth ~7% of generation.
- PowerShell 5.1 pipes add a BOM when piping text to native commands such as `ssh`; write scripts to files instead.
- Dense models are slow on this laptop whatever the quant: every token reads all the weights. Ternary Bonsai 2.5 27B
  (7.5 GB read per token) wrote ~10 tok/s and read prompts at ~16 tok/s, against ~70 / ~240 for Ornith 35B-A3B. A
  Q4 dense 27B (~16-17 GB per token) should write ~6-7 tok/s (estimate, not measured). Prefer MoE models for agents.
- The Hadamard-folded path keeps the NPU off and is CPU only; the Bonsai MTP file, `PTQ1_0`/`PQ2_0` types and its
  vision tower are not supported. Its prompt reading is compute-bound in the multi-vector Q2_0 kernel.
- Benchmarks on this machine vary a lot between runs (the same build gave 6.9 and 10.9 tok/s): compare variants in
  interleaved runs, never one run each.

## Conventions

- Read switches only through `crate::switches`; list every new one in `SWITCHES.md` (the test enforces it).
- Comments explain what the code does and why; no dates, benchmark numbers or bug stories in comments.
- `cargo fmt` with the repo's `rustfmt.toml` (max width 120); keep comment lines within 120 columns.
- Tests next to the code (`#[cfg(test)]`); pin prompt formats byte for byte.
- Commit messages: a short summary line, then what changed and why.

## Local Setup (this machine)

The active Inkling and Ornith launchers now use the upstream-based `codex/upstream-joltdesk` server at
`target/upstream-v019/target/release/torc-server.exe`. Inkling uses `Inkling-2-Mini-IQ4_NL.torc` on 8085,
and Ornith uses `Ornith-1.5-35B-Q4_K_M.torc` on 8084. Both are in their respective `Documents/Models`
folders with their vision projectors. The launchers enable prompt counts, streamed tool calls and reasoning
limits at 128K context. The older launch configuration notes below describe the custom fork's setup.

- Launchers outside the repo (`%USERPROFILE%\Documents\Models\Start ToRc Qwen3.6-35B (fast).bat` on port 8081,
  `Start ToRc Qwen3.8-27B.bat` on port 8082) run `target\release\torc-server.exe` from this repo with
  `TORC_NPU=1`, `TORC_GPU_ATTN=1`, `TORC_WARM=wait`, `TORC_MAX_TOKENS=32768`, `TORC_IDLE_UNLOAD=600`. Rebuilding
  updates what they run. To turn vision on, add to the 35B launcher:
  `set "TORC_MMPROJ=%USERPROFILE%\Documents\Models\Qwen3.6-35B\mmproj-Qwen3.6-35B-A3B-BF16.gguf"` (the mmproj is from
  lmstudio-community/Qwen3.6-35B-A3B-GGUF). Both launchers now set `TORC_MMPROJ` (the 27B uses
  `Qwen3.8-27Bmmproj-Qwen3.8-27B-F16.gguf`; remove the line to turn images off).
- Flash Next (Qwen3.8 Flash Next UD-IQ3_XXS, 82 GiB) was run here on port 8083 and **removed on 2026-11-20**: its model, MTP
  file and launcher are deleted, as too heavy for this 48 GB laptop (the experts page from disk, a first request took about
  3 minutes to load, and an agent app's first prompt took several minutes more). The fork's IQ3_XXS, IQ2_S and Q2_0
  kernels and the opt-in one-machine MTP (`TORC_MTP` + `TORC_MTP_FILE`) stay in the code. To bring it back: download the
  GGUF and its MTP GGUF, convert both with `torc convert-gguf`, and use the settings and numbers in HANDOFF.md.
- Inkling 2 Mini (`Start ToRc Inkling-2-Mini.bat`, port 8085): arch `inkling2`, its own forward pass in
  `model/src/models/inkling/`, NVFP4 experts (this fork's Arm64 kernels, SDOT and SMMLA). The launcher turns on the
  DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.torc`), vision (`mmproj-BF16.gguf`), the NPU and GPU attention. About
  22-23 tokens/s writing with drafts (17-20 without), 85-93 reading; see HANDOFF.md. Source GGUFs stay in the Hugging
  Face cache (`unsloth/Inkling-2-Mini-GGUF`, now in mainline's `inkling2_loop` layout, which ToRc reads as well as the
  first one); the F16 mmproj sits next to the model.
- Ornith 1.5 35B (`Start ToRc Ornith-1.5-35B.bat`, port 8084): qwen35moe like the Qwen3.6 35B, Q4_K_M converted to `Documents\Models\Ornith-1.5-35B\Ornith-1.5-35B-Q4_K_M.torc` (20 GiB, both checks pass), with its BF16 mmproj for images. Tested live: 391 correct, an invoice image read fully with the right colours; MTP drafts on by default; about 68 tokens/s writing text, 60 with an image, no long-prompt timing taken.
- Models are converted `.torc` files, each in its own folder under `%USERPROFILE%\Documents\Models\<model name>\` together
  with its mmproj GGUF (moved there from the upstream app's `models` folder on 2026-11-19; the vision projector stays a GGUF,
  ToRc reads it directly). The llama.cpp launchers and the other GGUFs were deleted. Auto-tune results live in
  `%LOCALAPPDATA%\torc\tune`.
- Measured on this machine (8.4K-token coding prompt, server timings): 35B Q4_0 with NPU + GPU + MTP read about
  418 tok/s and wrote 69-82 tok/s, against llama.cpp b12119 CPU at 148.5 / 26.8 on the Q4_K_M file. Q4_0 lets the
  NPU take far more work than Q4_K_M (896 MiB vs 205 MiB of dense products).
