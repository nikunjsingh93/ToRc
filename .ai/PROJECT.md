# Project Knowledge

Lasting knowledge about this fork. Current progress is in [HANDOFF.md](HANDOFF.md). Older notes from the deleted
`custom` branch are in [archive/](archive/).

## Overview

ToRc is a CPU-first inference engine for mixture-of-experts language models, written in Rust by Rendeverance
(upstream: https://github.com/Rendeverance/ToRc). `torc-server` serves OpenAI-, Anthropic- and Responses-style APIs.
Upstream's README.md, GUIDE.md, SPEC.md, SWITCHES.md, AUTOTUNE.md and CONTRIBUTING.md describe the engine.

This fork (https://github.com/nikunjsingh93/ToRc) runs ToRc as the local backend for JoltDesk on a Snapdragon X2 Elite
Extreme laptop (Windows 11 ARM64, 48 GB). **The working branch is `codex/upstream-joltdesk`**: upstream v0.1.12 combined with the JoltDesk features and Qwen4/Inkling image support. It lives in a git worktree at
`target/upstream-v019/` inside the main checkout; the fork's `main` on GitHub is kept equal to it (fast-forwarded after each push), while the local `main` in the main checkout is stale (upstream v0.1.5).
The earlier `custom` branch (own Inkling code, Ternary Bonsai/Hadamard, NVFP4) was deleted on 2026-12-02; see the
HANDOFF for where it survives.

## Branch contents (verified from git history)

The fork additions began on upstream v0.1.9 (`ae9cd53`); they were ported onto v0.1.12 in merge `928ba96`:

- `31964c9` JoltDesk features, all opt-in: `TORC_PROMPT_PROGRESS` (llama.cpp-style `prompt_progress` events),
  `TORC_INKLING_STREAM_CALLS` / `TORC_QWEN_STREAM_CALLS` (tool-call arguments streamed while written),
  `TORC_MMPROJ` (pictures for Inkling and Qwen), `TORC_THINK_BUDGETS` (`thinking_budget_tokens` as a hard reasoning cap).
- `2b481a8`, `360fe6f` docs and CI/x64 vision-build fixes.
- `d3f3e0f` `TORC_INK_CACHE_CHECKPOINTS=1`: reuse earlier Inkling prompt blocks after a tail edit.
- `6cc8381` `TORC_CACHE_TAIL` and `TORC_CACHE_TRACE`: reuse an earlier Qwen prompt checkpoint after tail edits.
- Auto-tune from v0.1.10: `ce2d72a`, `629cf9d`, `bc88ac5`, `0c2dfbf`, `59296cb`, `25c9448`, `a10d21e`, `38735c7`
  (torc-tune drives Inkling 2, Gemma 4 and gpt-oss; Inkling reads the tuned block).
- `aca0d51`, `04edab6` Qwen4-35B-A3B (arch `qwen4exp`): tokenizer rule, chat format, merged tensors, f32 router,
  image input; router entry and launcher.

The v0.1.12 merge includes upstream Qwen vision, Ling 3.0, Inkling GPU shared int8 cache and two-machine tuning UI.

## Structure and architecture

- Rust 2024, Cargo workspace `hwscan`, `format`, `kernels`, `model`; the desktop app (`desktop/`, `ui/`) is not built here.
- `model/src/bin/torc-server.rs` the server; `model/src/chat/` request parsing and stream writers for the three APIs;
  `model/src/models/<family>/` one engine per family (qwen, inkling, gemma, gptoss, glm, lfm2, ernie, moonlight).
- Qwen uses upstream `model/src/vision/` with Qwen4 hyper-connection image, M-RoPE and n-gram handling. Inkling uses
  `models/inkling/vision.rs` and `legacy_vision.rs`. Image-bearing Qwen requests clear prior prompt checkpoints.
- `model/src/runtime/tune.rs` and `torc-tune` measure per-model settings (prompt block size, pinning, reply threads)
  and store them per machine and model in `%LOCALAPPDATA%\torc\tune\<machine>\<model>.json`; the server reads them at
  start. An environment variable always wins over a tuned value.
- Switches are read only through `kernels/src/switches.rs`; `model/tests/switches.rs` fails if SWITCHES.md and code differ.

## Qwen4-35B-A3B

- Same architecture name as Qwen3.8 Flash Next (`qwen4exp`). What Qwen4's files do differently: the tokenizer sends a
  whole word that is a token as that token; `models/qwen/chat.rs::prompt4` writes the release template; the converter
  splits fused GGUF tensors, and the router is F32.
- Images use the same `qwen3vl_merger` tower as Qwen3.5. Particular to hyper-connections: image rows enter the streams
  as embeddings, the n-gram lookup hashes them as `ple.image_token_id`, and the QSA indexer takes the images' M-RoPE
  positions.
- To check a change against llama.cpp, compare perplexity on the same token ids (all-position logits from `torc-run
  dump=` against a small program on llama.cpp's DLLs). Exact logprobs differ between the two engines even when both
  are right, so they are a poor test. Use a text past 2,048 tokens too, or sparse attention is never exercised.
- Source files used: `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_M and `mmproj-F16.gguf`.

## One-port router

JoltDesk reaches the models through one local router. Its files are in `tools/one-port/`; what it does and how to set
it up on a new PC is in [ROUTER.md](ROUTER.md).

## Development commands

Run from `target/upstream-v019` (PowerShell, `%USERPROFILE%\.cargo\bin` on PATH):

- Build (what the launchers run): `cargo build --release --workspace --features torc-model/gpu`
  (output `target\release\torc-server.exe`, `torc-tune.exe`). Without the feature the GPU tier is left out.
- Tests: `cargo test --release --workspace -- --test-threads=1` passed on 2026-12-07 (localhost access required).
- Format: `cargo fmt --all`; CI runs `cargo fmt --all -- --check`, Clippy `-D warnings`, and fails any comment line over
  120 bytes.
- Tune a model: `torc-tune <model.torc> auto <ctx>` (ten minutes to most of an hour; keep the machine idle).
- Compare against old behaviour: `TORC_PIN=1` forces pinned threads.

## Decisions

- Use upstream v0.1.12 as the base and port the fork additions on top; test both model families after merges.
- Every fork addition stays off by default behind a documented switch (upstream's CONTRIBUTING rule); support for
  a new model's files is not a switch.
- Docs: upstream's `AGENTS.md` is kept as written; the fork's own section is the last one.
- qwen4exp: a router stored in F32 (Qwen4) is multiplied in f32; a BF16 one (Flash Next) is left as it was. Drafting
  stays off for the architecture: a batched verify pass costs more than its accepted drafts save.

## Pitfalls

- Inkling vision has separate ARM and non-ARM paths: after changes, run x86 checks as well as ARM checks.
- Upstream and fork changes overlap in chat, vision and server paths. Preserve upstream fixes while testing the fork's Qwen4 and Inkling image paths, progress, tool streaming, reasoning limits and checkpoints.
- Tune files are per machine and not in git; a new machine or a kernel change needs a new tune.
- Benchmarks here are noisy; compare variants in interleaved runs (A B B A), never one run each.
- Whenever changing ToRc, check prompt-cache reuse for affected models and fix regressions. Test growing conversations
  and tool-result turns when prompts, tools, serving or the router change; keep permission changes correct.
- JoltDesk appends `<bolt_permission_state>` only to the outgoing last message; it disappears from that message on
  the next turn. Qwen with `TORC_CACHE_TAIL` and Inkling with `TORC_INK_CACHE_CHECKPOINTS` save before the note,
  backing up two tokens at the boundary and verifying the exact prefix before reuse. Flash Next uses llama.cpp.
- One server and one model in RAM at a time on this 48 GB laptop; the one-port router swaps them.
- A launcher that sets `TORC_DECODE_THREADS` wins over a tuned value; measure again before copying it to a new model.
- PowerShell 5.1 adds a BOM when piping text to native commands; write scripts to files.
- Do not put keys or passwords in these files.

## Conventions

- New behaviour off by default behind a `TORC_*` switch listed in SWITCHES.md; comments say what and why, no dates or
  benchmark numbers; lines within 120 columns; tests next to the code; commit message: short summary, then what and why.
