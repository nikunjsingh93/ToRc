# Project Knowledge

Lasting knowledge about this fork. Current progress is in [HANDOFF.md](HANDOFF.md). Older notes from the deleted
`custom` branch are in [archive/](archive/).

## Overview

ToRc is a CPU-first inference engine for mixture-of-experts language models, written in Rust by Rendeverance
(upstream: https://github.com/Rendeverance/ToRc). `torc-server` serves OpenAI-, Anthropic- and Responses-style APIs.
Upstream's README.md, GUIDE.md, SPEC.md, SWITCHES.md, AUTOTUNE.md and CONTRIBUTING.md describe the engine.

This fork (https://github.com/nikunjsingh93/ToRc) runs ToRc as the local backend for JoltDesk on a Snapdragon X2 Elite
Extreme laptop (Windows 11 ARM64, 48 GB). **The working branch is `codex/upstream-joltdesk`**: upstream v0.1.9 plus the
JoltDesk features below, plus the Auto-tune commits cherry-picked from v0.1.10. It lives in a git worktree at
`target/upstream-v019/` inside the main checkout; the fork's `main` on GitHub is kept equal to it (fast-forwarded after each push), while the local `main` in the main checkout is stale (upstream v0.1.5).
The earlier `custom` branch (own Inkling code, Ternary Bonsai/Hadamard, NVFP4) was deleted on 2026-12-02; see the
HANDOFF for where it survives.

## Branch contents (verified from git history)

On top of upstream v0.1.9 (`ae9cd53`):

- `31964c9` JoltDesk features, all opt-in: `TORC_PROMPT_PROGRESS` (llama.cpp-style `prompt_progress` events),
  `TORC_INKLING_STREAM_CALLS` / `TORC_QWEN_STREAM_CALLS` (tool-call arguments streamed while written),
  `TORC_MMPROJ` (pictures for Inkling and Qwen), `TORC_THINK_BUDGETS` (`thinking_budget_tokens` as a hard reasoning cap).
- `2b481a8`, `360fe6f` docs and CI/x64 vision-build fixes.
- `d3f3e0f` `TORC_INK_CACHE_CHECKPOINTS=1`: reuse earlier Inkling prompt blocks after a tail edit.
- `6cc8381` `TORC_CACHE_TAIL` and `TORC_CACHE_TRACE`: reuse an earlier Qwen prompt checkpoint after tail edits.
- Auto-tune from v0.1.10: `ce2d72a`, `629cf9d`, `bc88ac5`, `0c2dfbf`, `59296cb`, `25c9448`, `a10d21e`, `38735c7`
  (torc-tune drives Inkling 2, Gemma 4 and gpt-oss; Inkling reads the tuned block).

Not taken from v0.1.10: its Qwen vision (this branch has its own, below), Ling 3.0, Inkling's GPU shared int8 cache,
the new UI text for two-machine tuning.

## Structure and architecture

- Rust 2024, Cargo workspace `hwscan`, `format`, `kernels`, `model`; the desktop app (`desktop/`, `ui/`) is not built here.
- `model/src/bin/torc-server.rs` the server; `model/src/chat/` request parsing and stream writers for the three APIs;
  `model/src/models/<family>/` one engine per family (qwen, inkling, gemma, gptoss, glm, lfm2, ernie, moonlight).
- Vision on this branch is its own code: `models/qwen/vision.rs` (about 1,000 lines) and `models/inkling/vision.rs`.
  Upstream's v0.1.10 vision is a different layout (`model/src/vision/`); the two collide (see Pitfalls).
- `model/src/runtime/tune.rs` and `torc-tune` measure per-model settings (prompt block size, pinning, reply threads)
  and store them per machine and model in `%LOCALAPPDATA%\torc\tune\<machine>\<model>.json`; the server reads them at
  start. An environment variable always wins over a tuned value.
- Switches are read only through `kernels/src/switches.rs`; `model/tests/switches.rs` fails if SWITCHES.md and code differ.

## One-port router

JoltDesk reaches the models through one local router. Its files are in `tools/one-port/`; what it does and how to set
it up on a new PC is in [ROUTER.md](ROUTER.md).

## Development commands

Run from `target/upstream-v019` (PowerShell, `%USERPROFILE%\.cargo\bin` on PATH):

- Build (what the launchers run): `cargo build --release --bins -p torc-model`
  (output `target\release\torc-server.exe`, `torc-tune.exe`). CI and releases also use `--features torc-model/gpu`.
- Tests: `cargo test --release -p torc-model` (last result: 100 passed, 8 ignored).
- Format: `cargo fmt --all`; CI runs `cargo fmt --all -- --check`, Clippy `-D warnings`, and fails any comment line over
  120 bytes.
- Tune a model: `torc-tune <model.torc> auto <ctx>` (ten minutes to most of an hour; keep the machine idle).
- Compare against old behaviour: `TORC_PIN=1` forces pinned threads.

## Decisions

- Cherry-pick, do not merge, upstream releases while this branch carries its own vision code: the v0.1.10 merge conflicted in
  eight files (below). Take release changes that matter for speed, one commit at a time.
- Every fork addition stays off by default behind a documented switch (upstream's CONTRIBUTING rule).
- Docs: upstream's `AGENTS.md` is kept as written; the fork's own section is the last one.
- qwen4exp: a router stored in F32 (Qwen4) is multiplied in f32; a BF16 one (Flash Next) is left as it was. Drafting
  stays off for the architecture: a batched verify pass costs more than its accepted drafts save.

## Pitfalls

- A full merge of upstream `v0.1.10` conflicts in `torc-server.rs`, `chat/api/anthropic.rs`, `chat/format.rs`,
  `layers/attn.rs`, `inkling/serve.rs` and `qwen/{chat,forward,serve}.rs`, all where the two vision implementations
  meet (`vision::rope_slot` against upstream's `rope_pos`, `vision::expand` against `apply_images`).
- Tune files are per machine and not in git; a new machine or a kernel change needs a new tune.
- Benchmarks here are noisy; compare variants in interleaved runs (A B B A), never one run each.
- One server and one model in RAM at a time on this 48 GB laptop; the one-port router swaps them.
- PowerShell 5.1 adds a BOM when piping text to native commands; write scripts to files.
- Do not put keys or passwords in these files.

## Conventions

- New behaviour off by default behind a `TORC_*` switch listed in SWITCHES.md; comments say what and why, no dates or
  benchmark numbers; lines within 120 columns; tests next to the code; commit message: short summary, then what and why.
