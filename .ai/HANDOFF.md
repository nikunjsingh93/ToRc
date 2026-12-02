# Development Handoff

## Last Updated

- 2026-12-02 (Claude Code): upstream v0.1.10 (1 Dec) reviewed. Only its Auto-tune work speeds Inkling, so it was
  cherry-picked onto `codex/upstream-joltdesk` (not merged: the full merge collided with this branch's own Inkling and
  Qwen vision code in torc-server.rs, chat/api/anthropic.rs, chat/format.rs, layers/attn.rs, inkling/serve.rs and
  qwen/{chat,forward,serve}.rs). Picked: 033a927, a61f9ff, 76676ac, 2b15c3b, 6d875f9, 4a7831a, bf818d7, 3096685
  (torc-tune drives Inkling, Gemma 4 and gpt-oss; Inkling reads the tuned block). The one conflict, inkling/serve.rs,
  kept this branch's vision and cache checkpoints and took upstream's `crate::tune::block()`; `ui/renderer/load.js`
  kept ours (the new text needs two-machine code not picked). NOT taken: Qwen vision, Ling 3.0, the Inkling GPU shared
  int8 cache and other 0.1.10 changes. Build and `torc-model` tests pass (100, 8 ignored).
  Ran `torc-tune` on Inkling-2-Mini-IQ4_NL.torc (auto threads, ctx 131072): block 512 kept; pinning OFF chosen
  (tune: read 107 -> 129, write 18.9 -> 22.3 tok/s). The tune file is in `%LOCALAPPDATA%	orc	une\e8ea194d22a415ac\`
  and every launcher reads it automatically (not in git; rerun torc-tune on a new machine). Real-server A B B A
  (700 random words, ~1.8k tokens, 128 reply tokens): prompt 13.6 s pinned -> 11.0 s tuned (~20% faster reading),
  writing ~20 -> ~22.5 tok/s (~12%). `TORC_PIN=1` forces the old behaviour.
  The one-port router (`Documents/Models/one-port/router.py`, port 8080) starts each model's launcher; both launchers
  run `target/upstream-v019/target/release/torc-server.exe`, so they already use this build.
  The `custom` branch was deleted (local and origin) at the user's request; its last commit is kept as the local tag
  `custom-final` (48cab03). Its .ai docs and the fork section of AGENTS.md were copied to this branch. The fork's
  Bonsai Hadamard/Q2_0 kernel and its own Inkling work live only in that tag, not on this branch.

- 2026-11-29 (Claude Code): fixed the failing GitHub CI on `custom` (it had also failed on `main` and
  `codex/upstream-joltdesk` at `6cc8381`, so it is older than today's commits). Windows: nine x64 Clippy lints
  (`is_multiple_of`, `then_some`) in inkling.rs, dspark.rs and qwen/vision.rs, plus a precedence lint in parity.rs.
  Linux and sanitizer: the IQ2_S, IQ3_XXS and Q2_0 dequantiser tests panicked off Arm64 because their types were
  missing from `TYPES` there. Also wrapped 18 comment lines over 120 bytes that the width step would have rejected.
  Checked here: x64 Clippy `-D warnings` clean, x64 tests (under emulation) and Arm64 tests pass, the gnullvm check
  and the x64 GPU-feature build compile, fmt clean. The same fixes are not yet on `main` / `codex/upstream-joltdesk`.

- 2026-11-29 (Claude Code): Ternary Bonsai 2.5 27B (prism-ml `Ternary-Bonsai-2.5-27B-Q2_0.gguf`, dense `qwen35`,
  every large matrix Q2_0) now runs on ToRc. Its weights are Hadamard-folded (`prism.hadamard.*` metadata, as
  llama.cpp PR 29600): new `model/src/layers/hadamard.rs` applies signs + normalised block-1024 FWHT to each folded
  matmul's input where it is quantised (norm rows in `forward.rs`, ffn_down in `moe.rs`, attn_output in `attn.rs`,
  ssm_out with the tiled-to-grouped V-head permutation in `rec.rs`), and the inverse after the embedding lookup.
  `xn` stays primal for the unfolded f32 ssm_alpha/beta. Load refuses a file that folds a different set of weights;
  the NPU tier is skipped for folded files. Decode's fused ssm_out sweep is bypassed and attn_output's sweep works
  in 1024-wide chunks when folded. No switch: it follows the file's metadata.
  Results (X2 Elite, 18 threads, CPU): coherent answers (France, a prime function, a summary of rec.rs). torc-run
  steady decode 6.44 tok/s (155 ms/token; 7.45 GB read per token at 48 GB/s; moe 95 ms, deltanet 39 ms); server
  5.5 tok/s on a 213-token reply; a 2,871-token prompt read at 17.2 tok/s then 5.05 tok/s decode. The bottleneck
  is the fork's Q2_0 NEON kernel (`kernels/src/platform/cpu/neon.rs` `q2_0_matmul`): compute-bound, far under memory
  bandwidth. Files: `Documents/Models/Ternary-Bonsai-2.5-27B/` (GGUF + converted 7.15 GiB `.torc`). Not compared
  numerically with llama.cpp (none installed). MTP file, PTQ1_0/PQ2_0 types and vision not supported.
  Follow-up the same day: decode speed-up, same bits. `q2_0_matmul` with one vector now takes fields out by shifts
  alone against activations deinterleaved by `vld4q_s8`, subtracts `Groups32::sums` instead of the per-weight -1,
  converts the fp16 scales with `fcvtl`, runs 2 rows a pass and prefetches 768 bytes ahead (4 rows a pass, or none,
  was slower from DRAM). Several vectors keep the old unpack-once path (`q2_0_dotv`); the new layout was slower there
  (58 vs 79 Gmac/s in cache). A temporary test showed the new kernel bit-identical to the old for nv 1..9; parity
  tests pass. `hadamard::fwht` was rewritten to vectorise and uses scratch buffers: the transform went from ~13 to
  ~3.5 ms per token. Results: torc-run steady decode 6.44 -> 10.1-10.9 tok/s (81 GB/s); server 213-token reply
  5.5 -> 9.0 tok/s, decode after the 2,871-token prompt 5.05 -> 9.2-9.8 tok/s; prompt read unchanged at ~16-17
  tok/s (174 s). The machine is noisy run to run (one 6.9 tok/s run of the same build), so compare interleaved runs.
  Launcher: `Documents/Models/Start ToRc Ternary-Bonsai-2.5-27B.bat` (port 8086, context 131072, name
  `bonsai-2.5-27b-torc`, TORC_WARM=wait, TORC_PROMPT_PROGRESS=1, TORC_CACHE_TAIL=512). It runs this repo's
  `target/release/torc-server.exe`, not upstream-v019 (which has no Hadamard support), so a rebuild here changes
  what it runs. Tested: health, /v1/models and a chat reply; about 7.9 GB RAM idle. The GGUF was deleted at the
  user's request (only the `.torc` is kept; re-download it from prism-ml to reconvert).
  Later the same day the user removed the model: the `.torc`, its folder and the launcher are deleted. The code
  (hadamard.rs, the Q2_0 decode kernel) is committed on `custom` and pushed; it is inert without a folded file.
  The other changes that were uncommitted in the tree are now committed on `custom` too, in two commits: Inkling's
  `inkling2_loop` layout, F16 projectors, Q8_0 float projections and opt-in streamed tool arguments
  (`TORC_INKLING_STREAM_CALLS`, see the 2026-11-26 entry), and the draft planner stall handling backported from
  upstream `0282ee8`. Workspace tests passed (27 suites) and fmt is clean before committing; nothing new was run live.
  Next, if Bonsai returns: prompt reading (the multi-vector Q2_0 path is compute-bound: try SMMLA/i8mm as nvfp4
  does), then a numerical check against stock llama.cpp b11556+. The user also asked about Qwen3.8 27B Q4: as a
  dense model it should write ~6-7 tok/s here (estimate); MoE models remain the recommendation.

- 2026-11-29 (Claude Code): Ornith again cached only its 2,415-token system prompt in JoltDesk because the
  upstream-based server never received `TORC_CACHE_TAIL`. Ported it with `TORC_CACHE_TRACE` (`6cc8381`, pushed to
  the fork's `codex/upstream-joltdesk` and `main`), rebuilt the GPU-feature release server in place and set
  `TORC_CACHE_TAIL=512` in the Ornith launcher. On 8084, an edited previous reply reused 5,118 of 5,634 tokens
  (`source=tail`, previously the 2,762-token system mark) and the answer changed RED to BLUE. An identical resend kept
  5,630. Release Clippy `-D warnings` and workspace tests passed. Log: `target/ornith-tail-port/`. Not yet checked on
  a real JoltDesk chat. The test server was stopped.

- 2026-11-28 (Codex): rebuilt the local upstream-based launcher server and enabled `TORC_INK_CACHE_CHECKPOINTS=1`
  in the Inkling BAT. Upstream kept only complete prompt marks, so a tail edit before the mark (or an identical
  resend needing fresh logits) could fall back to zero. The opt-in path retains local block marks and a mark
  before the final prompt token, keeping the existing ring overwrite checks. No change to the worker path.
  At port 8085, edited tail reuse went from 0 to 2,560 of 2,904 tokens, identical resend from 0 to 2,903, and a
  normal follow-up kept 2,904 of 2,920. SSE counters matched usage and answers were unchanged. Release build and
  workspace Clippy passed. Logs: `target/joltdesk-migration/inkling-cache-{before,after}.json`. Fix and setup docs
  pushed to the fork's `main` and `codex/upstream-joltdesk` at `d3f3e0f`.

- 2026-11-28 (Codex): GitHub CI for `codex/upstream-joltdesk` exposed a missing `kops` alias in Inkling
  vision's non-ARM fallback. Commit `360fe6f` calls `kernels::ops::dot_f32` directly and fixes Clippy
  divisibility lints and comment widths. Zenbook release workspace Clippy passed with `-D warnings`.
  Replacement GitHub Actions run `46216428792` passed Windows x64, Windows ARM, Linux and AddressSanitizer.

- 2026-11-28 (Codex): migrated both `Documents/Models` launchers to the upstream-based release server at
  `target/upstream-v019/target/release/torc-server.exe`. Inkling now uses IQ4_NL from its model folder, moved
  from `target/inkling-upstream-compare/`. Ornith retains Q4_K_M. Both retain their projectors and 128K context.
  The launcher configurations passed `/health`, `/v1/models`, and streamed chat on 8085 and 8084 respectively.
  Deleted the retired Inkling UD-Q4_K_M and DSpark files and six old server executables, freeing 17.42 GiB.
  Pushed `codex/upstream-joltdesk` to the fork at `2b481a8`, including setup docs. Older benchmark paths below
  describe the files at the time of testing. Logs for the migration are under `target/joltdesk-migration/`.

- 2026-11-28 (Codex): staged an upstream v0.1.9 JoltDesk port in the `target/upstream-v019` worktree on
  `codex/upstream-joltdesk` (`31964c9`). The release server has opt-in prompt progress, incremental tool calls, Inkling/Qwen
  vision, and reasoning budgets. Inkling keeps upstream's shared attention and int8 cache. Its first end-to-end
  API checks identified a red PNG after a four-token cap and streamed a valid tool call in nine deltas. The
  14,465-token fresh prompt read at 94.2 and generated at 19.3 tok/s with the final build. The existing
  launchers still use the custom build. See `target/upstream-joltdesk-checks/` for per-run JSON and logs.
  Ornith Q4_K_M on the same build read 244.3 and wrote 71.9 tok/s on the 3,379-token fixture, against
  243.4/70.7 on custom, with 3,375 tokens cached on both follow-ups. Ornith also identified the image after
  a four-token cap and produced a valid streamed tool call. Both builds had NPU/GPU and MTP enabled.
  Inkling's retained stage binaries wrote 18.3 with prompt progress, 18.7 after tool streaming, and 18.8
  after adding vision support (text requests). All prompt counters reached 14,465. The full build honored a
  128-token reasoning cap on that fixture and produced Kotlin, but the 2,048-token output limit cut off the file.
  At a 4,096-token limit, Inkling finished normally at 2,724 output tokens (18.9 tok/s), while Ornith hit the
  limit (59.9 tok/s, 14,264 input tokens for the same text). Both used exactly 128 reasoning tokens. Kotlin
  2.0.21 with Compose UI 1.7.4 and Material 3 1.3.0 compiled a smoke fixture. Inkling's unedited file lacked
  the `background` import. A separate copy compiled with that one import added. Ornith used nonexistent
  `OutlinedTextFieldColors`, declared a `Dp` constant and passed a nullable bearing to a non-null helper.
  No APK was built. Keep the current launchers for now. Candidate runtime switches are in its `SWITCHES.md`.
  `cargo test --offline --release --workspace --features torc-model/gpu` passed, 151 tests and 17 ignored.

- 2026-11-28 (Codex): long Inkling comparison used identical 14,465-token Android coding input, fresh prompt
  each run, 18 threads and 128K configured on AC. ABBA at 384 generated tokens: custom UD-Q4_K_M with
  NPU/GPU and DSpark read 78.4/82.8 and wrote 13.0/13.0 tok/s. Upstream v0.1.9 IQ4_NL CPU/int8 cache
  read 91.9/96.5 and wrote 18.6/18.4 tok/s. All four replies exhausted their limit on reasoning despite
  `reasoning_effort=none`. Fork IQ4_NL on CPU, same file and request as upstream, read 77.2 and wrote 12.5 tok/s.
  See `target/inkling-long-compare/`. The short 19 tok/s result does not represent
  this longer fixture. Each process received a short warm-up before the measured request.
  A second pass on both practical setups with a 2,048-token output budget still returned no Kotlin:
  both emitted 2,046 reasoning tokens. Fork/upstream generated 11.9/18.9 tok/s and finished in
  351.6/260.9 s. `target/inkling-long-quality/` has the responses. No APK or code-quality conclusion.
  Upstream with only `TORC_KV=f32` changed read 92.8 and wrote 16.5 tok/s at the 384-token cap. Its
  shared attention path stays ahead of the fork on the same quant even with f32 cache. Int8 contributes
  part of the observed lead. Launchers and model files were retained. For a migration, start from upstream
  in isolation and port the JoltDesk protocol changes before bringing across Inkling-specific extras.

- 2026-11-28 (Codex): retested after the Zenbook driver update (Adreno 32.0.181.0, Vulkan 1.4.351,
  Hexagon 30.0.230.10000). Inkling Android fixture with launcher settings read 100.8/103.3 and wrote
  16.1/22.3 tok/s against 102.4/103.2 and 19.1/19.1 before. No repeatable gain. Same 3379-token Ornith coding
  fixture and 128-token reply: ToRc Q4_K_M with MTP read/wrote 231.4/68.4 tok/s with first token at 14.66 s.
  GenieX bridge NPU Q4_0 without drafting read/wrote 386.4/25.4 at 8.80 s, essentially the prior result.
  Follow-up first token was 0.87 s for ToRc and 0.47 s for NPU. These are practical configuration comparisons
  with different quants, drafting and context limits. CPU bridge retest was unstable. GenieX `-c gpu` read
  145.6 and wrote 3.7 tok/s, first token at 23.25 s. Tested the installed bridge, which labels its tier `npu`
  even with the GPU override. The linked Qualcomm llama.cpp branch was inspected separately. Results in
  `target/inkling-android-driver-retest/`, `target/ornith-bridge-driver-retest/` and
  `target/ornith-launcher-driver-retest/`.

- 2026-11-28 (Codex): installed the Unsloth Qualcomm runtime hook at bridge commit `46087dd` and verified it
  active under Studio Python. GenieX v0.11.0 cached Bartowski Ornith Q4_0. Through the installed bridge shim,
  CPU/NPU read a 3379-token coding prompt at 199/387 tok/s, first token 16.99/8.78 s, generated 31.5/25.3 tok/s.
  On follow-up, CPU reread all 3530 tokens, NPU reused 3507 of 3536. One run each, no MTP; outputs and cache
  outcomes differ. See `target/ornith-bridge-bench/`. No Studio GUI test. The running ToRc launcher is separate.
- Fetched and built upstream v0.1.9 (`ae9cd53`) in `target/upstream-v019`; 102 tests passed, 7 ignored. Its
  server rejected the fork's existing Unsloth Inkling UD-Q4_K_M expert layout. A test merge found 21 conflicts.
  Backported upstream draft planner stall handling (`0282ee8`) and allowed the fork's Inkling float projections
  to load Q8_0, as used by official ggml-org IQ4_NL. That GGUF passed SHA-256 and both ToRc checks. On the same
  IQ4_NL file, 1249-token Android prompt, 256-token reply, 18 CPU threads and no drafts (A B B A), upstream read
  111.0/114.4 and wrote 20.1/18.3 tok/s; fork read 97.3/106.3 and wrote 10.8/16.7. See
  `target/inkling-upstream-compare/results.csv`. The simplified deep-attention backport kept identical reply
  hashes at 4K but wrote 15.1/8.9 against 15.4/14.8 tok/s without it, so it was removed. The usual Inkling
  launcher stays on UD-Q4_K_M with DSpark. Next: profile the shared int8 attention path before attempting a port.

- 2026-11-27 (Codex): Inkling Android coding benchmark on the Zenbook, UD-Q4_K_M, 18 threads, NPU/GPU,
  128K configured, thinking off, ~1.25K fresh input and 384 output. Used a local copy of `torc-bench.js`
  with a Compose fixture, warm-up per run and A B B A order. Seven DSpark guesses wrote 19.2/18.9 tok/s;
  three wrote 18.1/17.5. At seven guesses, cutoff 0.85 wrote 19.1/19.1 and 0.70 wrote 18.0/18.0.
  Lower cutoff caused longer checks and worse acceptance. Reply hashes varied even at one setting with
  accelerators on. Kept launcher defaults. CSVs in `target/inkling-android-bench/`. No APK or deep-context
  benchmark was run. Next: reproduce the reported slow decode with a long coding chat and profile its phases.

- 2026-11-27 (Codex): added opt-in `TORC_CACHE_TAIL` for one-machine Qwen serving. Ornith's launcher uses
  the shared release server and saves a checkpoint 512 tokens before the prompt ends. Two JoltDesk traces
  diverged 149 and 152 tokens before the previous checkpoint and fell back to 2415 tokens. With the fix,
  an edited test prompt reused 1120 of 1636 tokens (`source=tail`) and correctly changed its answer from RED
  to BLUE. GPU-feature model and server tests passed (84 passed, 7 ignored). The background server was stopped
  at the user's request and port 8084 was verified closed. The existing launcher starts the fixed server.
  Next: check `target/ornith-cache-trace.log` on the original JoltDesk chat to confirm its reuse.

- 2026-11-27 (Codex): added opt-in `TORC_CACHE_TRACE` to Qwen serving. It reports each candidate's length and
  exact matching prefix length, and the selected cache source, without prompt text or token IDs. JoltDesk usage
  showed 2415 cached tokens across growing Ornith tool turns. Tests passed (84 passed, 7 ignored). The active
  process held the shared executable open, so the next Ornith launch uses a copied diagnostic build and appends
  stderr to `target/ornith-cache-trace.log`. The active process was left running. Next: inspect two consecutive
  JoltDesk turns after relaunch to locate the divergence, then restore the shared launcher after diagnosis.

- 2026-11-27 (Codex): the Qwen server keeps image rows for the whole reply so the reasoning-cap continuation
  can expand the original prompt again. Rebuilt the GPU-feature release server and started Ornith on port 8084
  through its existing launcher. A streamed red-image request hit the two-token reasoning cap, answered red, and
  ended with `stop`. The model and server tests passed (84 passed, 7 ignored). No launcher edit was needed.

- 2026-11-26 (Codex): added opt-in Inkling tool-call deltas (`TORC_INKLING_STREAM_CALLS=1`) after JoltDesk
  timed out while Inkling held a long tool call. The Inkling launcher enables the switch. Rebuilt the shared
  GPU-feature release `torc-server.exe` while Inkling was stopped and restored the Ornith launcher's shared path.
  Model and server tests passed (84 passed, 7 ignored). A loopback Inkling smoke test produced 126 argument deltas
  that assembled into valid `write` arguments and ended with `tool_calls`. It did not execute the file write.
  Next: retry the original JoltDesk request and verify its live tool panel and completion.

- 2026-11-26 (Codex): Inkling and the Qwen serving path stream llama.cpp-style `prompt_progress` on chat completions
  with `TORC_PROMPT_PROGRESS=1`. The local Inkling and Ornith launchers enable it. The user verified Inkling in
  JoltDesk. GPU-feature model and server tests passed (83 passed, 7 ignored combined). Inkling was still resident,
  so Ornith was not loaded alongside it. Windows held the shared executable open, so the Ornith launcher points at
  the new build copied to `target/release/torc-server-ornith.exe`. Next: verify Ornith with a multi-block prompt, then
  rebuild the shared executable when idle and point the Ornith launcher back at it.

- Date: 2026-11-22
- Agent: Claude Code (Claude Opus 5.5)

## Inkling 2 Mini: Unsloth's new layout (2026-11-26, uncommitted until asked)

Unsloth re-uploaded every Inkling 2 Mini quant on 2026-11-23 in mainline llama.cpp's `inkling2_loop` layout (same
tensors byte for byte; 24 file layers with `loop.count/start/end`, per-layer arrays of 24, controllers renamed
`loop_{q,k,v,ffn}_ctrl_*`, and one `blk.N.loop_msg_query` [d x 4] per core layer instead of the shared
`loop_res_query` / `loop_kv_res_query`). The old layout moved to `Old_Support/`; the old drafter is now
`dspark-Inkling-2-Mini-Q8_0_Old.gguf` (the new root drafter is mainline's newer format: unpadded markov_w1, explicit
markov_w2, softmax ctx_mix; not read by ToRc). The user had deleted the Inkling folder and launcher.

- `inkling.rs` reads both layouts: `InkHp::from_meta` expands the 24-entry window pattern to the 48 visits; each core
  layer gets one 4-row message query (q, k, v, ffn), from `loop_msg_query` or assembled from the old tables as
  llama.cpp's `legacy_query` does ([res 2i, kv 2i, kv 2i+1, res 2i+1]); the loop mixes once with it. Controller names
  either way. torc-server dispatches `inkling2_loop`. The vision tower takes F16 projectors too (`mmproj-F16.gguf`).
- Verified: the old-layout and new-layout Q4_K_M give identical greedy replies (200 tokens) after conversion; the new
  file with drafter, NPU, GPU and the F16 projector: "391; Paris", correct LRU code, invoice image read exactly, the 4k
  recall reads the start, 65% of guesses kept, 21-23 tok/s writing.
- Rebuilt in `Documents\Models\Inkling-2-Mini\` from the HF cache (no download): `Inkling-2-Mini-UD-Q4_K_M.torc`
  (new layout), `dspark-Inkling-2-Mini-Q8_0.torc` (from `_Old`), `mmproj-F16.gguf`; launcher recreated (port 8085,
  128k context).
- Upstream (Rendeverance/ToRc) is at v0.1.7 with no Inkling support; its new kernels (Q3_K SMMLA, two-bit formats,
  fattn SMMLA scores) do not touch Inkling's paths. Merging is not needed for Inkling and would conflict with the fork's
  IQ3_XXS / IQ2_S / Q2_0 kernels, which upstream now has its own versions of.

## Inkling 2 Mini (2026-11-22)

New model family `inkling2` (Thinking Machines' Inkling 2 Mini, 128x1.8B MoE, the user's Unsloth download
`unsloth/Inkling-2-Mini-GGUF` UD-Q4_K_M), CPU only, written from llama.cpp's `src/models/inkling2.cpp` (in
`%USERPROFILE%\.unsloth\llama.cpp`). Converted to `Documents\Models\Inkling-2-Mini\Inkling-2-Mini-UD-Q4_K_M.torc` (17 GiB,
`torc check` OK); launcher `Documents\Models\Start ToRc Inkling-2-Mini.bat` (port 8085, ctx 65536, idle unload, name
`inkling-2-mini-torc`).

- Files: `model/src/models/inkling/{inkling,chat,serve,mod}.rs` (forward pass, chat format + block reader, server half);
  `kernels/src/quant/nvfp4.rs` + `neon.rs` `nvfp4_matmul` + `dequant.rs` + `format/src/lib.rs` (NVFP4, ggml type 40, 64
  weights / 36 bytes); `moe.rs` (`MoeLayer::situ`, `gu_scale`, `ff_real`, `mats_trimmed`; the fused one-token path now
  takes SITU, the per-expert down scale and the f32 router inside its parallel sweep); `act.rs` `situ`; `tok.rs`
  (pre-tokenizer `inkling2` = gpt-4o, no BOS); `torc-server.rs` and `models/mod.rs` dispatch.
- Architecture notes (all in inkling.rs's header): 24 file layers, core 6..18 runs 3 times (48 pass layers, each with its
  own KV cache and conv state); depth mixing of RMS-normalised block streams every 6 layers; no RoPE (relative bias table
  + per-query sinks + Q/K clipping + V RMS norm + output gate; 5 of 6 layers windowed at 1024, the 6th full with
  log-scaled q and bias past 8191); 4-tap short convolutions on K, V, attention out and expert out (dynamic taps on the
  full layers); experts NVFP4 + per-expert f32 scales, sigmoid router with selection bias, x8 weights, SITU activation;
  head padded to 201024, soft cap 30. Window layers' caches are rings (window + 1024 + 2048 rows); `Inkling::mark` /
  `rewind` checkpoint the conv states (prompt blocks, every 256 reply tokens) so a follow-up turn reuses the prefix.
  KV caches are f32.
- Verified: unit tests (prompt format byte for byte against the GGUF's template, reader, loop map, convolution); NVFP4
  parity + a test against ggml's dequantize loop; `cargo test --release --workspace --features torc-model/gpu` passes;
  `cargo fmt --check` clean. Live: "391; Paris"; a 4.3k-token recall prompt answered from its first line; tool call
  (stream and not) and the follow-up turn with the tool result (184 of 210 prompt tokens reused). Greedy text matches
  llama.cpp for the first 35 tokens of a coding prompt, then diverges at a near tie (llama.cpp's own logprobs: "Need"
  -1.085 vs "Let" -1.145); no full logit comparison was done.
- Speed (this machine, 18 threads, torc-bench): read 75 / 69 / 65 tok/s (alice / 1k / 4k), write 18.5 / 17.3 / 16.0;
  short-prompt write 20.3. llama-server b12588 direct, same prompts: write 19.2 (short), read 70.5 and write 12.5 at
  4k. Unsloth Studio gave the user ~10. Generation is bound by memory reads (more threads = faster: 8 threads 12.3,
  12 threads 16.2, 18 threads 18.9 before the padding trim).
- (Superseded by the second round below for what was "not done".)

### Second round (same day): drafts, SMMLA, budgets, NPU, GPU, vision (uncommitted until asked)

- DSpark drafter (`models/inkling/dspark.rs`, after llama.cpp `src/models/dspark.cpp` graph_inkling2 /
  build_inkling2_head and `common/speculative.cpp`): converted `dspark-Inkling-2-Mini-Q8_0.torc` (0.37 GiB) next to the
  model. `TORC_MTP_FILE` names it, `TORC_MTP` = most guesses (default 7), `TORC_MTP_PMIN` = confidence cutoff (default
  0.85; it stops guessing at the first row below it). The model checks t + guesses in one pass
  (`Inkling::forward_rows` with logits for every row and features of layers 5/23/41/48 for the drafter) and
  `Inkling::keep(k)` rebuilds the conv states for the kept prefix. Head shortcut: the 7 rows go through the model's head
  together, each row's markov correction only re-scores its top 64 tokens (exact head per row would cost ~31 ms).
  Verified: with the drafter loaded but never guessing the reply is byte-identical to no drafter; with guessing, greedy
  replies are identical to no-draft replies (blocks under 16 rows use the row-at-a-time f32 paths, `TILE_MIN`, so a
  checked row has the same bits as a single step). Acceptance equals llama.cpp's on the same prompt (118 kept at n_max
  3). Speed, alternated same session: 22-23 vs 17 tok/s (+33%); without the cutoff it was slower (checking 8 rows of a
  128-expert MoE reads ~3x the experts; 8-row check ~152 ms vs 54 ms a step). llama.cpp itself is slower with this
  drafter (16.8 vs 19.2).
- `neon::gemm_nvfp4` (SMMLA, bit-identical to `nvfp4_matmul`, parity test `gemm_nvfp4_matches`): 171 vs 63 GMAC/s a
  thread; prompt reading 92 / 93 / 83 tok/s (alice / 1k / 4k) from 75 / 69 / 65.
- Thinking budgets: `c.think_budget` (low/medium/named) puts `<|end_message|>` in place of the next token once the
  thinking block reaches it (also inside a drafted run). Tested: budget 60 -> 61 reasoning tokens, then the answer.
- NPU (`TORC_NPU=1`): `npu::load(&w, 24, &[])` uploads attn_q/k/v/output/gate and `attn_rel` (added to npu.rs DENSE);
  `prod_f` tries `npu::apply` first. Experts stay on the CPU (the tier's expert graph is SwiGLU). +6% at 4k (90.5 vs 85.4).
- GPU (`TORC_GPU_ATTN=1`, `models/inkling/gpu.rs` + `gpu_attn.wgsl`): its own kernel, a workgroup per 4 tokens x KV head
  (12 rows), keys/values in 16-key chunks in workgroup memory padded to 33 vec4 a row (without the padding, bank
  conflicts made it 2x slower), online softmax from the sink, bias from the table in-shader. GPU takes the first share of
  a prompt block (>= 32 tokens) while the CPU does the rest; share adapts (starts 0.4, settles ~0.39 here). Its own
  copies of the caches (`rewound(pos0)` marks them stale). `TORC_GPU_STATS=1` prints submit/CPU/wait. Results: 4k 88.6
  vs 81.3, 8k 82.3 vs 66.2 (CPU-only, same session). Answers unchanged.
- Vision (`TORC_MMPROJ` = `mmproj-BF16.gguf`, downloaded from unsloth/Inkling-2-Mini-GGUF with the user's OK):
  `models/inkling/vision.rs`, after llama.cpp mtmd inkling2v: pad to 40 px (raw -1 before the 0.5/0.5 normalisation),
  scale down only past TORC_VISION_TOKENS rows, 20 px patches, bilinear (half-pixel) position table, CLS, pre-LN, 23
  blocks with 2-D RoPE (adjacent pairs; q/k rows laid out at load for the (i, i+half) rotation), layer scales, GELU-erf,
  2x2 merge, mm.1 / GELU / mm.2. The prompt holds `<|content_image|><|unused_200054|><|end_message|>` per image part
  (chat.rs), the placeholder expanded to row ids (qwen vision registry, reused: `known`, `register`, `copy_row`);
  image rows go into the model without token_embd_norm. Its own attention (the Qwen one needs a multiple of 4 rows).
  Tested: test invoice image read exactly (text, colours, positions), 0.9-1.0 s to encode; a follow-up turn reused 291
  of 301 tokens and answered from the image.
- All on at once through the launcher settings (port 8085, supervisor): image turn + follow-up correct, drafts on.
- Thermals: the user's laptop was under bedsheets during part of this; absolute numbers drift ~15% with heat, so every
  comparison above was made back to back (A/B or A B B A). An A/B of this morning's build vs today's showed no
  regression from the new code.
- Not done / next: x86 NVFP4 kernels; bf16 KV caches (memory); GPU kernel for decode-time long contexts; the GPU share is
  not saved in the tune file; `torc-golden`-style regression test for Inkling; vision for the drafter's anchor (never an
  image, fine); saved chats on disk.

## Current State
Branch `custom` (based on upstream v0.1.5, commit e93e4c0) builds on Windows ARM64 and runs the fork's four additions,
all tested live with Qwen3.6-35B-A3B Q4_0 (NPU + GPU): streamed tool calls, idle unload, `TORC_MAX_TOKENS`, and native
image input (`TORC_MMPROJ`, merged from branch `vision`; also tested on Qwen3.8-27B). `custom` and `vision` are pushed
to origin (github.com/nikunjsingh93/ToRc). The user's two ToRc launchers (35B and 27B) run this build with vision on
(`TORC_MMPROJ` is set in both; the 27B uses its own F16 mmproj). The desktop app is untouched. Flash Next UD-IQ3_XXS runs too (three new Arm64 quant kernels and opt-in one-machine MTP, see the section below); it has its own launcher on port 8083.

## Recently Completed

- Forked upstream, safety review of upstream source, toolchain install (see PROJECT.md), `TORC_MAX_TOKENS`,
  `TORC_IDLE_UNLOAD` supervisor with a Windows kill-on-close job object, streamed tool-call arguments (chat completions,
  Qwen format), agent docs, pushed `custom`.
- Native vision for the 35B (research in VISION.md, then implementation):
  - `model/src/models/qwen/vision.rs`: mmproj loader (BF16 via mmap), PNG/JPEG preprocessing (`image` crate, PNG + JPEG
    only), the 27-block ViT with 2-D RoPE, the 2 x 2 merger, image ids (top bit set, hash of the image + row number) and
    a registry of encoded images, the M-RoPE position map (`set_positions`, `position`, `rope_slot`), base64 and image
    part parsing, the `vision_probe` timing/regression test.
  - hooks: `forward.rs` `std_embed` swaps an image id for its row; `layers/attn.rs` and `forward.rs` `decode` call
    `vision::rope_slot` (plain `rope_row` while no image is in the sequence, so text is unchanged); `qwen/serve.rs`
    loads the tower (`TORC_MMPROJ`), reads the request's images, expands each `<|image_pad|>` into row ids, calls
    `set_positions`, maps row ids to the pad token for the MTP block, skips disk-saving chats that hold images;
    `chat/format.rs` `content_text` writes the image marker while vision is on; the Anthropic and Responses parsers keep
    image parts.
  - speed: encoder optimised from 16.4 s to 4.7 s on a 558-row image (NEON 4 x 4 tile kernel for the products and for
    attention scores/values, values stored transposed, elementwise ops on the pool). Through the server: 3.9 s for 558
    rows, 1.2 s for the 800 x 300 test image.

## Thinking levels (2026-11-20, uncommitted until asked)

`torc-server` now has low / medium / high reasoning levels for the Qwen format (Qwen3.x, Ornith). Low and medium are caps on the
reasoning's tokens (`TORC_THINK_LOW` 256, `TORC_THINK_MEDIUM` 1536; high or no level is uncapped), and a request can name its
own budget (`thinking_budget_tokens` and aliases, Anthropic `thinking.budget_tokens`). `api::think_budget` turns a request into
`Chat::think_budget`; `qwen/serve.rs` `run_seq` ends the reply with the finish reason "think_cap" at the budget (the token that
would be next is not run, as at a stop token), and `reply_calls` then runs a second `run` whose prompt is the same sequence plus
the reasoning's own token ids plus `\n</think>\n\n`, so the kept sequence is still a prefix and nothing is read twice (the
reply's kept tokens, turns, replies and timings are restored/summed). `/v1/models` lists `supports_reasoning` and
`reasoning_effort_levels` (`Serve::effort_levels`, and `effort_levels_of(path)` for the supervisor while unloaded) so apps like
JoltDesk can offer the levels. Tested live on Ornith (MTP on): same prompt, no budget: 5,284 chars of reasoning, first answer at
29 s; budget 60: answer at 1.0 s; low: 3.4 s; medium capped at 1536 tokens (4,137 chars, 22 s); high identical to no budget;
non-streaming reports exactly 256 reasoning tokens for low; a follow-up turn after a capped reply works. Not done: caps for the
GLM, LFM2, ERNIE and Moonlight formats (Qwen format only), a test of the cap with tool calls in the same reply, and a real
JoltDesk session with the levels showing.
## Flash Next UD-IQ3_XXS (committed: de734a8 kernels, ed31dcc MTP)

2026-11-26 Zenbook trial: downloaded both ISTA-DASLab GSQ-RCO `Q2_0` shards (66.4 GB) into
`Documents/Models/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0`. Converted to a 64.07 GiB `.torc` in the same folder;
`torc check` and `torc check --against` both passed (1080 tensors, 24576 expert packs).
`Start ToRc Flash Next ISTA Q2_0 (64K).bat` in `Documents/Models` uses port 8083, 18 threads, context 65536.
The CPU-only 64K server returned `391` on a short request, with an automatic expert cache of 28373 MiB.
Windows reported 1.79–2.63 GiB free in samples during the long recall request, which was stopped after about
90 minutes without a reply. The startup and short request do not establish usable full-window prefill speed.
At 131072 the CPU-only server with `TORC_CACHE_MB=24576` also started and returned `391` on the short request.
`torc-bench.js 8083 --sizes alice --runs 2` at 131072, 18 threads, 24 GiB expert cache and no MTP
measured 30.1/30.6 tok/s read and 14.5/15.0 tok/s write after warm-up (CSV: `target/flash-q2-bench.csv`).
No near-full 128K request was sent. Both test servers were stopped. For long-window throughput, the next step
is to profile smaller prompt sizes before retrying a near-full window.

Update 2026-11-20: the user removed the model, the MTP file and the launcher from this machine (too heavy for 48 GB; the GGUFs were deleted earlier). Everything below is history plus how to redo it; the kernels and the opt-in MTP stay in the code. Also tried: TORC_TAIL_SKIP 8 and 4 (4 read a 6K prompt 47% faster but changed the answers; 8 did nothing), not kept.

- The user's `Qwen3.8-Flash-Next\UD-IQ3_XXS` GGUF (82 GiB, 4 parts) converts and checks fine
  (`Qwen3.8-Flash-Next-UD-IQ3_XXS.torc` next to the folder), but the server panicked with "no kernel" for three of its
  tensor types, so the fork got Arm64 NEON kernels for them: IQ3_XXS (ggml 18, 42 tensors), IQ2_S (22, 52 tensors) and
  Q2_0 (42, 3 tensors: down of layers 8, 10, 13; 64 weights per block, levels -1..+2 times d). Tallied with a small node
  script over the GGUF headers; the converter already knew the sizes of all three.
- Files: `kernels/src/quant/{iq2_s,iq2s_grid,iq3_xxs,iq3xxs_grid,q2_0}.rs` (tables copied mechanically from llama.cpp's
  `ggml-common.h`), `dequant.rs` (reference arms + geometry), `platform/cpu/neon.rs` (`iq3xxs_matmul`, `iq2s_matmul`,
  `q2_0_matmul`), `model/src/layers/moe.rs` (dispatch), `kernels/tests/parity.rs` (the three types in `TYPES`, plus three
  tests that compare the dequantiser with a line-by-line copy of ggml's loop).
- Verified: `cargo test --release --workspace --features torc-model/gpu` passes; live on the model (port 8083, NPU, no MTP,
  thinking off): "391; Paris" and a correct Fibonacci function, about 7.7 tokens/s decode, first request 9 s.
- Not done: x86 kernels (the types panic with "no kernel" there; the parity table gates them on aarch64), a numeric
  comparison with llama.cpp's output on this model, MTP drafts (`mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` in Draft Models,
  untested with ToRc), vision. The launcher is `Documents\Models\Start ToRc Qwen3.8-Flash-Next.bat` (port 8083, 32K
  context). The model needs 31 GiB resident plus 51 GiB of experts on a 48 GB machine, so it pages.
- MTP on one machine (this fork): upstream only drafts for qwen4exp over two machines. `TORC_MTP=<n>` with
  `TORC_MTP_FILE=<mtp .torc>` now turns drafting on for Flash Next on one machine (`serve.rs`, `Model::mtp_hc_loaded`);
  the draft GGUF (`Draft Models\mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`) is converted next to it as `.torc` and passes both
  checks. `hc.rs` `Bf16::load` also accepts Q5_0 mixers (the MTP file has some). Measured, same Fibonacci prompt, greedy,
  warm: 7.7 tokens/s without, 11.7 with `TORC_MTP=3`, 9.5 with 6 (more drafts cost more expert reads on this paging
  model). The text matched the non-MTP run's start and length; a full bit comparison of the two outputs was not done.
  The launcher sets both variables.
- Found on the way: a `torc-server.exe` built without `--features torc-model/gpu` prints "TORC_GPU_ATTN is set, but this
  build has no GPU tier"; always build the workspace with the feature (the launchers set `TORC_GPU_ATTN`).

## Files Changed

Streaming / idle / reply limit (earlier work):

- `model/src/bin/torc-server.rs` - supervisor (`supervise`, `pass_on`, `start_model`, `healthy`, `job` module);
  chat-completions streaming of `CallPiece`s and the end-of-reply reconciliation.
- `model/src/chat/serve.rs` - `CallPiece`, `Serve::reply_calls`.
- `model/src/models/qwen/chat.rs` - `args_so_far`, `CallStream`.
- `model/src/chat/api/{mod,anthropic,responses}.rs` - `default_max()` from `TORC_MAX_TOKENS`.

Vision (this work):

- `model/src/models/qwen/vision.rs` (new), `model/src/models/qwen/mod.rs`, `model/src/lib.rs` (`pub use ... vision`).
- `model/src/models/qwen/forward.rs`, `model/src/layers/attn.rs`, `model/src/models/qwen/serve.rs` - hooks above.
- `model/src/chat/format.rs`, `model/src/chat/api/{anthropic,responses}.rs` - image parts.
- `model/Cargo.toml`, `Cargo.lock` - the `image` crate (png, jpeg; default features off).
- `SWITCHES.md` - `TORC_MAX_TOKENS`, `TORC_IDLE_UNLOAD`, `TORC_SUPERVISED`, `TORC_MMPROJ`, `TORC_VISION_TOKENS`,
  `TORC_VISION_PROF`, `TORC_TEST_IMAGE`, `TORC_VISION_OUT`.
- `AGENTS.md` (appended section), `CLAUDE.md`, `.ai/*` - agent docs.

## Work in Progress

None open in the code.

## Known Issues

- `cargo clippy ... -D warnings` fails on rustc 1.100 with lints in upstream files only (see PROJECT.md). Not checked
  for `vision.rs`: run clippy without `-D` and filter for the changed files before upstreaming.
- Streaming covers chat completions + Qwen format only (by design for now).
- No automated test for the supervisor (needs a real model).
- Vision limits: the image rows were not compared numerically with llama.cpp (only by answers); the Anthropic and
  Responses image paths and http(s) image URLs are untested/unsupported (only `data:` URIs); two-machine pipeline mode
  does not support images; chats holding images are not saved to disk; the registry keeps the last 32 images, and an
  evicted image still referenced by a kept prompt makes a later re-read fail with an error; the preprocessing resize
  (CatmullRom) is not llama.cpp's, and the size budget (`TORC_VISION_TOKENS`, default 576 rows) is our own choice.
- `torc-golden` (upstream's text-output check) was not run after the vision hooks; text requests were checked by hand.

## Verification

All on this machine (Snapdragon X2 Elite Extreme, Windows 11 ARM64, 48 GB):

- `cargo build --release --workspace --features torc-model/gpu` - passes.
- `cargo test --release -p torc-model --lib --features gpu` - 69 passed, 7 ignored (new: 5 vision tests; ignored:
  `vision_probe`).
- `cargo test --release -p torc-model --test switches` and `--bin torc-server --features gpu` - pass.
- `cargo fmt --all` - clean.
- Streaming / idle unload: tested live earlier (see git history of this file: 552 argument pieces for a ~2 KB call;
  model unloaded after 45 s idle and reloaded in 11 s; the job object ended the child with the supervisor).
- Vision on the 27B (Qwen3.8-27B Q4_0, its F16 mmproj; F16 matrices and the M-RoPE sections from the model file were added for it): the invoice image and the code screenshot were read correctly (request 20 s and 12 s incl. first-use warm-up).
- Vision, live, 35B Q4_0 + NPU + GPU + MTP, port 8093, thinking off, greedy:
  - 800 x 300 PNG (invoice): all texts and colours read correctly; turn 2 reused 241 of 279 prompt tokens; text-only
    requests answered correctly afterwards (17 x 23 = 391).
  - generated 1920 x 1080 code screenshot, PNG and JPEG (18 x 31 = 558 rows): the code transcribed exactly, the red
    box and the TODO comment read correctly; request 7.2 s of which 3.9 s encoding.
- `vision_probe` (ignored test): `TORC_MMPROJ=<mmproj> TORC_TEST_IMAGE=<png> TORC_VISION_OUT=<file> TORC_VISION_PROF=1
  cargo test --release -p torc-model --lib vision_probe -- --ignored --nocapture` prints the tower's time per phase and,
  on a second run with the same file, the relative difference from the saved rows (use it after any kernel change).

## Next Steps

0. Flash Next: x86 kernels for IQ3_XXS / IQ2_S / Q2_0 (only Arm64 NEON exists), compare its output with llama.cpp numerically, try `TORC_MTP` 2 and 4, and a full bit comparison of MTP and non-MTP output. Offer the kernels upstream as separate PRs.
1. Compare the image rows with llama.cpp numerically (VISION.md plan step 1), and run `torc-golden` to prove text output
   is bit-identical.
2. Test the Anthropic image block and Responses `input_image` paths; consider http(s) image URLs (needs a fetch, so
   think about the safety side first).
3. Vision speed: the products (about 2.7 s of 4.7) and softmax exp are what is left; cache blocking was tried and was
   slower; int8 weights would change the numbers.
4. Stream tool calls on the Anthropic messages and OpenAI Responses APIs too, and consider the GLM and LFM2 formats.
5. Consider offering the changes upstream as separate PRs (one change per PR, per CONTRIBUTING.md) with the hardware,
   models and before/after numbers it asks for.

## Additional Context

- The user's other inference setups (llama.cpp launchers and a model switcher on port 8080, a Linux server, an M4
  Air and a ThinkPad) live outside this repo; this repo only provides the ToRc engine they call on ports 8081/8082.
- Upstream releases often (several a week). Merge `upstream/main` into `main`, rebase `custom`, rebuild, rerun the
  tests above, and retest streaming, idle unload and a vision request with a real model. The vision hooks touch
  `attn.rs`, `forward.rs` and `serve.rs`, which upstream edits often: expect conflicts there.
