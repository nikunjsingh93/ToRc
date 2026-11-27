# Development Handoff

## Last Updated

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

- 2026-11-26 (Codex): Inkling and the Qwen serving path stream llama.cpp-style `prompt_progress` on chat completions
  with `TORC_PROMPT_PROGRESS=1`. The local Inkling and Ornith launchers enable it. The user verified Inkling in
  JoltDesk. GPU-feature model and server tests passed (83 passed, 7 ignored combined). Inkling was still resident,
  so Ornith was not loaded alongside it. Windows held the shared executable open, so the Ornith launcher points at
  the new build copied to `target/release/torc-server-ornith.exe`. Next: verify Ornith with a multi-block prompt, then
  rebuild the shared executable when idle and point the Ornith launcher back at it.

- Date: 2026-11-22
- Agent: Claude Code (Claude Opus 5.5)

## Inkling 2 Mini (2026-11-22, uncommitted until asked)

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
