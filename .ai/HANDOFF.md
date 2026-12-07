# Development Handoff

## Update: cross-platform CI repair

The v0.1.12 merge left Inkling vision's non-ARM `dot4x4` fallback referring to `kops` without an import. Windows x86,
Linux x86 and AddressSanitizer failed to compile while Windows ARM passed. The fallback now calls
`kernels::ops::dot_f32` directly. A pre-existing overlong comment in `torc-server.rs` was shortened for Windows CI.
The Windows x86 workspace tests, direct dot-product regression test and clippy, ARM gnullvm cross-target clippy, and
the prompt-cache checkpoint unit test passed locally. Desktop clippy could not run locally because ARM clang was not
available. The ARM hyper-connection matrix test now takes the shared pool's test lock: the pool supports one caller,
and the parallel test harness otherwise can abort when this test overlaps another pool user. The native ARM model
tests passed with the normal parallel harness (144 passed, 8 ignored). Both CI runs for commit `f064828` completed
successfully, including Windows, Windows ARM, Linux, desktop builds and AddressSanitizer:
https://github.com/nikunjsingh93/ToRc/actions/runs/47936829381 (main),
https://github.com/nikunjsingh93/ToRc/actions/runs/47936830392 (working branch).

Qwen currently clears conversation checkpoints whenever a request contains pictures: image placeholder token IDs do
not identify the picture contents. A saved system prefix may still be reused, explaining JoltDesk's roughly 2k cached
tokens after screenshots. Text-only browser results do not inherently force a reset; earlier prompt changes can also
reduce the exact reusable prefix. Keep image identity and cache correctness in mind when changing this behavior.

## Update: JoltDesk prompt-cache checkpoints

JoltDesk appends `<bolt_permission_state>` only to the latest outgoing message; it disappears from that message on the
next turn. Qwen and Inkling now save a checkpoint just before the note when their existing checkpoint switches are on,
with a two-token boundary margin and normal exact-prefix validation. No special checkpoint is taken for image prompts.
The installed GPU-feature server was rebuilt, and the one-port router was restarted in the background.

A synthetic tool-call/result sequence reused 1,004, 1,045 and 1,067 tokens on Qwen4, and 938, 977 and 994 on Inkling;
previous Inkling results stayed at 512. Flash Next's configured llama.cpp backend reused 1,095, 1,095 and 1,165 tokens
on the same sequence without a ToRc change. Qwen's actual NPU/GPU 128k launcher was also checked through the router.
The model library tests passed: 143 passed, 8 ignored. Verify the improvement in the user's real JoltDesk chat; changes
in tools, permissions, images or earlier message text can still require rereading part of the prompt.

## Update: upstream v0.1.12 integration

The active worktree combines upstream v0.1.12 with JoltDesk progress, streamed tool calls, thinking budgets, Qwen tail checkpoints and Inkling checkpoint/vision support. Qwen4 uses upstream vision with image embedding, mRoPE and n-gram handling for hyper-connections. A new image invalidates prompt checkpoints because pad token IDs do not identify image contents.

The Qwen4 launcher now uses `Qwen4-35B-A3B-UD-Q4_K_M-v0.1.12.torc`; both integrity checks passed and the prior conversion was deleted. The GPU-feature workspace build and release tests passed. Local text, red/blue image, streamed tool call, progress, and three-token reasoning-budget requests were checked for Qwen4; Inkling text, image, streaming, and budget requests were also checked. The Qwen4 launcher was checked with its NPU settings and 128k context.

The one-port router was verified end to end with Qwen4 after the launcher update. The final A B B A comparison of the
upstream mixer versus a paired-row experiment measured median write speeds of 24.05 and 23.55 tokens/s respectively;
the experiment was reverted, so the router retains the faster tested upstream kernel.

The 8 GiB-cache CPU short-prompt benchmark measured the integrated server at 24.0 and 23.9 write tokens/s; prior branch batches measured 17.3, 17.6, 17.9 and 16.4. These few noisy measurements are indicative only. Upstream release mixer changes were used; no separate new mixer kernel was implemented.

## Last Updated

- Date: 2026-12-07
- Agent: Codex

## Current State

`codex/upstream-joltdesk` (worktree `target/upstream-v019`) combines upstream v0.1.12 and the local JoltDesk,
Qwen4 and Inkling additions. The current merge is `928ba96`; see the update above.

On this machine the one-port router (port 8080, `.ai/ROUTER.md`; started by `Documents\Models\Start Models
one-port.bat`) serves:

| Model | Engine | Port | Context | Notes |
|---|---|---|---|---|
| `qwen4-35b-a3b` (default) | ToRc | 8087 | 131072 | NPU, GPU, images, 12 reply threads; tuned: block 256, unpinned |
| `inkling-2-mini` | ToRc | 8085 | 131072 | images; tuned: block 512, unpinned |
| `qwen3.8-flash-next` | llama.cpp | 8086 | 65536 | images; not part of this repo (only in the running `models.json`) |

The ToRc launchers run `target\upstream-v019\target\release\torc-server.exe`, last built with
`cargo build --release --workspace --features torc-model/gpu` (2026-12-07).

## Earlier history through December 4

- (2026-12-04) Disk cleanup, each deletion confirmed by the user, about 72 GB in all: both Ornith folders (below), the
  GenieX download of Inkling-2-Mini (the original GGUF, so reconverting needs a new download), an Ornith IQ2_XXS left
  in an old session's scratchpad, `C:\b\mtp-dl`, an unfinished Inkling download under
  `target\inkling-upstream-compare`, small test models in `react-glass-keep` and a Codex work folder, and Paseo's speech
  models. Kept: Unsloth's Qwen4 download in the Hugging Face cache (the `.torc` was converted from it).
- (2026-12-04) Compared published scores of Qwen4-35B-A3B and Qwen3.8 Flash Next for the user (web figures, nothing
  measured here): Flash Next higher on the harder reasoning tests, Qwen4 close or higher on some coding ones.
- (2026-12-04) Qwen4 reads images: the hyper-connection embedding takes image rows, the n-gram lookup hashes them as
  `ple.image_token_id` (llama.cpp's rule) and the QSA indexer uses the images' positions. The launcher sets
  `TORC_MMPROJ` to `mmproj-Qwen4-35B-A3B-F16.gguf` (copied from Unsloth's download). Checked on made-up pictures
  (shapes and text, a table, two images, an image before a 5,900-token prompt) and once through the router; not
  compared with llama.cpp. About 3.3 GB of RAM stayed free after those requests.
- (2026-12-04) Ornith was removed at the user's request: its router entry and repo launcher, and, with the user's
  confirmation, `Documents/Models/Ornith-1.5-35B` and the GenieX copy under `.cache/geniex`. The router's default is
  now `qwen4-35b-a3b`. Older notes below that name Ornith are history.
- (2026-12-04) UD-Q4_K_XL was not downloaded: it is about 1 GB larger than UD-Q4_K_M, so no faster is expected on this
  CPU (not measured here).
- (2026-12-03/04) Qwen4-35B-A3B (unsloth UD-Q4_K_M, arch `qwen4exp`) runs in ToRc. Added: its tokenizer
  (`ignore_merges`), chat template (`models/qwen/chat4.rs`), merged tensors (split at load, `runtime/weights.rs`) and
  an f32 router for files that store it in F32. Launcher: `Documents\Models\Qwen4-35B-A3B\` (port 8087, context
  131072, NPU, GPU, `TORC_DECODE_THREADS=12`); in the one-port router as `qwen4-35b-a3b`. The router launcher is now
  `Start Models one-port.bat`. Tested through 8080 with one request. (Images were added later, above.)
  - Against llama.cpp: mean NLL 1.876 / 1.881 (600 tokens) and, over the last 600 of 3,200 tokens, 1.934 / 1.953
    (ToRc / llama.cpp). Per-token logprobs still differ (top token 43 of 48 on one short test); blocks match when
    given llama.cpp's inputs, but the whole end-to-end gap is not explained.
  - `torc-tune` (NPU + GPU): block 256, even split, unpinned.
  - Against Unsloth's llama.cpp command (its ngram + MTP drafting on): reading 4k about 168 against 134 tok/s, 8k 159
    against 126. Writing through the server: ToRc 27.1 with 12 reply threads (22.5 with 18), steady; llama.cpp 30.1
    and 25.2 in two runs.
  - About 5.5 of 47.6 GB free after loading at context 131072.
  - The in-file MTP block drafts correctly in `torc-run` (same ids) with a one-line group fix in `mtp_hc.rs`, but was
    slower (19.2 against 22.8 tok/s on prose), so the fix was removed and server drafting stays off.
  - Ornith writes faster: 43.5 tok/s without drafts, 64 (median) with; per token in `torc-run` 21 ms against 36 ms,
    most of the gap in the hyper-connection mixing, experts and DeltaNet.
- (2026-12-03) Router also reports vision and reasoning efforts (low, medium, high) for both models. Tested by reading
  `/v1/models` from a second router instance; not yet tried in JoltDesk (needs a router restart and a reconnect).

- (2026-12-03) JoltDesk showed no used / remaining context through the router: its `/v1/models` gave no window, so
  JoltDesk marked the size an estimate and hid it. The router now reports `context` from `models.json` (131072 for
  both). Tested by reading `/v1/models` from a second router instance; not yet seen in JoltDesk.

- (2026-12-03) Router: closing its window now ends the model servers too (kill-on-close job object; tested with a
  stand-in child, not yet with a model). Copied the router, its config and the launchers into `tools/one-port/` and
  wrote `.ai/ROUTER.md` (new-PC setup).
- (2026-12-03) Slow writing after a router restart: a server left over from the closed router window was adopted and
  wrote about 1.9 tok/s (server timings) with only some cores busy. After stopping it, fresh servers launched the
  router's way (through the .bat, no window; order unpinned, pinned, pinned, unpinned; 700 random words, 128 reply
  tokens, 20 s between requests) gave, unpinned: prompt about 11.0 s, writing median 19.2 tok/s (12.7 to 20.9);
  `TORC_PIN=1`: prompt about 14.4 s, writing median 16.6 (14.2 to 18.3). The tune stays. The 2 tok/s state was not
  reproduced, so its cause is not proven; the leftover process is the only difference known. The router's job object
  now prevents leftovers.
- (2026-12-03) Rebuilt with `cargo build --release --workspace --features torc-model/gpu` (the 2026-12-02 rebuild had
  left the GPU feature out, so Ornith had no GPU tier in between). `cargo test --release -p torc-model --features gpu`:
  100 passed, 8 ignored. Ornith was not started or measured on this build.

- Fixed (2026-12-02/03) JoltDesk's "Inkling generated an incomplete or invalid tool call" through the one-port router. The router lists models as `owned_by: local`, so JoltDesk (auto max output) sent no `max_tokens` and torc-server stopped at its 4096 default in the middle of a long `write` call. `Documents/Models/one-port/router.py` now adds `max_tokens` / `max_output_tokens` (131072, or `default_max_tokens` in models.json) when a request names none (backup: `router.py.bak`). Tested against a mock backend only; needs a router restart and a real JoltDesk retry. torc-server's message for a cut-off call is still the same. No upstream release after v0.1.10 at this check.
- Reviewed upstream v0.1.10 (released 2026-12-01). Its only speed work is Auto-tune for Inkling 2, Gemma 4 and gpt-oss
  (changelog: Inkling about 7% faster writing on a laptop, Gemma 4 about 10%, gpt-oss about 8%). The rest is Qwen vision,
  Ling 3.0 and docs.
- A full `git merge upstream/main` conflicted in eight files because this branch has its own Inkling and Qwen vision
  code, so it was aborted. The Auto-tune commits were cherry-picked instead: `033a927`, `a61f9ff`, `76676ac`,
  `2b15c3b`, `6d875f9`, `4a7831a`, `bf818d7`, `3096685`. One conflict (`inkling/serve.rs`) was resolved by keeping
  this branch's vision and cache checkpoints and taking upstream's `crate::tune::block()`; `ui/renderer/load.js` kept ours.
- Ran `torc-tune` on `Inkling-2-Mini-IQ4_NL.torc` (auto threads, ctx 131072, about 15 minutes). Result: block 512 kept;
  pinning off chosen. The tune file is `%LOCALAPPDATA%\torc\tune\e8ea194d22a415ac\3148f04c208c9a86.json`.
- Measured on a real server, A B B A, 700 random words (about 1.8k prompt tokens), 128 reply tokens, fresh server per run:
  prompt read 13.6 s pinned to 11.0 s tuned (about 20% faster); writing about 20 to about 22.5 tok/s (about 12%; one
  tuned run dipped to 15.1 tok/s, treated as noise). The tune's own short test said reading +20%, writing +18%.
- Deleted the `custom` branch locally and on `origin` at the user's request. Its last commit survives as the tag
  `custom-final` (48cab03), pushed to origin on 2026-12-02. The `.ai` docs that lived only there were restored, and the old PROJECT and
  HANDOFF moved to `.ai/archive/`.
- Researched Millie 2 (arXiv 2611.41874, Qwen3.8-Flash-Next on an iPhone at 14 tok/s): notes in `.ai/FLASH-NEXT-MILLIE.md`. Nothing built or downloaded; the user does not want a smaller Flash Next quant.
- Rewrote `AGENTS.md`'s fork section, `.ai/PROJECT.md` and this file for the current branch.

## Files Changed

- Qwen4: `model/src/models/qwen/` (`chat4.rs` new; `serve.rs`, `forward.rs`, `hc.rs`, `mtp_hc.rs`, `mod.rs`),
  `model/src/chat/tok.rs`, `model/src/layers/` (`moe.rs`, `attn.rs`), `model/src/runtime/weights.rs`.
- Router: `tools/one-port/` (`models.json`, `Start Models one-port.bat`, the Qwen4 launcher; the Ornith one removed).
- Docs: `.ai/` (HANDOFF, PROJECT, ROUTER).
- Outside git: `Documents\Models\Qwen4-35B-A3B\` (`.torc`, projector, launcher), the running router copies (earlier
  versions kept beside `models.json` as `models.before-*.json`).

## Work in Progress

None in the tree. JoltDesk has not yet been tried against the new router list (see Next Steps).

## Known Issues

- Qwen4 per-token logprobs differ from llama.cpp's although text is predicted as well (mean NLL above). Each block
  matches when given llama.cpp's inputs; llama.cpp rounds the mixers' inputs to 8 bits, but imitating that did not
  close the gap. Not fully explained.
- Qwen4 leaves little RAM free at context 131072: about 5.5 GB after loading, 3.3 GB after image requests. A smaller
  context in the launcher and `models.json` is the first thing to try if the machine pages.
- Qwen4 images were checked on made-up pictures only, not against llama.cpp's answers or logits.
- Qwen4 drafting (its in-file MTP block) is off: slower than plain writing when tried. Its hyper-connection mixing is
  the largest single difference in per-token time from Ornith, a likely place to look for more speed.
- Qwen3.5-format models (`models/qwen/chat.rs`) write an empty think block only on assistant turns after the last user
  message, so older turns are rewritten and much of a chat is read again. Seen with Ornith (now removed); inferred
  from token counts and the code, not confirmed with `TORC_CACHE_TRACE`. A fix was deferred by the user. Qwen4's format
  (`chat4.rs`) keeps think blocks on every assistant turn, so it should not apply there (not measured).
- Only Inkling and Qwen4 are tuned. Gemma 4 and gpt-oss tuning came with the cherry-picks but were not run.
- Tune files are outside git: a new machine, a reinstall or a kernel change needs `torc-tune` again.
- `torc-tune` printed no final summary line after the pinning step (both models); it exited and saved the block and
  pinning results. The reply-threads step runs only where the fastest cores are fewer than the threads, so Qwen4's 12
  reply threads are set in the launcher.
- As of v0.1.12, upstream Qwen vision, Ling 3.0, Inkling GPU shared int8 cache and the two-machine tuning UI are included.
- The Bonsai Hadamard / Q2_0 work and the fork's old Inkling code exist only in the tag `custom-final` (on origin).

## Verification

Historical checks on 2026-12-04 (the 2026-12-07 checks are in the update above):

- `cargo build --release --workspace --features torc-model/gpu`: succeeded.
- `cargo test --release -p torc-model --features gpu --lib`: 102 passed, 0 failed, 8 ignored (library tests only).
- `cargo fmt --check` and `cargo clippy --release -p torc-model --features gpu --all-targets -- -D warnings`: clean.
- Qwen4: `torc check` and `check --against` the GGUF; perplexity against llama.cpp; chat, thinking off, a tool call and
  its answer; standard bench (`tools/bench/torc-bench.js`) against Unsloth's llama.cpp; text and image requests through
  the router.
- Not run: the whole-workspace tests, Inkling on the current build, and anything in JoltDesk.

## Next Steps

- Standing user preference: whenever changing ToRc, check and fix prompt-cache regressions for affected models.
1. Reconnect JoltDesk and verify context reporting, an image, reasoning levels and a long file write through the router.
2. Retune if needed on the new build; compare settings with alternating warm server benchmarks.
3. Qwen4 image checks covered red/blue fixtures but not long image prompts or parity with llama.cpp.

## Additional Context

- Upstream remote is `upstream` (Rendeverance/ToRc), the fork is `origin`. Fetch with `git fetch upstream --tags`.
- Run git and cargo from `target/upstream-v019`.
- Never use `git stash` in this worktree set: the stash stack is shared.
- Older history (Bonsai, Inkling fork work, benchmarks on the custom branch) is in `.ai/archive/HANDOFF-custom-branch.md`.
