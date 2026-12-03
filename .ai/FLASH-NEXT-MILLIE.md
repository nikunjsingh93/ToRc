# Flash Next and Millie 2: research notes (2026-12-02)

Background notes only. Nothing here was built or run in ToRc. Source: arXiv 2611.41874 ("Millie 2: Streaming a
177-Billion-Parameter Language Model on Phones at Million-Token Context", Ben Krause, LLMs For All, 30 Nov 2026) and the
repo https://github.com/llmsforall/millie-runtime (MIT, built on llama.cpp). The numbers are the author's own reports;
none were reproduced here.

## What they report

- Model: Qwen3.8-Flash-Next (177B text parameters: 48 layers, 512 routed experts per layer with 10 chosen, one shared
  expert; 51.2B of the parameters are bigram and trigram embedding tables read a few rows per token; about 6.7B
  parameters used per token).
- iPhone 18 Pro (12 GB RAM): Q3 file 14.1 tok/s at short context (first 128 tokens), 8.84 tok/s averaged over 8,192
  tokens, 9.9 to 15.5 tok/s on a 1M-token document depending on the table row. Ternary file 10.8 tok/s. REDMAGIC 12 Pro
  (16 GB, NPU, up to 3 MTP drafts): Q3 about 9.9 tok/s short. 24 GB M5 MacBook Air: 20.0 tok/s at 6.8 GiB peak.
- Files: Q3 56.3 GB (2.54 effective bits per weight), Ternary 36.9 GB (1.66). Hugging Face `llmsforall/Millie-2-Q3` and
  `Millie-2-Ternary`; the LICENSE file is the Qwen Community License 1.0.

## How (the techniques)

1. Small resident expert pool: only 32 experts per layer (48 for ternary) are in RAM (about 2.9 GB of 46.3 GB of experts);
   the other experts stay on SSD. Total working set about 5.5 GB.
2. Residency bias: the router adds a bonus (+1.5) to the scores of experts already in RAM, so they are picked more often.
   This changes outputs (about 0.07 nats/token KL against the parent on the Mac sweep), so it is paired with training.
3. Lookahead admission: a rank-8 LoRA on the destination router predicts, one layer early, which experts will be needed;
   reads for the nominees start while the previous layer is still computing. The final choice of the 10 experts is made
   at the destination layer from the resident pool with the real input. Trained against the parent's routing.
4. Recovery training: weight codes stay fixed and only per-group scales (log-parameterised) are trained, under the same
   expert limits as on the phone (about 39M tokens for Q3, 100M for ternary, distilled from the parent).
5. Quantization: routed experts 3.07 bits (8-level code, groups of 128), n-gram tables 1.07 bits (binary), other matrices
   4.53 bits (groups of 16). The n-gram tables stay on flash and only the indexed rows are read.
6. Residency-Biased Attention for the KV cache past the resident pool (4-token blocks, reference index in RAM, full KV on
   storage). Only matters beyond ordinary contexts (it starts past 4,096 tokens in the runtime docs).
7. Layer-major prefill (a window of prompt tokens goes through one layer at a time, the layer's experts loaded once).

## What ToRc already has

`EXPERT-CACHE.md`: an owned expert cache with unbuffered reads, CLOCK with frequency hints, a per-machine usage file
that warms it, and next-layer `read_ahead`. MTP drafting exists. Millie's custom quant types are not supported by ToRc;
the paper's quality depends on training that cannot be reproduced here.

## Files that exist (checked on Hugging Face on 2026-12-02)

The 77.88 GiB (83.6 GB) unsloth UD-IQ3_XXS is what was run on this machine earlier; it was too heavy for 48 GB. Smaller
ToRc-loadable options: ISTA-DASLab GSQ-RCO Q2_0 (61.9 GiB), GSQ-RCO IQ2_XS (63.4), unsloth UD-IQ1_M (63.3); IQ1_S is not
supported. Every unsloth and ISTA quant listed shares one 28.8 GB shard with the same hash, likely the n-gram tables kept
at fixed precision (an inference, not verified): that is why those files stay near 62 GiB while Millie's is 52 GiB.

## Decision (user, 2026-12-02)

No smaller quant and no download: the user does not want a smaller quant for Flash Next.

## If this is picked up later

1. Measure first: with a Flash Next file loaded, record load time, prompt read and write speed, expert cache hits and
   misses, and the share of each token spent waiting on the SSD (`ecache` stats).
2. Try residency bias as an opt-in switch with a small bias and a pool that fits RAM; measure KL against the unbiased
   model and tok/s. Expect a quality cost that Millie recovered by training.
3. Try a free lookahead guess (the previous token's routing) before anything that needs training.
