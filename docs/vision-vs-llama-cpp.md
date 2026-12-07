# Vision tower against llama.cpp, node by node

Ground truth: `llama-mtmd-debug` from llama.cpp `4663f9c` built on am08 (Release, `-DLLAMA_BUILD_MTMD=ON -DLLAMA_BUILD_TOOLS=ON`, no GPU):

```
bin/llama-mtmd-debug -m ~/llm-models/Qwen3.6-35B-A3B-UD-IQ4_NL.gguf \
    --mmproj ~/llm-models/mmproj-Qwen3.6-35B-A3B-F16.gguf \
    -p encode -n 64 --image rainbow -t 8 --no-warmup > golden-rainbow-64.log
```

`-p encode -n 64 --image rainbow` is the tool's own synthetic picture (hue by angle, saturation by radius), 64 x 64, so 4 x 4 patches of 16 px, 16 tokens in the tower, 4 after the 2 x 2 merge. Every node the graph runs prints its shape and the sum of its elements: 823 nodes, 3129 sums.

ToRc: `cargo run --release -p torc-model --bin torc-vit -- ~/llm-models/mmproj-Qwen3.6-35B-A3B-F16.gguf rainbow 64 8` prints the same stages, from the same file, with every weight requantised to Q8_0 at load.

| stage | llama.cpp sum | ToRc sum | difference |
|---|---|---|---|
| picture -> patches (conv, no bias) | - | 72.5945 | third check below |
| patches + conv bias + position table | 265.3819 | 265.5004 | 0.04% |
| block 0 output | 523.4829 | 521.5382 | 0.37% |
| block 1 output | 685.0334 | 684.4676 | 0.08% |
| block 2 output | 592.3565 | 592.0469 | 0.05% |
| block 3 output | 490.3730 | 490.2288 | 0.03% |
| block 4 output | 378.6462 | 378.1853 | 0.12% |
| block 5 output | 207.2546 | 207.0057 | 0.12% |
| block 6 output | 179.7785 | 180.4931 | 0.40% |
| block 7 output | 110.4622 | 110.8738 | 0.37% |
| block 8 output | 14.6976 | 14.8206 | 0.84% |
| block 9 output | 3.9831 | 5.0203 | 26.04% |
| block 10 output | -24.9740 | -25.0544 | 0.32% |
| block 11 output | -2.9463 | -2.8447 | 3.45% |
| block 12 output | 36.7682 | 36.5882 | 0.49% |
| block 13 output | -17.4925 | -18.4853 | 5.68% |
| block 14 output | 71.7827 | 70.9342 | 1.18% |
| block 15 output | 205.3598 | 204.3588 | 0.49% |
| block 16 output | 435.1297 | 434.0735 | 0.24% |
| block 17 output | 547.0585 | 547.0814 | 0.00% |
| block 18 output | 553.7834 | 554.7339 | 0.17% |
| block 19 output | 542.6493 | 542.8139 | 0.03% |
| block 20 output | 472.8568 | 475.1636 | 0.49% |
| block 21 output | 702.2067 | 707.3078 | 0.73% |
| block 22 output | 1203.2203 | 1209.9112 | 0.56% |
| block 23 output | 1686.7445 | 1691.1351 | 0.26% |
| block 24 output | 2845.7441 | 2850.9845 | 0.18% |
| block 25 output | 2806.6553 | 2814.7217 | 0.29% |
| block 26 output | 45108.2695 | 45305.7242 | 0.44% |
| block 0 attn out | 137.6392 | 137.7007 | 0.04% |
| block 0 attn + residual | 221.2044 | 220.4577 | 0.34% |
| block 0 up (no bias) | 29297.5332 | 29310.5440 | 0.04% |
| block 0 up + bias + gelu | -2465.8616 | -2460.8081 | 0.20% |
| block 0 down | 178.2519 | 177.0526 | 0.67% |
| final LayerNorm | -4.1591 | -4.2005 | 0.99% |
| merger 4608->4608 + gelu | -66.3694 | -67.5407 | 1.76% |
| merger 4608->2048 + bias | 7.8790 | 8.0627 | 2.33% |

The conv has no single node in the reference to compare with (it runs as two halves, `v.patch_embd.weight` and `.1`, for the two frames of a video). A third implementation, plain f64 over the file's own f16 weights, gives 72.4691 for that stage; ToRc gives 72.5945 and the reference's two MUL_MAT nodes add to 72.4754.

Nothing here is bit-identical, and it is not meant to be: the mmproj arrives as f16 and ToRc multiplies Q8_0 weights against Q8 activations, which is the same path every other model in the engine takes. What is pinned is the shape of the computation - the same nodes in the same order, agreeing to the tenths of a percent that 8 bits cost, with no drift across 27 blocks.

## The same numbers value by value

A sum can match while the rows are in the wrong order, so the check is repeated on the values themselves.
`inp_pos_emb` in the reference is `inp` in ToRc — the patches after the convolution, the convolution's bias and the
learned position table, before the first block:

```
reference  [ 0.1393, -0.3054, -0.0733, ...,  0.0491, -0.1017,  0.0152]
ToRc       [ 0.1418, -0.3067, -0.0734, ...,  0.0507, -0.1023,  0.0182]
reference  [ 0.0807, -0.2734, -0.0062, ..., -0.0265, -0.2389, -0.0219]
ToRc       [ 0.0826, -0.2747, -0.0062, ..., -0.0245, -0.2394, -0.0187]
reference  [ 0.1308, -0.2910, -0.0629, ...,  0.0195, -0.1877,  0.0148]
ToRc       [ 0.1339, -0.2922, -0.0622, ...,  0.0206, -0.1888,  0.0181]
```

and after the first block (`layer_out-0` / `blk.0.res2`):

```
reference  [-0.0644, -0.1751, -0.2288, ...,  0.0809,  0.4013,  0.2626]
ToRc       [-0.0643, -0.1784, -0.2296, ...,  0.0795,  0.3965,  0.2671]
reference  [-0.0752, -0.0090, -0.0129, ...,  0.0406,  0.1103,  0.1640]
ToRc       [-0.0797, -0.0110, -0.0180, ...,  0.0451,  0.1065,  0.1657]
reference  [-0.0567, -0.1647, -0.1268, ...,  0.0814,  0.1447,  0.2284]
ToRc       [-0.0584, -0.1683, -0.1256, ...,  0.0833,  0.1373,  0.2299]
```

First three and last three features of each of the 16 token rows, in both. Row for row and position for position: the
patch order, the resize of the 48 x 48 position table to a 4 x 4 grid and the 2 x 2 merge all sit where the reference
puts them.

## One line to read the percentages right

Blocks 9 and 11 show a large percentage because their sums almost cancel (3.98 and -2.95 out of 18432 values whose
magnitudes run to hundreds). The value-by-value comparison above, and the per-element bound in the unit test
`products_keep_their_shape`, are the measure that means something there.

## The cost, and the same bits at every thread count

`torc-vit` release build, am08 (8 physical cores, 16 SMT threads). The picture is llama.cpp's own
`tools/mtmd/test-1.jpeg` (640x488, resized to 640x512 = 1280 patches, 320 tokens after the merge).

| | 1 thread | 8 threads | 16 threads |
|---|---|---|---|
| mmproj in, requantised | 2.8 s (one-off, any thread count) | | |
| 64x64 rainbow, 16 patches | 0.21 s | 0.07 s | - |
| 640x512 jpeg, 1280 patches | 63.2 s | 13.6 s | 14.0 s |

The output rows are written to a file (`--out`) and hashed. 1, 8 and 16 threads give the same md5, and the same md5 as
before the per-element stages were put in the pool:

```
ec867316583a4c48e4ec47ec51bd0aea  embT-1.bin embT-8.bin embT-16.bin embP-8.bin embP-1.bin embP-8.bin
```

That is the picture-side form of `torc-repeat`: the same input at the same thread count and at different thread counts
gives the same bits, because the products are dealt by rows and each row's sum keeps its order.

Per-element stages (norm, bias, gelu, the Q8 quantisation, rope) were moved into the pool as a measurement, not as a
guess: they halve on their own (0.038 s to 0.018 s for the gelu stage of one block, 0.006 s to 0.003 s for a LayerNorm)
and the whole moved 14.6 s to 13.6 s, because the products dominate. Where the products sit: 0.36 s for a block's QKV
product over 1280 vectors, which is 14 GMAC/s over 8 threads. That is the portable multi-row loop, not a tuned one: the
fast gemm paths in `dot_multi_rows` are for Q4_K, Q5_K and Q4_0 (`kernels`' SMMLA and NEON gemms), and Q8_0 weights fall
through to the generic case. Giving the tower a fast product is a kernels change and a quality question at the same
time - it is the follow-up, not part of this change.

## Every stage, value by value

`torc-vit --probe` prints, for each stage, three rows at each end of the stage and three features at each end of a
row - the same shape `llama-mtmd-debug` prints, so the two dumps line up. `tools/vision/anchorcmp.py` compares them.
That is a separate check from the sums, because a sum can match while the rows are in the wrong order, or while one
row is wrong and another one cancels it. 64x64 rainbow, 16 patches, 8 threads; every stage of the 31, of which these:

| torc stage | golden node | max diff | mean diff | mean of the values | mean over size |
|---|---|---|---|---|---|
| inp | inp_pos_emb | 0.0033 | 0.0014 | 0.1510 | 0.96% |
| blk.0.res2 | layer_out-0 | 0.0074 | 0.0027 | 0.1292 | 2.12% |
| blk.4.res2 | layer_out-4 | 0.0162 | 0.0038 | 0.1302 | 2.91% |
| blk.9.res2 | layer_out-9 | 0.0154 | 0.0052 | 0.2084 | 2.51% |
| blk.13.res2 | layer_out-13 | 0.0235 | 0.0082 | 0.3535 | 2.31% |
| blk.17.res2 | layer_out-17 | 0.0370 | 0.0122 | 0.4983 | 2.46% |
| blk.21.res2 | layer_out-21 | 0.0531 | 0.0214 | 0.8017 | 2.67% |
| blk.25.res2 | layer_out-25 | 0.0844 | 0.0307 | 1.0624 | 2.89% |
| blk.26.res2 | layer_out-26 | 0.7247 | 0.0777 | 4.2713 | 1.82% |
| post_ln | norm_b-27 | 0.0044 | 0.0012 | 0.0273 | 4.26% |
| mm0 | ffn_gelu | 0.0708 | 0.0143 | 0.0419 | 34.08% |
| emb | node_822 | 0.0920 | 0.0178 | 0.0689 | 25.76% |

The full run is in the shape above: the mean difference per value is 0.0014 at the input and 0.078 at the last block,
and the values themselves grow much faster than that, so inside the 27 blocks the ratio stays between
1.8% and 3.4%.

Two things it settles that the sums did not:

- **layer 9 is fine.** Its sum looked 26% off because the reference sum there is 3.983: the values are around +-0.5
  and nearly cancel, so a sum is a meaningless denominator. Per value it is max 0.0154, mean 0.0052, in line with the
  blocks either side of it.
- **the merger is where the requantisation shows.** After the post-LN the features are small (mean absolute value
  0.03-0.07), so the same absolute error reads as 26-34%. In absolute terms it is 0.014-0.018 on the features the
  language model will read. That is the price of running the tower on Q8_0 instead of f16, as a number rather than
  as a promise.

Reproduce:

```
llama-mtmd-debug -m <text.gguf> --mmproj <mmproj.gguf> -p encode -n 64 --image <picture> -t 8 --no-warmup > golden.log
torc-vit <mmproj.gguf> rainbow 64 8 --probe > torc.log
python3 tools/vision/anchorcmp.py golden.log torc.log
```

## arm2 (Snapdragon X1-26-100, Ubuntu) too

The same release binary built there (`cargo build --release -p torc-model --bin torc-vit`, 43 s) run against the same
mmproj file:

| | 1 thread | 8 threads |
|---|---|---|
| mmproj in, requantised | 4.8 s | 4.8 s |
| 64x64 rainbow, 16 patches | - | 0.13 s |
| test-1.jpeg, 1280 patches | 41.1 s | 6.47 s |

and the rows it writes hash to the same bytes as am08's:

```
ec867316583a4c48e4ec47ec51bd0aea  arm2 1 thread, arm2 8 threads, am08 1/8/16 threads
85248237197ceb33f5b6003b17831aa3  arm2 8 threads, am08 1/4/8 threads
```

x86-64 and aarch64 agree bit for bit, which is what the integer inner loop of the Q8 product buys: the dot is exact in
int, and only the outer f32 accumulation order could differ - it does not, because the products are dealt by rows.

## From the picture to the prompt

The tower's rows reach the language model the way the reference implementation's batch does, one step at a time:

| step | here | in llama.cpp |
|---|---|---|
| the marker in the prompt | `<|vision_start|><|image_pad|><|vision_end|>`, one per picture part (`chat/format.rs::content_text`) | the model's own chat template, then `mtmd_tokenize` |
| expansion | that one pad becomes one pad per `nx` x `ny` grid cell (`Engine::apply_images`) | the batch's image chunk, `n_tokens()` of them |
| the rows | `Model::set_vision`, and `std_embed` writes them where the vocabulary row would have gone | the batch's `embd`, which replaces the token lookup |
| the planes of a picture token | `[t, h, w, 0]` with `t = pos_0`, `h = pos_0 + i / nx`, `w = pos_0 + i % nx` | `mtmd_image_tokens_get_decoder_pos`, `mtmd.cpp:5083` (MROPE: `t = pos_0`, `x = pos_0 + i % nx`, `y = pos_0 + i / nx`) |
| which rope pairs take which plane | `rope.dimension_sections` (`[11, 11, 10, 0]` in this file) read into `Hparams::rope_sections`: pairs 0..11 the first plane, 11..22 the second, 22..32 the third; the fourth gets no pairs | the server's batch maps `y -> section 1, x -> section 2` (`server-context.cpp:1020`, `mtmd.cpp:5129`) |
| the position after a picture | `pos_0 + max(nx, ny)`, not one past its last pad | `mtmd_image_tokens_get_n_pos`, `mtmd.cpp:5153` |

`nx` and `ny` are the grid after the merger, not the patch grid: the rows the merger writes and the placeholders that
carry them are one and the same count.

## Checked against the reference, and what genuinely differs

Three things a reader would reasonably expect to differ, checked at llama.cpp `4663f9c` rather than assumed:

- **where the grid's base position comes from**: the reference splits the prompt into a text chunk
  (`<|vision_start|>`, `mtmd.cpp:1117`) and an image chunk, and takes the image chunk's `pos_0` from
  `pos_next()` (`server-context.cpp:1012`) - the position one past `vision_start`. Here `vision_start` and
  `vision_end` are ordinary prompt tokens whose planes advance like any text token's, and the grid's `start` is the
  position after `vision_start`: the same number. `vision_end` then sits at `start + max(nx, ny)`, which is also
  where the reference's next token lands, since an image chunk advances `pos_next` by `max(nx, ny)`.
- **leading alignment pads**: the reference adds `lead_pad = align - 1 - (n_past % align)` IMAGE_PADs before the
  first image (`mtmd.cpp:2090`), which reads as a general rule until you see the guard around it: it is
  `PROJECTOR_TYPE_DEEPSEEK4V` only (its CSA compresses text in blocks of 4; the layout lives in
  `tools/mtmd/models/deepseek4v.cpp`). Qwen's chunks carry no lead pads, so there is nothing to port.
- **the tower's size choice**: the reference's `smart_resize` (`mtmd-image.cpp:865`) rounds each side to the
  *nearest* multiple of `patch * merge` before the pixel bounds, and only ever rounds down when shrinking past
  `max_pixels` or up when growing to `min_pixels`. This rounds up at the end instead, and caps one picture at
  `MAX_TOKENS = 1024` language-model tokens (`vision/encoder.rs`) - a ceiling the reference has no notion of,
  because it is not reading untrusted uploads over a socket. For sizes that are already whole blocks of 56 px the
  two agree exactly; elsewhere this can cost up to one block row per side more than the reference would.

A prompt without a picture touches none of it. `set_vision` stays empty, `pos4` stays `None`, and `attn_block_core`
calls `rope_row` exactly as it did; `rope_row_sections` over four equal planes gives that table bit for bit, which the
test in `layers/ops.rs` pins down.
