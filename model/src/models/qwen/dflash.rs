//! dflash.rs - the DFlash drafter (Ling 3.0's UBTree draft file, architecture `dflash`).
//!
//! A DFlash draft is a small plain transformer without embeddings or a head of its own: it shares the main model's
//! `token_embd` and `output`. Its KV cache holds, for every committed token, a key/value pair projected from the
//! *concatenation of the inputs of `target_layers` of the main model* at that token (5 x 1536 wide through `fc`,
//! RMS-normed once): the draft therefore sees the main model's own layer states, not its own. To draft, one block of
//! `1 + k` rows - the last committed token followed by `k` mask tokens - runs through the draft's layers with
//! attention over the cache rows plus the block itself in **both directions** (the block is not causal); each row's
//! logits suggest the token after its position. One block pass proposes k tokens, which the main model verifies in
//! one `Model::verify` block.
//!
//! The llama.cpp driver (common/speculative.cpp, `VARIANT_DFLASH`) is the reference; llama.cpp also caches the noise
//! rows it drafted and lets rejected ones stay in the cache. This file never caches block rows: the cache holds
//! injected rows only, in committed order, with no holes.
//!
//! The cache matches the attention cache's shape: int8 rows with one scale per (row, KV head), read by the same
//! integer kernels fattn's fast scores use. It is also a sliding window: `load`'s `win` caps the rows, and `inject`
//! drops the oldest ones when the window fills. The drafter sees the anchor's neighbourhood; everything further
//! back reaches a draft through the anchor's own target features. Bit-exactness is unaffected either way - the main
//! model verifies every proposal.

use crate::hparams::Hparams;
use crate::layers::attn::quant8;
use crate::layers::fattn::{FAST_HD_MAX, drafter_dots, drafter_quantize};
use crate::moe::{Mat, MoeLayer, apply_group_multi, moe_tokens};
use crate::ops::{rms_norm, rms_norm_inplace, rope_neox, rope_pairs, rope_row};
use crate::weights::Weights;
use format::meta::Meta;
use format::{BlockKind, Result, err};
use kernels::{Q8, QK, ops as kops};

pub struct Dflash {
    /// the draft file's weights, tensors and metadata
    w: Weights,
    pub h: Hparams,
    /// the mask token that fills the block after the anchor (the draft's padding token id)
    pub mask: u32,
    /// the main model's layer inputs the draft reads, ascending
    pub target_layers: Vec<u32>,
    /// the draft's own maximum block (`dflash.block_size`; k = block_size - 1 mask rows)
    pub block_size: usize,
    /// enc.output_norm, after fc, and the draft's own final norm
    enc_norm: Vec<f32>,
    out_norm: Vec<f32>,
    attn_norm: Vec<Vec<f32>>,
    ffn_norm: Vec<Vec<f32>>,
    q_norm: Vec<Vec<f32>>,
    k_norm: Vec<Vec<f32>>,
    /// each layer's dense FFN, stored by the converter as the layer's one expert (like qwen35)
    moe: Vec<MoeLayer>,
    /// the injected cache: per layer and KV head, one int8 row per cached token, keys normed and rotated at their
    /// positions; `cks`/`cvs` hold the rows' scales
    ck: Vec<Vec<Vec<i8>>>,
    cks: Vec<Vec<Vec<f32>>>,
    cv: Vec<Vec<Vec<i8>>>,
    cvs: Vec<Vec<Vec<f32>>>,
    /// the most rows the cache holds: the sliding window (the whole context when `load` gets no smaller window)
    capw: usize,
    /// rows the window currently holds
    nrs: usize,
    /// positions injected so far: the next injected row sits at position `total` in the main model's stream
    total: usize,
}

impl Dflash {
    /// The draft: a `dflash` file converted to .torc (BF16 drafts are requantized to Q8_0 before converting), with
    /// the cache holding at most `win` rows (the main model's context when `win` is larger).
    pub fn load(path: &str, n_ctx: usize, win: usize) -> Result<Dflash> {
        // mapped whole, no expert cache of its own, like the MTP draft file (it has neither token_embd nor output, so
        // the head layout paths must not touch it)
        let w = Weights::load_with(path, false)?;
        let meta = Meta::parse(&w.file.metadata)?;
        let arch = meta.str("general.architecture").unwrap_or("");
        if arch != "dflash" {
            return err(format!("{path}: architecture {arch} is not a dflash draft"));
        }
        let h = Hparams::from_file(&w.file)?;
        let mask = meta
            .u32("tokenizer.ggml.padding_token_id")
            .ok_or_else(|| format::Error(format!("{path}: no padding token id to use as the draft's mask")))?;
        let target_layers = meta
            .ints("dflash.target_layers")
            .ok_or_else(|| format::Error(format!("{path}: no dflash.target_layers")))?;
        let target_layers: Vec<u32> = target_layers.into_iter().map(|v| v as u32).collect();
        let block_size = meta.u32("dflash.block_size").unwrap_or(16) as usize;
        if !(2..=32).contains(&block_size) {
            return err(format!("{path}: dflash.block_size {block_size} out of range"));
        }
        if target_layers.is_empty() || target_layers.windows(2).any(|w| w[0] >= w[1]) {
            return err(format!("{path}: dflash.target_layers {target_layers:?} must be ascending"));
        }
        let layer = |s: &str| -> Result<Vec<f32>> { w.need(s)?.f32s() };
        let (enc_norm, out_norm) = (layer("enc.output_norm.weight")?, layer("output_norm.weight")?);
        let (mut attn_norm, mut ffn_norm, mut q_norm, mut k_norm, mut moe) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for l in 0..h.n_layer {
            attn_norm.push(w.layer(l, "attn_norm.weight")?.f32s()?);
            ffn_norm.push(w.layer(l, "ffn_norm.weight")?.f32s()?);
            q_norm.push(w.layer(l, "attn_q_norm.weight")?.f32s()?);
            k_norm.push(w.layer(l, "attn_k_norm.weight")?.f32s()?);
            // the converter gathered the layer's dense ffn_gate/up/down into a one-expert pack, on the block
            let g = w
                .file
                .blocks
                .iter()
                .find(|b| b.layer == l && b.kind == BlockKind::Moe && b.experts.is_some())
                .or_else(|| w.file.blocks.iter().find(|b| b.layer == l && b.experts.is_some()))
                .and_then(|b| b.experts)
                .ok_or_else(|| format::Error(format!("{path}: draft layer {l}: no feed-forward record")))?;
            moe.push(MoeLayer::load(&w, l, g)?);
        }
        let (nkv, hd) = (h.n_head_kv as usize, h.head_dim as usize);
        // the window always holds at least one whole draft block
        let capw = win.clamp(1, n_ctx.max(1)).max(block_size);
        let nl = h.n_layer as usize;
        Ok(Dflash {
            w,
            h,
            mask,
            target_layers,
            block_size,
            enc_norm,
            out_norm,
            attn_norm,
            ffn_norm,
            q_norm,
            k_norm,
            moe,
            ck: vec![vec![vec![0i8; capw * hd]; nkv]; nl],
            cks: vec![vec![vec![0.0f32; capw]; nkv]; nl],
            cv: vec![vec![vec![0i8; capw * hd]; nkv]; nl],
            cvs: vec![vec![vec![0.0f32; capw]; nkv]; nl],
            capw,
            nrs: 0,
            total: 0,
        })
    }

    /// The window's width in rows (the capture cap: features older than this are dropped before injection).
    pub fn window_cap(&self) -> usize {
        self.capw
    }

    /// The committed rows the cache still holds: the window's tail of the rows injected so far.
    pub fn rows(&self) -> usize {
        self.nrs
    }

    pub fn reset(&mut self) {
        self.nrs = 0;
        self.total = 0;
    }

    /// Inject n rows: `feat` is the main model's capture of those rows - one block of n x d_model per target layer,
    /// in the order `target_layers` gives - read at positions `total + skip_before..` of the main model's stream
    /// (`skip_before` counts rows a capped capture dropped before they reached here; the round loop injects the kept
    /// rows of each verify block and the prompt's captured rows after the prefill, so the stream never reorders).
    pub fn inject(&mut self, feat: &[f32], n: usize, skip_before: usize) -> Result<()> {
        let h = self.h.clone();
        let (dm, nkv, hd) = (h.d_model as usize, h.n_head_kv as usize, h.head_dim as usize);
        let kvd = nkv * hd;
        let wide = self.target_layers.len() * dm;
        if feat.len() != self.target_layers.len() * n * dm {
            return err(format!("dflash inject: {} feature values for {n} rows", feat.len()));
        }
        // rows older than the whole window are dropped before they cost anything: only the window's tail of the
        // injected block is computed and stored
        let np = n;
        let off = np.saturating_sub(self.capw);
        let n = np - off;
        // window: drop the oldest rows until the n new ones fit; positions never skip, so dropping is a shift
        let mut keep = self.nrs;
        if keep + n > self.capw {
            let drop = keep + n - self.capw;
            for l in 0..self.ck.len() {
                for k in 0..nkv {
                    self.ck[l][k].copy_within(drop * hd..keep * hd, 0);
                    self.cv[l][k].copy_within(drop * hd..keep * hd, 0);
                    self.cks[l][k].copy_within(drop..keep, 0);
                    self.cvs[l][k].copy_within(drop..keep, 0);
                }
            }
            keep -= drop;
        }
        // join the layer blocks into rows: token t has its 5 x 1536 features next to each other for fc
        let mut fr = crate::scratch::buf::<f32>("dflash.fr", n * wide);
        for (i, _) in self.target_layers.iter().enumerate() {
            for t in 0..n {
                fr[t * wide + i * dm..t * wide + (i + 1) * dm]
                    .copy_from_slice(&feat[i * np * dm + (off + t) * dm..][..dm]);
            }
        }
        // fc, then the one norm every injected row shares (llama's build_inject does the same)
        let mut xn = crate::scratch::buf::<f32>("dflash.x", n * dm);
        let mut xq = Q8::new(n * (wide / QK));
        for t in 0..n {
            kops::q8k_quantize(
                &fr[t * wide..(t + 1) * wide],
                xq.view_mut().sub(t * (wide / QK)..(t + 1) * (wide / QK)),
            );
        }
        let fc = self.w.need("fc.weight")?;
        apply_group_multi(&mut [(Mat::of(&fc), &mut xn[..])], xq.view(), n);
        for t in 0..n {
            rms_norm_inplace(&mut xn[t * dm..(t + 1) * dm], &self.enc_norm, h.eps);
        }
        // the injected rows' fc output is dm wide: a quantized buffer of its own for the k and v products
        let mut xq2 = Q8::new(n * (dm / QK));
        for t in 0..n {
            kops::q8k_quantize(&xn[t * dm..(t + 1) * dm], xq2.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)));
        }
        // each layer: K and V of the row, K normed per head and rotated at the row's position, into the cache
        let half = (h.n_rot / 2) as usize;
        for l in 0..h.n_layer as usize {
            let (tk, tv) = (self.w.layer(l as u32, "attn_k.weight")?, self.w.layer(l as u32, "attn_v.weight")?);
            let mut kk = crate::scratch::buf::<f32>("dflash.kk", n * kvd);
            let mut vv = crate::scratch::buf::<f32>("dflash.vv", n * kvd);
            let mut jobs = [(Mat::of(&tk), &mut kk[..]), (Mat::of(&tv), &mut vv[..])];
            apply_group_multi(&mut jobs, xq2.view(), n);
            for t in 0..n {
                let (pos, w) = (self.total + skip_before + off + t, keep + t);
                let (mut cs, mut sn) = (vec![0.0f32; half], vec![0.0f32; half]);
                rope_row(&mut cs, &mut sn, pos as u32, h.n_rot, h.rope_base);
                for k in 0..nkv {
                    let mut v = kk[t * kvd + k * hd..t * kvd + (k + 1) * hd].to_vec();
                    rms_norm_inplace(&mut v, &self.k_norm[l], h.eps);
                    if h.rope_pairs {
                        rope_pairs(&mut v, h.n_rot as usize, &cs, &sn);
                    } else {
                        rope_neox(&mut v, h.n_rot as usize, &cs, &sn);
                    }
                    self.cks[l][k][w] = quant8(&v, &mut self.ck[l][k][w * hd..w * hd + hd]);
                    self.cvs[l][k][w] =
                        quant8(&vv[t * kvd + k * hd..t * kvd + (k + 1) * hd], &mut self.cv[l][k][w * hd..w * hd + hd]);
                }
            }
        }
        self.nrs = keep + n;
        self.total += skip_before + np;
        Ok(())
    }

    /// One draft pass: the block [last at pos0, `k` mask rows after it] through the draft, and each row's best token
    /// as a proposal. `main` gives the shared embedding and the shared head. The block's own rows are never cached.
    pub fn propose(&mut self, main: &Weights, last: u32, pos0: u32, k: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let h = self.h.clone();
        let (dm, nh, nkv, hd) = (h.d_model as usize, h.n_head as usize, h.n_head_kv as usize, h.head_dim as usize);
        let (qd, kvd, group) = (nh * hd, nkv * hd, nh / nkv);
        let n = k + 1;
        if n > self.capw {
            return err(format!("dflash propose: block of {n} rows wider than the draft window {}", self.capw));
        }
        // the block's rows: the anchor's embedding and the mask's
        let toks = std::iter::once(last).chain(std::iter::repeat(self.mask)).take(n).collect::<Vec<_>>();
        let emb = main.need("token_embd.weight")?;
        let rb = emb.row_bytes();
        let raw = main.table_rows("token_embd.weight", &toks)?;
        let mut x = vec![0.0f32; n * dm];
        for t in 0..n {
            kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut x[t * dm..(t + 1) * dm]);
        }
        let half = (h.n_rot / 2) as usize;
        let mut xn = vec![0.0f32; n * dm];
        let mut xq = Q8::new(n * (dm / QK));
        let mut big = vec![0.0f32; n * qd];
        let mut kk = vec![0.0f32; n * kvd];
        let mut vv = vec![0.0f32; n * kvd];
        let mut kn = vec![0.0f32; n * kvd];
        let mut att = vec![0.0f32; n * qd];
        for l in 0..h.n_layer as usize {
            for t in 0..n {
                rms_norm(&mut xn[t * dm..(t + 1) * dm], &x[t * dm..(t + 1) * dm], &self.attn_norm[l], h.eps);
                kops::q8k_quantize(&xn[t * dm..(t + 1) * dm], xq.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)));
            }
            let (tq, tk, tv) = (
                self.w.layer(l as u32, "attn_q.weight")?,
                self.w.layer(l as u32, "attn_k.weight")?,
                self.w.layer(l as u32, "attn_v.weight")?,
            );
            let mut jobs = [(Mat::of(&tq), &mut big[..]), (Mat::of(&tk), &mut kk[..]), (Mat::of(&tv), &mut vv[..])];
            apply_group_multi(&mut jobs, xq.view(), n);
            // q and K normed per head and rotated at their own positions (the rows' rope positions are the main
            // model's, even though the block attends as if every row could see all of it)
            for t in 0..n {
                let (mut cs, mut sn) = (vec![0.0f32; half], vec![0.0f32; half]);
                rope_row(&mut cs, &mut sn, pos0 + t as u32, h.n_rot, h.rope_base);
                for q in 0..nh {
                    let mut v = big[t * qd + q * hd..t * qd + (q + 1) * hd].to_vec();
                    rms_norm_inplace(&mut v, &self.q_norm[l], h.eps);
                    if h.rope_pairs {
                        rope_pairs(&mut v, h.n_rot as usize, &cs, &sn);
                    } else {
                        rope_neox(&mut v, h.n_rot as usize, &cs, &sn);
                    }
                    big[t * qd + q * hd..t * qd + (q + 1) * hd].copy_from_slice(&v);
                }
                for k in 0..nkv {
                    let mut v = kk[t * kvd + k * hd..t * kvd + (k + 1) * hd].to_vec();
                    rms_norm_inplace(&mut v, &self.k_norm[l], h.eps);
                    if h.rope_pairs {
                        rope_pairs(&mut v, h.n_rot as usize, &cs, &sn);
                    } else {
                        rope_neox(&mut v, h.n_rot as usize, &cs, &sn);
                    }
                    kn[t * kvd + k * hd..t * kvd + (k + 1) * hd].copy_from_slice(&v);
                }
            }
            // attention over the cache rows and the whole block, both directions: the block's rows sit at the front
            // of its own positions and no row is held back from another. The cache rows are scored by the fast
            // scores' integer kernels (fattn), in groups of eight query rows; the block's few rows stay f32.
            let scale = 1.0f32 / (hd as f32).sqrt();
            let nrs = self.rows();
            let len = nrs + n;
            let mut sc = vec![0.0f32; 8 * len];
            let mut sums = vec![[0i32; 8]; nrs];
            for kh in 0..nkv {
                let (ckh, csh) = (&self.ck[l][kh], &self.cks[l][kh]);
                let (cvh, vs) = (&self.cv[l][kh], &self.cvs[l][kh]);
                for c in (0..group * n).step_by(8) {
                    let m = 8.min(group * n - c);
                    let (mut q16, mut step) = ([[0i16; FAST_HD_MAX]; 8], [0.0f32; 8]);
                    for u in 0..m {
                        let i = c + u;
                        let (qh, j) = (kh * group + i / n, i % n);
                        step[u] = drafter_quantize(&big[j * qd + qh * hd..j * qd + qh * hd + hd], &mut q16[u][..hd]);
                    }
                    drafter_dots::<8>(ckh, nrs, &q16, hd, &mut sums);
                    for r in 0..nrs {
                        let ksc = csh[r] * scale;
                        for u in 0..m {
                            sc[u * len + r] = sums[r][u] as f32 * step[u] * ksc;
                        }
                    }
                    for b in 0..n {
                        for u in 0..m {
                            let i = c + u;
                            let (qh, j) = (kh * group + i / n, i % n);
                            sc[u * len + nrs + b] = kops::dot_f32(
                                &big[j * qd + qh * hd..j * qd + qh * hd + hd],
                                &kn[b * kvd + kh * hd..b * kvd + kh * hd + hd],
                            ) * scale;
                        }
                    }
                    for u in 0..m {
                        let i = c + u;
                        let (qh, j) = (kh * group + i / n, i % n);
                        let row = &mut sc[u * len..u * len + len];
                        let mut mx = f32::MIN;
                        for v in row.iter() {
                            mx = mx.max(*v);
                        }
                        let mut sum = 0.0f32;
                        for v in row.iter_mut() {
                            *v = (*v - mx).exp();
                            sum += *v;
                        }
                        let inv = 1.0f32 / sum;
                        let out = &mut att[j * qd + qh * hd..j * qd + qh * hd + hd];
                        out.fill(0.0);
                        for r in 0..nrs {
                            let coef = row[r] * inv * vs[r];
                            if coef == 0.0 {
                                continue;
                            }
                            let vr = &cvh[r * hd..r * hd + hd];
                            for (o, &x) in out.iter_mut().zip(vr) {
                                *o += coef * x as f32;
                            }
                        }
                        for b in 0..n {
                            let p = row[nrs + b] * inv;
                            if p == 0.0 {
                                continue;
                            }
                            let vr = &vv[b * kvd + kh * hd..b * kvd + kh * hd + hd];
                            for (o, &x) in out.iter_mut().zip(vr) {
                                *o += p * x;
                            }
                        }
                    }
                }
            }
            let to = self.w.layer(l as u32, "attn_output.weight")?;
            // att rows are qd wide, not dm: its own quantized buffer
            let mut xq2 = Q8::new(n * (qd / QK));
            for t in 0..n {
                kops::q8k_quantize(&att[t * qd..(t + 1) * qd], xq2.view_mut().sub(t * (qd / QK)..(t + 1) * (qd / QK)));
            }
            let mut ox = vec![0.0f32; n * dm];
            apply_group_multi(&mut [(Mat::of(&to), &mut ox[..])], xq2.view(), n);
            for t in 0..n {
                for i in 0..dm {
                    x[t * dm + i] += ox[t * dm + i];
                }
            }
            for t in 0..n {
                rms_norm(&mut xn[t * dm..(t + 1) * dm], &x[t * dm..(t + 1) * dm], &self.ffn_norm[l], h.eps);
                kops::q8k_quantize(&xn[t * dm..(t + 1) * dm], xq.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)));
            }
            moe_tokens(&self.w, &self.moe[l], &xn, xq.view(), &mut x, n)?;
        }
        // the main model's head over the block: proposals are argmaxes, so they are compared like the main model's
        // own greedy picks
        for t in 0..n {
            rms_norm(&mut xn[t * dm..(t + 1) * dm], &x[t * dm..(t + 1) * dm], &self.out_norm, h.eps);
            kops::q8k_quantize(&xn[t * dm..(t + 1) * dm], xq.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)));
        }
        let head = main.head()?;
        let nv = head.shape().1;
        let mut logits = vec![0.0f32; n * nv];
        apply_group_multi(&mut [(Mat::of(&head), &mut logits[..])], xq.view(), n);
        // the block's row at position pos0 + j proposes the token sitting at pos0 + j, so the k proposals are the
        // answers of rows 1..k (the anchor's own row re-predicts the token already committed at pos0). Alongside each
        // proposal its softmax confidence: the driver can drop the tail of a row of proposals it doubts (dconf=).
        let mut ids = Vec::with_capacity(k);
        let mut confs = Vec::with_capacity(k);
        for j in 1..=k {
            let row = &logits[j * nv..(j + 1) * nv];
            let a = crate::ops::argmax(row) as usize;
            let sum: f32 = row.iter().map(|v| (v - row[a]).exp()).sum();
            ids.push(a as u32);
            confs.push(1.0 / sum);
        }
        Ok((ids, confs))
    }
}
