//! dspark.rs - Inkling 2's DSpark drafter (general.architecture dflash, with a markov head), after llama.cpp's
//! src/models/dspark.cpp (graph_inkling2, build_inkling2_head) and common/speculative.cpp (the DSpark loop).
//!
//! The drafter guesses the next tokens a block at a time, and the model checks them in one pass (serve.rs):
//! - Context: for every token the model has read, its inputs to four of the model's layers (target_layers: 5, 23, 41
//!   and the normalised output) are mixed per drafter layer (a softmax over learned weights), normalised, and turned
//!   into that layer's context keys and values (their own projections; keys normalised and rotated, NeoX RoPE). A
//!   fourth mix, normalised, is the token's context feature for the head.
//! - A block: the token just picked (the anchor, embedded as the model embeds it) and 7 learned mask rows, at the
//!   positions that follow, through 3 small transformer layers (q/k norms, RoPE, SiLU feed-forward). Every row of the
//!   block sees the whole block and the context keys (the window layers the last 1024 positions before the anchor).
//! - The head: rows 1..7 in turn. A small recurrent state reads [state, the markov embedding of the previous token,
//!   the row's hidden state, the context feature of the token before the anchor] and gives a correction added to the
//!   row's hidden state before the model's own output head; the best token is the next row's previous token.
//!
//! The model's head over the whole vocabulary would be read once per row. Here the hidden rows go through it together
//! once, and each row's correction is added only to the 64 best tokens of that product (the correction is small next
//! to it), which keeps a draft at about a fifth of a model step. A draft may then differ from llama.cpp's now and then;
//! the model's check makes every reply the model's own either way.

use super::inkling::{Inkling, Kv, MAX_BLOCK, REWIND, matvec_f32, prod, quant};
use crate::moe::Mat;
use crate::ops::{rms_norm, rope_neox, rope_row};
use crate::pool::SyncPtr;
use crate::weights::Weights;
use format::meta::{Meta, Value};
use format::{Result, err};
use kernels::ops as kops;

/// The candidates per row that get the head's correction.
const CANDIDATES: usize = 64;

#[derive(Clone, Debug)]
pub struct DsHp {
    pub n_layer: usize,
    pub d: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub ff: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub window: usize,
    pub swa: Vec<bool>,
    pub block: usize,
    /// the model's layers whose inputs are the context (the model's layer count names its normalised output)
    pub targets: Vec<usize>,
    pub rank: usize,
    pub n_vocab: usize,
    pub softcap: f32,
}

impl DsHp {
    pub fn from_meta(metadata: &[u8]) -> Result<DsHp> {
        let m = Meta::parse(metadata)?;
        if m.str("general.architecture") != Some("dflash") || m.u32("dflash.dspark.markov_rank").is_none() {
            return err("not an Inkling 2 DSpark drafter (dflash with a markov head)");
        }
        let need =
            |k: &str| m.arch_u32(k).map(|v| v as usize).ok_or_else(|| format::Error(format!("missing dflash.{k}")));
        let arr = |k: &str| -> Vec<Value> {
            match m.get(&format!("dflash.{k}")) {
                Some(Value::Array(_, v)) => v.clone(),
                _ => Vec::new(),
            }
        };
        let swa = arr("attention.sliding_window_pattern")
            .iter()
            .map(|x| matches!(x, Value::Bool(true)) || matches!(x, Value::Int(i) if *i != 0))
            .collect();
        let targets = arr("target_layers")
            .iter()
            .filter_map(|x| if let Value::Int(i) = x { Some(*i as usize) } else { None })
            .collect();
        let h = DsHp {
            n_layer: need("block_count")?,
            d: need("embedding_length")?,
            n_head: need("attention.head_count")?,
            n_kv: need("attention.head_count_kv")?,
            hd: need("attention.key_length")?,
            ff: need("feed_forward_length")?,
            eps: m.arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_base: m.arch_f32("rope.freq_base").unwrap_or(1e6),
            window: need("attention.sliding_window")?,
            swa,
            block: need("block_size")?,
            targets,
            rank: need("dspark.markov_rank")?,
            n_vocab: need("vocab_size_unpadded")?,
            softcap: m.arch_f32("final_logit_softcapping").unwrap_or(0.0),
        };
        if h.swa.len() != h.n_layer
            || h.block < 2
            || h.targets.len() < 2
            || h.n_kv == 0
            || !h.n_head.is_multiple_of(h.n_kv)
        {
            return err("dspark: a shape this file cannot run");
        }
        Ok(h)
    }
}

struct DLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ctx_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    kc_norm: Vec<f32>,
}

pub struct Dspark {
    pub h: DsHp,
    w: Weights,
    layers: Vec<DLayer>,
    mask: Vec<f32>,
    /// the mixing weights over the target layers, one row per drafter layer and a last for the head's context
    fuse: Vec<f32>,
    feat_norm: Vec<f32>,
    out_norm: Vec<f32>,
    joint: Vec<f32>,
    joint_b: Vec<f32>,
    hid: Vec<f32>,
    hid_b: Vec<f32>,
    /// the context keys and values of each drafter layer (rings on the window layers)
    kv: Vec<Kv>,
    n_ctx: usize,
    /// the head's context feature of the last token read, and its position
    feat: Vec<f32>,
    feat_pos: Option<usize>,
}

/// q/k head norm then NeoX RoPE at pos, for every head of a row.
fn norm_rope(row: &mut [f32], heads: usize, hd: usize, w: &[f32], eps: f32, pos: usize, base: f32) {
    let (mut cs, mut sn) = (vec![0.0f32; hd / 2], vec![0.0f32; hd / 2]);
    rope_row(&mut cs, &mut sn, pos as u32, hd as u32, base);
    for hh in 0..heads {
        let v = &mut row[hh * hd..(hh + 1) * hd];
        let src = v.to_vec();
        rms_norm(v, &src, w, eps);
        rope_neox(v, hd, &cs, &sn);
    }
}

impl Dspark {
    pub fn load(path: &str, n_ctx: usize) -> Result<Dspark> {
        let w = Weights::load(path)?;
        let h = DsHp::from_meta(&w.file.metadata)?;
        let f = |l: usize, s: &str| -> Result<Vec<f32>> { w.layer(l as u32, s)?.f32s() };
        let g = |s: &str| -> Result<Vec<f32>> { w.need(s)?.f32s() };
        let layers = (0..h.n_layer)
            .map(|l| {
                Ok(DLayer {
                    attn_norm: f(l, "attn_norm.weight")?,
                    ffn_norm: f(l, "ffn_norm.weight")?,
                    ctx_norm: f(l, "dflare_norm.weight")?,
                    q_norm: f(l, "attn_q_norm.weight")?,
                    k_norm: f(l, "attn_k_norm.weight")?,
                    kc_norm: f(l, "attn_k_ctx_norm.weight")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let kvd = h.n_kv * h.hd;
        let kv = (0..h.n_layer)
            .map(|l| {
                let cap = if h.swa[l] { (h.window + MAX_BLOCK + REWIND).min(n_ctx) } else { n_ctx };
                Kv { cap, ring: h.swa[l] && cap < n_ctx, k: vec![0.0; cap * kvd], v: vec![0.0; cap * kvd] }
            })
            .collect();
        let fuse = g("dspark_fuse.weight")?;
        if fuse.len() != h.targets.len() * (h.n_layer + 1) {
            return err("dspark: the mixing weights do not match the target layers");
        }
        Ok(Dspark {
            layers,
            mask: g("mask_embd.weight")?,
            fuse,
            feat_norm: g("dspark_norm.weight")?,
            out_norm: g("output_norm.weight")?,
            joint: g("joint_proj.weight")?,
            joint_b: g("joint_proj.bias")?,
            hid: g("dspark_hidden_out.weight")?,
            hid_b: g("dspark_hidden_out.bias")?,
            kv,
            n_ctx,
            feat: vec![0.0; h.d],
            feat_pos: None,
            h,
            w,
        })
    }

    /// The target layers whose inputs the drafter reads (Inkling::forward_rows' feat_layers).
    pub fn targets(&self) -> &[usize] {
        &self.h.targets
    }

    /// The mix of n rows of features (n x targets x d) by mixing row r, normalised by w: n x d.
    fn mixed(&self, feats: &[f32], n: usize, r: usize, w: &[f32]) -> Vec<f32> {
        let (d, nt) = (self.h.d, self.h.targets.len());
        let wr = &self.fuse[r * nt..(r + 1) * nt];
        let mx = wr.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let e: Vec<f32> = wr.iter().map(|&v| (v - mx).exp()).collect();
        let sum: f32 = e.iter().sum();
        let mut out = vec![0.0f32; n * d];
        let mut row = vec![0.0f32; d];
        for t in 0..n {
            row.fill(0.0);
            for (k, &ek) in e.iter().enumerate() {
                kops::axpy_f32(&mut row, ek / sum, &feats[(t * nt + k) * d..(t * nt + k + 1) * d]);
            }
            rms_norm(&mut out[t * d..(t + 1) * d], &row, w, self.h.eps);
        }
        out
    }

    /// The model's features of n tokens at positions pos0.. (n x targets x d): each drafter layer's context keys and
    /// values at those positions, and the last token's context feature.
    pub fn read(&mut self, feats: &[f32], n: usize, pos0: usize) -> Result<()> {
        let (d, hd, nkv) = (self.h.d, self.h.hd, self.h.n_kv);
        let kvd = nkv * hd;
        if n == 0 || pos0 + n > self.n_ctx || feats.len() != n * self.h.targets.len() * d {
            return err("dspark: features past the context or of the wrong size");
        }
        for l in 0..self.h.n_layer {
            let ctx = self.mixed(feats, n, l, &self.layers[l].ctx_norm);
            let xq = quant(&ctx, n, d);
            let (mut k, mut v) = (vec![0.0f32; n * kvd], vec![0.0f32; n * kvd]);
            {
                let (tk, tv) =
                    (self.w.layer(l as u32, "attn_k_ctx.weight")?, self.w.layer(l as u32, "attn_v_ctx.weight")?);
                prod(&mut [(Mat::of(&tk), &mut k[..]), (Mat::of(&tv), &mut v[..])], xq.view(), n);
            }
            let ly = &self.layers[l];
            let c = &mut self.kv[l];
            for t in 0..n {
                let p = pos0 + t;
                norm_rope(&mut k[t * kvd..(t + 1) * kvd], nkv, hd, &ly.kc_norm, self.h.eps, p, self.h.rope_base);
                let row = c.row(p);
                for g in 0..nkv {
                    let at = (g * c.cap + row) * hd;
                    c.k[at..at + hd].copy_from_slice(&k[t * kvd + g * hd..t * kvd + (g + 1) * hd]);
                    c.v[at..at + hd].copy_from_slice(&v[t * kvd + g * hd..t * kvd + (g + 1) * hd]);
                }
            }
        }
        let last = &feats[(n - 1) * self.h.targets.len() * d..];
        self.feat = self.mixed(last, 1, self.h.n_layer, &self.feat_norm);
        self.feat_pos = Some(pos0 + n - 1);
        Ok(())
    }

    /// Up to `want` (at most block - 1) guesses, each at least p_min likely by the drafter's own reckoning, of the
    /// tokens after `anchor`, the token at position `pos` that the model has picked but not yet read. Empty when the
    /// drafter has not read the token before it.
    pub fn draft(&self, m: &Inkling, anchor: u32, pos: usize, want: usize, p_min: f32) -> Result<Vec<u32>> {
        let h = &self.h;
        let want = want.min(h.block - 1);
        if want == 0 || pos == 0 || self.feat_pos != Some(pos - 1) || pos + h.block > self.n_ctx {
            return Ok(Vec::new());
        }
        let (d, nh, nkv, hd) = (h.d, h.n_head, h.n_kv, h.hd);
        let (qd, kvd, nb) = (nh * hd, nkv * hd, h.block);
        let _w = crate::pool::Width::decode();
        // the block: the anchor as the model embeds it, then the mask rows
        let mut x = m.embed(anchor)?;
        for _ in 1..nb {
            x.extend_from_slice(&self.mask);
        }
        for l in 0..h.n_layer {
            let ly = &self.layers[l];
            let lw = l as u32;
            let mut hn = vec![0.0f32; nb * d];
            for t in 0..nb {
                rms_norm(&mut hn[t * d..(t + 1) * d], &x[t * d..(t + 1) * d], &ly.attn_norm, h.eps);
            }
            let (mut q, mut k, mut v) = (vec![0.0f32; nb * qd], vec![0.0f32; nb * kvd], vec![0.0f32; nb * kvd]);
            {
                let xq = quant(&hn, nb, d);
                let (tq, tk, tv) = (
                    self.w.layer(lw, "attn_q.weight")?,
                    self.w.layer(lw, "attn_k.weight")?,
                    self.w.layer(lw, "attn_v.weight")?,
                );
                prod(
                    &mut [(Mat::of(&tq), &mut q[..]), (Mat::of(&tk), &mut k[..]), (Mat::of(&tv), &mut v[..])],
                    xq.view(),
                    nb,
                );
            }
            for t in 0..nb {
                norm_rope(&mut q[t * qd..(t + 1) * qd], nh, hd, &ly.q_norm, h.eps, pos + t, h.rope_base);
                norm_rope(&mut k[t * kvd..(t + 1) * kvd], nkv, hd, &ly.k_norm, h.eps, pos + t, h.rope_base);
            }
            // every row sees the context before the anchor (the window's on a window layer) and the whole block
            let c = &self.kv[l];
            let first = if h.swa[l] { pos.saturating_sub(h.window) } else { 0 };
            let nctx = pos - first;
            let mut att = vec![0.0f32; nb * qd];
            {
                let ap = SyncPtr::new(&mut att);
                let scale = 1.0 / (hd as f32).sqrt();
                let grp = nh / nkv;
                let (q, k, v) = (&q, &k, &v);
                crate::pool::par_for(nb * nh, &|i| {
                    let (t, hh) = (i / nh, i % nh);
                    let g = hh / grp;
                    let qv = &q[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                    let key = |j: usize| -> &[f32] {
                        if j < nctx {
                            let at = (g * c.cap + c.row(first + j)) * hd;
                            &c.k[at..at + hd]
                        } else {
                            let b = j - nctx;
                            &k[b * kvd + g * hd..b * kvd + (g + 1) * hd]
                        }
                    };
                    let val = |j: usize| -> &[f32] {
                        if j < nctx {
                            let at = (g * c.cap + c.row(first + j)) * hd;
                            &c.v[at..at + hd]
                        } else {
                            let b = j - nctx;
                            &v[b * kvd + g * hd..b * kvd + (g + 1) * hd]
                        }
                    };
                    let s: Vec<f32> = (0..nctx + nb).map(|j| kops::dot_f32(qv, key(j)) * scale).collect();
                    let mx = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    // SAFETY: item i owns head hh of row t of att
                    let o = unsafe { ap.slice(t * qd + hh * hd, hd) };
                    let mut den = 0.0f32;
                    for (j, &sj) in s.iter().enumerate() {
                        let e = (sj - mx).exp();
                        den += e;
                        kops::axpy_f32(o, e, val(j));
                    }
                    for a in o.iter_mut() {
                        *a /= den;
                    }
                });
            }
            {
                let aq = quant(&att, nb, qd);
                let two = self.w.layer(lw, "attn_output.weight")?;
                let mut o = vec![0.0f32; nb * d];
                prod(&mut [(Mat::of(&two), &mut o[..])], aq.view(), nb);
                for (a, b) in x.iter_mut().zip(&o) {
                    *a += b;
                }
            }
            for t in 0..nb {
                rms_norm(&mut hn[t * d..(t + 1) * d], &x[t * d..(t + 1) * d], &ly.ffn_norm, h.eps);
            }
            {
                let xq = quant(&hn, nb, d);
                let (tg, tu, td) = (
                    self.w.layer(lw, "ffn_gate.weight")?,
                    self.w.layer(lw, "ffn_up.weight")?,
                    self.w.layer(lw, "ffn_down.weight")?,
                );
                let (mut gt, mut up) = (vec![0.0f32; nb * h.ff], vec![0.0f32; nb * h.ff]);
                prod(&mut [(Mat::of(&tg), &mut gt[..]), (Mat::of(&tu), &mut up[..])], xq.view(), nb);
                for (a, &u) in gt.iter_mut().zip(&up) {
                    *a = crate::act::silu(*a) * u;
                }
                let hq = quant(&gt, nb, h.ff);
                let mut o = vec![0.0f32; nb * d];
                prod(&mut [(Mat::of(&td), &mut o[..])], hq.view(), nb);
                for (a, b) in x.iter_mut().zip(&o) {
                    *a += b;
                }
            }
        }
        // the hidden rows 1..=want, normalised, through the model's head together
        let mut cur = vec![0.0f32; want * d];
        for i in 0..want {
            rms_norm(&mut cur[i * d..(i + 1) * d], &x[(i + 1) * d..(i + 2) * d], &self.out_norm, h.eps);
        }
        let base = m.head(&cur, want)?;
        let pad = base.len() / want;
        // the recurrent head, row by row
        let w1 = self.w.need("markov_w1.weight")?;
        let w1rb = w1.row_bytes();
        let rank = h.rank;
        let mut state = vec![0.0f32; rank];
        let mut prev = anchor;
        let mut out = Vec::with_capacity(want);
        for i in 0..want {
            let mut joint = Vec::with_capacity(2 * rank + 2 * d);
            joint.extend_from_slice(&state);
            let mut mk = vec![0.0f32; rank];
            kops::dequantize(w1.t.ty, &w1.data[prev as usize * w1rb..(prev as usize + 1) * w1rb], &mut mk);
            joint.extend_from_slice(&mk);
            joint.extend_from_slice(&cur[i * d..(i + 1) * d]);
            joint.extend_from_slice(&self.feat);
            let mut jv = vec![0.0f32; 3 * rank];
            matvec_f32(&self.joint, 3 * rank, &joint, 1, &mut jv);
            for (a, b) in jv.iter_mut().zip(&self.joint_b) {
                *a += b;
            }
            let mut latent = vec![0.0f32; rank];
            for r in 0..rank {
                let gate = crate::ops::sigmoid(jv[r]);
                let cand = jv[rank + r].tanh();
                state[r] = cand + gate * (state[r] - cand);
                latent[r] = jv[2 * rank + r].tanh();
            }
            let mut corr = vec![0.0f32; d];
            matvec_f32(&self.hid, d, &latent, 1, &mut corr);
            for (a, b) in corr.iter_mut().zip(&self.hid_b) {
                *a += b;
            }
            // the best of the row's head product, each with the correction's share added (the soft cap keeps order)
            let row = &base[i * pad..i * pad + h.n_vocab];
            let mut ids: Vec<u32> = (0..h.n_vocab as u32).collect();
            let c = CANDIDATES.min(ids.len());
            ids.select_nth_unstable_by(c - 1, |a, b| row[*b as usize].total_cmp(&row[*a as usize]));
            ids.truncate(c);
            let mut best = (f32::NEG_INFINITY, u32::MAX);
            let mut scores = Vec::with_capacity(ids.len());
            for &t in &ids {
                let sc = row[t as usize] + m.head_row(t, &corr)?;
                let sc = if h.softcap > 0.0 { h.softcap * (sc / h.softcap).tanh() } else { sc };
                scores.push(sc);
                if sc > best.0 || (sc == best.0 && t < best.1) {
                    best = (sc, t);
                }
            }
            // the guess's probability among the candidates: below p_min the drafter stops guessing here, so the model
            // does not pay to check a row it would most likely throw away
            let p = 1.0 / scores.iter().map(|&sc| (sc - best.0).exp()).sum::<f32>();
            if p < p_min {
                break;
            }
            prev = best.1;
            out.push(prev);
        }
        Ok(out)
    }
}
