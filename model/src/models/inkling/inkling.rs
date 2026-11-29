//! inkling.rs - Inkling 2 (general.architecture inkling2, or mainline llama.cpp's inkling2_loop layout of the same
//! weights: Inkling 2 Mini), after llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp.
//!
//! How it differs from the other models here:
//! - Looped layers: the file holds 24 layers, and layers 6..18 (the core) run three times, so a token passes 48
//!   layers. Each visit has its own attention cache and convolution state. Each later pass starts again from the state
//!   before the core and reads the previous pass through "messages": the depth mix (below) of that pass's block outputs,
//!   folded into the attention inputs and the experts' input by a small gated controller per layer.
//! - Depth mixing (block attention residuals): the residual stream restarts every 6 layers. The layer's input (its
//!   attention inputs, the experts' input and the output) is a softmax-weighted mix of the RMS-normalised earlier
//!   streams and the current one, weighted by a learned query.
//! - Attention without RoPE: positions come from a learned relative bias (a 16-wide projection of the query's input
//!   dotted with a table per distance), a per-query learned sink, query and key rows clipped to a fixed length, values
//!   RMS-normalised, and a gate on the output. Five of each six layers see a window of 1024 positions; the sixth sees
//!   everything, with its queries and bias scaled by 1 + 0.1 ln((pos + 1) / 8192) past position 8191.
//! - Short causal convolutions (4 taps, with a residual) on the keys, the values, the attention output and the experts'
//!   output; on the full-attention layers the key and value convolutions get input-dependent taps per head as well.
//! - Experts: 128, 8 a token, a sigmoid router with a selection bias, NVFP4 gate/up and down with a scale per expert,
//!   and SITU instead of SiLU (moe.rs).
//! - The head is padded past the vocabulary and its logits are soft-capped at 30.
//!
//! A block of n tokens runs every product for all n at once. The model keeps its position: a block continues where the
//! last one ended, and rewind() goes back to a checkpoint of the convolution states (the only state the attention
//! caches do not hold).

use crate::moe::{Mat, MoeLayer, Scratch, apply_group_multi, moe_token, moe_tokens};
use crate::ops::rms_norm;
use crate::pool::SyncPtr;
use crate::weights::Weights;
use format::meta::{Meta, Value};
use format::{BlockKind, Result, err};
use kernels::{Q8, QK, ops as kops};

#[derive(Clone, Debug)]
pub struct InkHp {
    /// the layers a token passes (the file's block_count) and the layers the file holds
    pub n_layer: usize,
    pub n_phys: usize,
    pub d: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    /// the relative bias: its width, and the distances the full-attention layers' table covers
    pub n_rel: usize,
    pub rel_extent: usize,
    pub window: usize,
    pub n_conv: usize,
    /// the residual stream restarts every res_block layers
    pub res_block: usize,
    /// layers loop_start..loop_end run n_pass times
    pub loop_start: usize,
    pub loop_end: usize,
    pub n_pass: usize,
    pub n_expert: usize,
    pub n_used: usize,
    /// the experts' width (before the converter's padding)
    pub d_ff: usize,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub softcap: f32,
    /// the vocabulary, and the head's rows (padded past it)
    pub n_vocab: usize,
    pub n_vocab_pad: usize,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub w_scale: f32,
    /// whether each layer a token passes attends over the window
    pub swa: Vec<bool>,
}

/// A number, or the first of an array of numbers (head counts are arrays per layer).
fn first_u32(m: &Meta, key: &str) -> Option<usize> {
    match m.get(&m.arch_key(key))? {
        Value::Int(i) => usize::try_from(*i).ok(),
        Value::Array(_, v) => match v.first()? {
            Value::Int(i) => usize::try_from(*i).ok(),
            _ => None,
        },
        _ => None,
    }
}

impl InkHp {
    pub fn from_meta(metadata: &[u8]) -> Result<InkHp> {
        let m = Meta::parse(metadata)?;
        let arch = m.str("general.architecture").unwrap_or("");
        // two layouts of the same weights: Unsloth's first (inkling2: one block of metadata per layer visit) and
        // mainline llama.cpp's (inkling2_loop: per file layer, with loop.count / start / end)
        let looped = arch == "inkling2_loop";
        if arch != "inkling2" && !looped {
            return err(format!("not an inkling2 file ({arch})"));
        }
        let need = |k: &str| first_u32(&m, k).ok_or_else(|| format::Error(format!("missing inkling2.{k}")));
        let needf = |k: &str| m.arch_f32(k).ok_or_else(|| format::Error(format!("missing inkling2.{k}")));
        let swa: Vec<bool> = match m.get(&m.arch_key("attention.sliding_window_pattern")) {
            Some(Value::Array(_, v)) => v
                .iter()
                .map(|x| match x {
                    Value::Bool(b) => *b,
                    Value::Int(i) => *i != 0,
                    _ => false,
                })
                .collect(),
            _ => return err("missing inkling2.attention.sliding_window_pattern"),
        };
        let (n_layer, n_phys, n_pass, loop_start, loop_end, swa) = if looped {
            let n_phys = need("block_count")?;
            let n_pass = first_u32(&m, "loop.count").unwrap_or(1).max(1);
            let (a, b) = if n_pass > 1 { (need("loop.start")?, need("loop.end")?) } else { (0, 0) };
            let core = b - a;
            let n_layer = n_phys + (n_pass - 1) * core;
            if swa.len() != n_phys || b > n_phys {
                return err("inkling2_loop: the window pattern or the loop does not fit the layers");
            }
            // the pattern per layer visit: a visit of the core takes its file layer's
            let phys = |il: usize| {
                if n_pass < 2 || il < a {
                    il
                } else if il < a + n_pass * core {
                    a + (il - a) % core
                } else {
                    il - (n_pass - 1) * core
                }
            };
            (n_layer, n_phys, n_pass, a, b, (0..n_layer).map(|il| swa[phys(il)]).collect())
        } else {
            let n_layer = need("block_count")?;
            let n_pass = first_u32(&m, "num_loops").unwrap_or(1).max(1);
            let (a, b) = if n_pass > 1 { (need("loop.core_start")?, need("loop.core_end")?) } else { (0, 0) };
            (n_layer, n_layer - (n_pass - 1) * (b - a), n_pass, a, b, swa)
        };
        let h = InkHp {
            n_layer,
            n_phys,
            d: need("embedding_length")?,
            n_head: need("attention.head_count")?,
            n_kv: need("attention.head_count_kv")?,
            hd: need("attention.key_length")?,
            n_rel: need("attention.relative_length")?,
            rel_extent: need("attention.relative_extent")?,
            window: need("attention.sliding_window")?,
            n_conv: need("shortconv.l_cache")?,
            res_block: need("attn_res.block_size")?,
            loop_start,
            loop_end,
            n_pass,
            n_expert: need("expert_count")?,
            n_used: need("expert_used_count")?,
            d_ff: need("expert_feed_forward_length")?,
            eps: needf("attention.layer_norm_rms_epsilon")?,
            qk_clip: needf("attention.qk_clip")?,
            rel_clip: needf("attention.relative_clip")?,
            log_floor: need("attention.log_scale_floor")? as f32,
            log_alpha: needf("attention.log_scale_alpha")?,
            softcap: m.arch_f32("final_logit_softcapping").unwrap_or(0.0),
            n_vocab: need("vocab_size_unpadded")?,
            n_vocab_pad: need("vocab_size")?,
            situ_beta: needf("activation.situ_beta")?,
            situ_lb: needf("activation.situ_linear_beta")?,
            w_scale: m.arch_f32("expert_weights_scale").unwrap_or(1.0),
            swa,
        };
        if h.swa.len() != h.n_layer
            || h.n_kv == 0
            || !h.n_head.is_multiple_of(h.n_kv)
            || h.n_conv != 4
            || h.res_block == 0
            || !h.d.is_multiple_of(QK)
            || !(h.n_head * h.hd).is_multiple_of(QK)
            || (h.n_pass > 1 && (h.loop_start == 0 || !h.loop_start.is_multiple_of(h.res_block)))
        {
            return err("inkling2: a shape this file cannot run");
        }
        Ok(h)
    }

    /// The file's layer that pass layer il runs (llama.cpp's loop_layer).
    pub fn phys(&self, il: usize) -> usize {
        let core = self.loop_end - self.loop_start;
        if self.n_pass < 2 || il < self.loop_start {
            il
        } else if il < self.loop_start + self.n_pass * core {
            self.loop_start + (il - self.loop_start) % core
        } else {
            il - (self.n_pass - 1) * core
        }
    }

    /// The pass layer il is in (0 outside the core).
    fn pass(&self, il: usize) -> usize {
        let core = self.loop_end - self.loop_start;
        if self.n_pass < 2 || il < self.loop_start || il >= self.loop_start + self.n_pass * core {
            0
        } else {
            (il - self.loop_start) / core
        }
    }

    fn in_core(&self, ip: usize) -> bool {
        self.n_pass > 1 && ip >= self.loop_start && ip < self.loop_end
    }
}

/// One of a core layer's four controllers (attention/query, key, value, experts): down (rank x 2d), gain and forget
/// (d x rank each).
struct Ctl {
    down: Vec<f32>,
    gain: Vec<f32>,
    forget: Vec<f32>,
}

/// A layer as the file holds it (the f32 parts; the quantised products are read from the file at each use).
struct PLayer {
    /// the window layers' one input norm, or the full-attention layers' three (query, key, value)
    norms: Vec<Vec<f32>>,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    /// the bias table, n_rel a distance, for the distances the layer sees
    rel_bias: Vec<f32>,
    /// the sink projection (n_head x d), and the dynamic taps' (n_kv * n_conv x d each, full-attention layers)
    sink: Vec<f32>,
    k_dyn: Vec<f32>,
    v_dyn: Vec<f32>,
    /// the four convolutions' taps (n_conv a channel): keys, values, the attention output, the experts' output
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    a_conv: Vec<f32>,
    f_conv: Vec<f32>,
    /// the depth mix's queries for the attention inputs (none for layer 0) and for the experts' input
    attn_res: Option<Vec<f32>>,
    ffn_res: Vec<f32>,
    ffn_norm: Vec<f32>,
    moe: MoeLayer,
    ctl: Option<[Ctl; 4]>,
    /// a core layer's message queries for the later passes, q, k, v and ffn (4 x d)
    msg: Vec<f32>,
}

/// A pass layer's attention cache: keys and values (f32) for each KV head, `cap` rows a head. A window layer's rows
/// are a ring (position p in row p % cap); a full-attention layer's are positional.
pub(super) struct Kv {
    pub(super) cap: usize,
    pub(super) ring: bool,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
}

impl Kv {
    pub(super) fn row(&self, pos: usize) -> usize {
        if self.ring { pos % self.cap } else { pos }
    }
}

/// A pass layer's convolution states: the last n_conv - 1 inputs of each of its four convolutions, oldest first.
#[derive(Clone)]
struct Conv {
    k: Vec<f32>,
    v: Vec<f32>,
    a: Vec<f32>,
    f: Vec<f32>,
}

/// A verified block's convolution inputs (row by row) and the states before it, so keep() can stop after any row.
struct Blk {
    pos0: usize,
    n: usize,
    before: Vec<Conv>,
    inputs: Vec<Conv>,
}

/// The time spent in each phase of forward, summed over calls (TORC_PROF=1).
pub static PROF: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub const PHASES: [&str; 8] = [
    "embed and head",
    "mix and controllers",
    "qkv products",
    "conv and clip",
    "attention",
    "output",
    "experts",
    "rest",
];

/// TORC_PROF=1: prints the phases' times since the last call (this model's and the experts'), and clears them.
pub fn report() {
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::switches::get("TORC_PROF").is_some_and(|v| v != "0") {
        return;
    }
    let tables: [(&str, &[&str], &[std::sync::atomic::AtomicU64]); 3] = [
        ("inkling", &PHASES, &PROF),
        ("moe", &crate::moe::MOE_PHASES, &crate::moe::MOE_NS),
        ("moe 1 token", &crate::moe::MOE1_PHASES, &crate::moe::MOE1_NS),
    ];
    for (name, phases, ns) in tables {
        let parts: Vec<String> =
            phases.iter().zip(ns).map(|(p, v)| format!("{p} {:.1} ms", v.swap(0, Relaxed) as f64 / 1e6)).collect();
        eprintln!("prof {name}: {}", parts.join(", "));
    }
}

/// The rows of a window layer's ring beyond the window: the longest block (MAX_BLOCK) plus how far back rewind() may go.
pub const MAX_BLOCK: usize = 1024;
pub(super) const REWIND: usize = 2048;

pub struct Inkling {
    pub h: InkHp,
    pub w: Weights,
    layers: Vec<PLayer>,
    kv: Vec<Kv>,
    conv: Vec<Conv>,
    tok_norm: Vec<f32>,
    out_norm: Vec<f32>,
    out_res: Vec<f32>,
    pub n_ctx: u32,
    /// the next position, and the highest position ever written (the rings' validity)
    pos: usize,
    hi: usize,
    /// convolution states at earlier positions, oldest first
    marks: Vec<(usize, Vec<Conv>)>,
    /// the single-token expert path's buffers
    scratch: Scratch,
    /// the last block read by forward_rows with features (a verification), for keep()
    blk: Option<Blk>,
}

/// Runs f(i) for i in 0..n: on this thread for a single item, else over the pool (each item writes only its own rows).
pub(super) fn each(n: usize, f: &(dyn Fn(usize) + Sync)) {
    if n < 2 { (0..n).for_each(f) } else { crate::pool::par_for(n, f) }
}

/// rms_norm without a weight.
pub(super) fn rms_plain(out: &mut [f32], x: &[f32], eps: f32) {
    let ss = kops::dot_f32(x, x);
    let s = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * s;
    }
}

/// The smallest block whose f32 products and attention go by 4 x 4 tiles. Smaller blocks (a reply step, a check of
/// drafted tokens) take the row-at-a-time paths, so each row has the same bits however many rows are read with it.
const TILE_MIN: usize = 16;

/// The 16 dot products of a[r] and b[c] (r, c < 4) over their first len numbers (len a multiple of 4): each pass
/// loads 4 numbers of every row once for 16 multiply-adds.
#[inline]
pub(super) fn dot4x4(a: [&[f32]; 4], b: [&[f32]; 4], len: usize) -> [[f32; 4]; 4] {
    assert!(len.is_multiple_of(4) && a.iter().chain(b.iter()).all(|v| v.len() >= len));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every ARM64 target; every load reads 4 numbers below len, inside each slice (asserted)
    unsafe {
        use core::arch::aarch64::*;
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut i = 0;
        while i < len {
            let bv: [float32x4_t; 4] = core::array::from_fn(|c| vld1q_f32(b[c].as_ptr().add(i)));
            for r in 0..4 {
                let av = vld1q_f32(a[r].as_ptr().add(i));
                for c in 0..4 {
                    acc[r][c] = vfmaq_f32(acc[r][c], av, bv[c]);
                }
            }
            i += 4;
        }
        core::array::from_fn(|r| core::array::from_fn(|c| vaddvq_f32(acc[r][c])))
    }
    #[cfg(not(target_arch = "aarch64"))]
    core::array::from_fn(|r| core::array::from_fn(|c| kops::dot_f32(&a[r][..len], &b[c][..len])))
}

/// out[i * nb + j] = a_i . b_j for the na rows of a and the nb rows of b (each k long, k a multiple of 4), in tiles of
/// 4 x 64 over the pool. A tile past the last row repeats it and drops the result.
fn gemm_nt(a: &[f32], na: usize, b: &[f32], nb: usize, k: usize, out: &mut [f32]) {
    const BT: usize = 64;
    let (ta, tb) = (na.div_ceil(4), nb.div_ceil(BT));
    let op = SyncPtr::new(out);
    each(ta * tb, &|i| {
        let (i0, j0) = (i / tb * 4, i % tb * BT);
        let ar: [&[f32]; 4] = core::array::from_fn(|r| {
            let ii = (i0 + r).min(na - 1);
            &a[ii * k..(ii + 1) * k]
        });
        for jj in (j0..(j0 + BT).min(nb)).step_by(4) {
            let br: [&[f32]; 4] = core::array::from_fn(|c| {
                let j = (jj + c).min(nb - 1);
                &b[j * k..(j + 1) * k]
            });
            let s = dot4x4(ar, br, k);
            for (r, sr) in s.iter().enumerate() {
                for (c, &v) in sr.iter().enumerate() {
                    if i0 + r < na && jj + c < nb {
                        // SAFETY: item i owns rows i0..i0 + 4 x columns j0..j0 + 64 of out
                        unsafe { *op.at((i0 + r) * nb + jj + c) = v };
                    }
                }
            }
        }
    });
}

/// Scales v (after multiplying by `scale`, when given) down to an L2 norm of at most `limit` (llama.cpp's clip).
fn clip(v: &mut [f32], scale: Option<&[f32]>, limit: f32) {
    if let Some(s) = scale {
        for (a, b) in v.iter_mut().zip(s) {
            *a *= b;
        }
    }
    let norm = kops::dot_f32(v, v).sqrt() + 1e-6;
    let f = (limit / norm).clamp(0.0, 1.0);
    for a in v.iter_mut() {
        *a *= f;
    }
}

/// The n x d rows of x quantised.
pub(super) fn quant(x: &[f32], n: usize, d: usize) -> Q8 {
    let nb = d / QK;
    let mut q = Q8::new(n * nb);
    let qp = crate::pool::Q8Ptr::new(q.view_mut());
    // SAFETY: item t owns token t's blocks of q
    each(n, &|t| kops::q8k_quantize(&x[t * d..(t + 1) * d], unsafe { qp.slice(t * nb, nb) }));
    q
}

/// y (n x rows) = x (n x cols) times the f32 matrix m (rows x cols).
/// Items of 8 rows for every token, so a single token's product is spread over the pool too.
pub(super) fn matvec_f32(m: &[f32], rows: usize, x: &[f32], n: usize, y: &mut [f32]) {
    let cols = m.len() / rows;
    if n >= TILE_MIN && cols.is_multiple_of(4) {
        return gemm_nt(x, n, m, rows, cols, y);
    }
    let per = rows.div_ceil(8);
    let yp = SyncPtr::new(y);
    each(n * per, &|i| {
        let (t, r0) = (i / per, i % per * 8);
        let xt = &x[t * cols..(t + 1) * cols];
        for r in r0..(r0 + 8).min(rows) {
            // SAFETY: item i owns rows r0..r0 + 8 of token t's row of y
            unsafe { *yp.at(t * rows + r) = kops::dot_f32(&m[r * cols..(r + 1) * cols], xt) };
        }
    });
}

/// The quantised products of n tokens: one vector's own kernels for a single token, the multi-vector ones otherwise
/// (each row the same dot product either way).
/// The products of n f32 rows x (n x cols): on the NPU for a big enough prompt block when the tier is up and holds every
/// matrix (TORC_NPU=1), else quantised and on the CPU as prod.
fn prod_f(jobs: &mut [(Mat, &mut [f32])], x: &[f32], n: usize) {
    if !crate::npu::apply(jobs, x, n) {
        let cols = jobs[0].0.cols;
        prod(jobs, quant(x, n, cols).view(), n);
    }
}

pub(super) fn prod(jobs: &mut [(Mat, &mut [f32])], x: kernels::Q8s, n: usize) {
    if n == 1 { crate::moe::apply_group(jobs, x) } else { apply_group_multi(jobs, x, n) }
}

/// The depth mix for n tokens: for each of the queries (nq x d), a softmax over the states (the normalised earlier
/// streams, then cur normalised) of their dot with the query / sqrt(d), and the states summed with those weights.
/// out is n x nq x d.
fn mix(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], d: usize, n: usize, eps: f32) -> Vec<f32> {
    let nq = query.len() / d;
    let mut out = vec![0.0f32; n * nq * d];
    let op = SyncPtr::new(&mut out);
    let scale = 1.0 / (d as f32).sqrt();
    each(n, &|t| {
        let mut cn = vec![0.0f32; d];
        rms_plain(&mut cn, &cur[t * d..(t + 1) * d], eps);
        let states: Vec<&[f32]> =
            blocks.iter().map(|b| &b[t * d..(t + 1) * d]).chain(std::iter::once(&cn[..])).collect();
        // SAFETY: item t owns token t's rows of out
        let ot = unsafe { op.slice(t * nq * d, nq * d) };
        for q in 0..nq {
            let qv = &query[q * d..(q + 1) * d];
            let s: Vec<f32> = states.iter().map(|st| kops::dot_f32(st, qv) * scale).collect();
            let mx = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let e: Vec<f32> = s.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f32 = e.iter().sum();
            let o = &mut ot[q * d..(q + 1) * d];
            for (st, &w) in states.iter().zip(&e) {
                kops::axpy_f32(o, w / sum, st);
            }
        }
    });
    out
}

/// A loop controller for n tokens: h = down [rms(cur); rms(msg)], then (1 - tanh(forget h)) cur + tanh(gain h) msg.
fn control(cur: &mut [f32], msg: &[f32], c: &Ctl, d: usize, n: usize, eps: f32) {
    let rank = c.down.len() / (2 * d);
    let mut cat = vec![0.0f32; n * 2 * d];
    for t in 0..n {
        rms_plain(&mut cat[t * 2 * d..t * 2 * d + d], &cur[t * d..(t + 1) * d], eps);
        rms_plain(&mut cat[t * 2 * d + d..(t + 1) * 2 * d], &msg[t * d..(t + 1) * d], eps);
    }
    let mut hv = vec![0.0f32; n * rank];
    matvec_f32(&c.down, rank, &cat, n, &mut hv);
    if n >= TILE_MIN {
        let (mut g, mut f) = (vec![0.0f32; n * d], vec![0.0f32; n * d]);
        matvec_f32(&c.gain, d, &hv, n, &mut g);
        matvec_f32(&c.forget, d, &hv, n, &mut f);
        let cp = SyncPtr::new(cur);
        each(n, &|t| {
            // SAFETY: item t owns token t's row of cur
            let ct = unsafe { cp.slice(t * d, d) };
            for (j, cv) in ct.iter_mut().enumerate() {
                let i = t * d + j;
                *cv = (1.0 - f[i].tanh()) * *cv + g[i].tanh() * msg[i];
            }
        });
        return;
    }
    // the outputs in runs of 64 channels for every token
    let per = d.div_ceil(64);
    let cp = SyncPtr::new(cur);
    each(n * per, &|i| {
        let (t, i0) = (i / per, i % per * 64);
        let h = &hv[t * rank..(t + 1) * rank];
        for j in i0..(i0 + 64).min(d) {
            let g = kops::dot_f32(&c.gain[j * rank..(j + 1) * rank], h).tanh();
            let f = kops::dot_f32(&c.forget[j * rank..(j + 1) * rank], h).tanh();
            // SAFETY: item i owns channels i0..i0 + 64 of token t's row of cur
            unsafe { *cp.at(t * d + j) = (1.0 - f) * *cp.at(t * d + j) + g * msg[t * d + j] };
        }
    });
}

/// The causal short convolution with its residual, in place on x (n x ch): each channel's output is its input plus the
/// taps over its last n_conv inputs (the state's, then this block's), plus, with `dynamic` (n x heads * n_conv), each
/// token's own taps for its head; all scaled by 1 / sqrt(taps + 1). The state is left holding the block's last inputs.
fn convolve(x: &mut [f32], taps: &[f32], dynamic: Option<&[f32]>, state: &mut [f32], n: usize, nc: usize) {
    let ch = taps.len() / nc;
    let past = nc - 1;
    // the inputs, the state's first: row i is input i - past of the block
    let mut inp = vec![0.0f32; (n + past) * ch];
    inp[..past * ch].copy_from_slice(state);
    inp[past * ch..].copy_from_slice(&x[..n * ch]);
    let k = if dynamic.is_some() { 2 * nc + 1 } else { nc + 1 };
    let s = 1.0 / (k as f32).sqrt();
    let xp = SyncPtr::new(x);
    let inp = &inp;
    each(n, &|t| {
        // SAFETY: item t owns token t's row of x
        let xt = unsafe { xp.slice(t * ch, ch) };
        let cur = &inp[(t + past) * ch..(t + past + 1) * ch];
        for c in 0..ch {
            let mut o = 0.0f32;
            for j in 0..nc {
                o = taps[c * nc + j].mul_add(inp[(t + j) * ch + c], o);
            }
            xt[c] = cur[c] + o;
        }
        if let Some(dy) = dynamic {
            let heads = dy.len() / n / nc;
            let hw = ch / heads;
            let dt = &dy[t * heads * nc..(t + 1) * heads * nc];
            for c in 0..ch {
                let hh = c / hw;
                let mut o = 0.0f32;
                for lag in 0..nc {
                    o = dt[hh * nc + lag].mul_add(inp[(t + past - lag) * ch + c], o);
                }
                xt[c] += o;
            }
        }
        for v in xt.iter_mut() {
            *v *= s;
        }
    });
    state.copy_from_slice(&inp[n * ch..(n + past) * ch]);
}

impl Inkling {
    pub fn load(path: &str, n_ctx: u32) -> Result<Inkling> {
        let w = Weights::load(path)?;
        let h = InkHp::from_meta(&w.file.metadata)?;
        // The ggml-org IQ4_NL release also stores some projections used as floats here in Q8_0.
        let floats = |t: crate::weights::TensorRef<'_>| {
            if t.t.ty == 8 {
                let (cols, rows) = t.shape();
                let mut out = vec![0.0; cols * rows];
                kops::dequantize(t.t.ty, t.data, &mut out);
                Ok(out)
            } else {
                t.f32s()
            }
        };
        let f = |l: usize, s: &str| -> Result<Vec<f32>> { floats(w.layer(l as u32, s)?) };
        let opt = |l: usize, s: &str| -> Result<Option<Vec<f32>>> {
            match w.tensor(&format!("blk.{l}.{s}")) {
                Some(t) => Ok(Some(floats(t)?)),
                None => Ok(None),
            }
        };
        let mut layers = Vec::with_capacity(h.n_phys);
        for l in 0..h.n_phys {
            // the pattern is per pass layer; a file layer's is its first visit's (the core repeats whole blocks)
            let visit =
                if l < h.loop_end || h.n_pass < 2 { l } else { l + (h.n_pass - 1) * (h.loop_end - h.loop_start) };
            let swa = h.swa[visit];
            let group = w
                .file
                .blocks
                .iter()
                .find(|b| b.layer == l as u32 && b.kind == BlockKind::Moe && b.experts.is_some())
                .and_then(|b| b.experts)
                .ok_or_else(|| format::Error(format!("layer {l}: no routed experts")))?;
            let mut moe = MoeLayer::load(&w, l as u32, group)?;
            moe.sigmoid = true;
            moe.norm_w = true;
            moe.w_scale = h.w_scale;
            moe.situ = Some((h.situ_beta, h.situ_lb));
            moe.gu_scale = opt(l, "ffn_gate_up_exps.scale")?;
            moe.expert_scale = opt(l, "ffn_down_exps.scale")?;
            // the router in f32, as llama.cpp computes it for this model
            moe.router32 = f(l, "ffn_gate_inp.weight")?;
            // the experts' real width: the converter pads it to whole 256-number blocks with zero rows
            moe.ff_real = h.d_ff;
            let norms = if swa {
                vec![f(l, "attn_norm.weight")?]
            } else {
                vec![f(l, "attn_q_inp_norm.weight")?, f(l, "attn_k_inp_norm.weight")?, f(l, "attn_v_inp_norm.weight")?]
            };
            // the q, k, v and ffn controllers: mainline's names (loop_q_ctrl_down), else the first layout's
            // (loop_attn_down, with attn for q and mlp for ffn)
            let ctl = if h.in_core(l) {
                let looped = w.tensor(&format!("blk.{l}.loop_q_ctrl_down.weight")).is_some();
                let m = |new: &str, old: &str| -> Result<Ctl> {
                    let name = |part: &str| {
                        if looped {
                            format!("loop_{new}_ctrl_{part}.weight")
                        } else {
                            format!("loop_{old}_{part}.weight")
                        }
                    };
                    Ok(Ctl { down: f(l, &name("down"))?, gain: f(l, &name("gain"))?, forget: f(l, &name("forget"))? })
                };
                Some([m("q", "attn")?, m("k", "k")?, m("v", "v")?, m("ffn", "mlp")?])
            } else {
                None
            };
            layers.push(PLayer {
                norms,
                q_clip: f(l, "attn_q_clip.weight")?,
                rel_clip: f(l, "attn_rel_clip.weight")?,
                rel_bias: f(l, "attn_rel_bias.weight")?,
                sink: f(l, "attn_sink_proj.weight")?,
                k_dyn: opt(l, "attn_k_conv_proj.weight")?.unwrap_or_default(),
                v_dyn: opt(l, "attn_v_conv_proj.weight")?.unwrap_or_default(),
                k_conv: f(l, "attn_k_conv.weight")?,
                v_conv: f(l, "attn_v_conv.weight")?,
                a_conv: f(l, "attn_post_conv.weight")?,
                f_conv: f(l, "ffn_post_conv.weight")?,
                attn_res: opt(l, "attn_res_query.weight")?,
                ffn_res: f(l, "ffn_res_query.weight")?,
                ffn_norm: f(l, "ffn_norm.weight")?,
                moe,
                ctl,
                msg: Vec::new(),
            });
            if !swa && (layers[l].k_dyn.is_empty() || layers[l].v_dyn.is_empty()) {
                return err(format!("layer {l}: a full-attention layer without its dynamic convolution taps"));
            }
        }
        let kvd = h.n_kv * h.hd;
        let mut kv = Vec::with_capacity(h.n_layer);
        let mut conv = Vec::with_capacity(h.n_layer);
        for il in 0..h.n_layer {
            let ring = h.swa[il];
            let cap = if ring { (h.window + MAX_BLOCK + REWIND).min(n_ctx as usize) } else { n_ctx as usize };
            let ring = ring && cap < n_ctx as usize;
            kv.push(Kv { cap, ring, k: vec![0.0; h.n_kv * cap * h.hd], v: vec![0.0; h.n_kv * cap * h.hd] });
            let p = h.n_conv - 1;
            conv.push(Conv {
                k: vec![0.0; p * kvd],
                v: vec![0.0; p * kvd],
                a: vec![0.0; p * h.d],
                f: vec![0.0; p * h.d],
            });
        }
        // TORC_NPU=1 (ARM64 Windows): the dense attention products of big prompt blocks go on the NPU (npu.rs). No
        // experts: the tier's expert graph is SwiGLU, and these are SITU
        crate::npu::load(&w, h.n_phys as u32, &[]);
        let ff_max = (0..h.n_phys).map(|l| w.layer_experts(layers[l].moe.group).width as usize).max().unwrap_or(QK);
        let scratch = Scratch::new(h.n_expert, h.d, ff_max);
        let g = |s: &str| -> Result<Vec<f32>> { floats(w.need(s)?) };
        // each core layer's message queries: mainline's loop_msg_query (q, k, v, ffn), or, in the first layout, rows
        // [res 2i, kv 2i, kv 2i + 1, res 2i + 1] of the two shared tables (llama.cpp's legacy_query)
        if h.n_pass > 1 {
            let d = h.d;
            let shared = match (w.tensor("loop_res_query.weight"), w.tensor("loop_kv_res_query.weight")) {
                (Some(a), Some(b)) => Some((a.f32s()?, b.f32s()?)),
                _ => None,
            };
            for ip in h.loop_start..h.loop_end {
                let msg = match &shared {
                    Some((res, kv)) => {
                        let i = ip - h.loop_start;
                        let row = |t: &[f32], r: usize| t[r * d..(r + 1) * d].to_vec();
                        [row(res, 2 * i), row(kv, 2 * i), row(kv, 2 * i + 1), row(res, 2 * i + 1)].concat()
                    }
                    None => w.layer(ip as u32, "loop_msg_query.weight")?.f32s()?,
                };
                if msg.len() != 4 * d {
                    return err(format!("layer {ip}: loop message queries of {} values", msg.len()));
                }
                layers[ip].msg = msg;
            }
        }
        Ok(Inkling {
            tok_norm: g("token_embd_norm.weight")?,
            out_norm: g("output_norm.weight")?,
            out_res: g("output_res_query.weight")?,
            h,
            w,
            layers,
            kv,
            conv,
            n_ctx,
            pos: 0,
            hi: 0,
            marks: Vec::new(),
            scratch,
            blk: None,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.h.n_vocab
    }

    /// A token's embedding as the first layer sees it (normalised by token_embd_norm).
    pub fn embed(&self, tok: u32) -> Result<Vec<f32>> {
        let emb = self.w.need("token_embd.weight")?;
        let rb = emb.row_bytes();
        if tok as usize >= emb.shape().1 {
            return err("token out of range");
        }
        let mut row = vec![0.0f32; self.h.d];
        kops::dequantize(emb.t.ty, &emb.data[tok as usize * rb..(tok as usize + 1) * rb], &mut row);
        let mut x = vec![0.0f32; self.h.d];
        rms_norm(&mut x, &row, &self.tok_norm, self.h.eps);
        Ok(x)
    }

    /// The head's raw products (before the soft cap) of m rows of x: m x n_vocab_pad.
    pub fn head(&self, x: &[f32], m: usize) -> Result<Vec<f32>> {
        let head = self.w.need("output.weight")?;
        let xq = quant(x, m, self.h.d);
        let mut out = vec![0.0f32; m * self.h.n_vocab_pad];
        prod(&mut [(Mat::of(&head), &mut out[..])], xq.view(), m);
        Ok(out)
    }

    /// One row of the head (token t's) times x, in f32 over the dequantised row.
    pub fn head_row(&self, t: u32, x: &[f32]) -> Result<f32> {
        let head = self.w.need("output.weight")?;
        let rb = head.row_bytes();
        let mut row = vec![0.0f32; self.h.d];
        kops::dequantize(head.t.ty, &head.data[t as usize * rb..(t as usize + 1) * rb], &mut row);
        Ok(kops::dot_f32(&row, x))
    }

    /// The next position (the tokens the model has read).
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Notes the convolution states at the current position, so rewind() can come back here.
    pub fn mark(&mut self) {
        if self.marks.last().is_some_and(|m| m.0 == self.pos) {
            return;
        }
        self.marks.push((self.pos, self.conv.clone()));
        // only marks rewind() can still use, and at most 16 of them
        let lo = self.hi.saturating_sub(REWIND);
        self.marks.retain(|m| m.0 == 0 || m.0 >= lo);
        while self.marks.len() > 16 {
            self.marks.remove(if self.marks[0].0 == 0 { 1 } else { 0 });
        }
    }

    /// Goes back to position `keep` or the nearest earlier mark it can (the window layers' rings must still hold the
    /// window before it); with none, to the start. Returns the position the model is now at.
    pub fn rewind(&mut self, keep: usize) -> usize {
        if keep >= self.pos {
            return self.pos;
        }
        let lo = self.hi.saturating_sub(REWIND);
        let best = self.marks.iter().rposition(|m| m.0 <= keep && (m.0 >= lo || m.0 == 0));
        match best {
            Some(i) => {
                self.pos = self.marks[i].0;
                self.conv = self.marks[i].1.clone();
                self.marks.truncate(i + 1);
            }
            None => {
                self.pos = 0;
                for c in &mut self.conv {
                    c.k.fill(0.0);
                    c.v.fill(0.0);
                    c.a.fill(0.0);
                    c.f.fill(0.0);
                }
                self.marks.clear();
            }
        }
        self.pos
    }

    /// n tokens (1 <= n <= MAX_BLOCK) at the model's position: writes the last one's logits (n_vocab) into logits.
    pub fn forward(&mut self, tokens: &[u32], logits: &mut [f32]) -> Result<()> {
        self.forward_rows(tokens, 1, &[], &mut Vec::new(), logits)
    }

    /// Goes back to the first k tokens of the last block read with features (a verification): the convolution states
    /// are rebuilt from the block's saved inputs, and the caches' later rows are simply written again later.
    pub fn keep(&mut self, k: usize) -> Result<()> {
        let Some(b) = self.blk.take() else { return err("keep: no block to go back into") };
        if k > b.n || self.pos != b.pos0 + b.n {
            return err("keep: the block is not the last one read");
        }
        let past = self.h.n_conv - 1;
        let tail = |before: &[f32], inp: &[f32], st: &mut [f32]| {
            let ch = before.len() / past;
            let mut all = before.to_vec();
            all.extend_from_slice(&inp[..k * ch]);
            st.copy_from_slice(&all[all.len() - past * ch..]);
        };
        for ((c, bf), ip) in self.conv.iter_mut().zip(&b.before).zip(&b.inputs) {
            tail(&bf.k, &ip.k, &mut c.k);
            tail(&bf.v, &ip.v, &mut c.v);
            tail(&bf.a, &ip.a, &mut c.a);
            tail(&bf.f, &ip.f, &mut c.f);
        }
        self.pos = b.pos0 + k;
        let p = self.pos;
        self.marks.retain(|m| m.0 <= p);
        Ok(())
    }

    /// n tokens at the model's position, with the logits of the last `out_rows` of them (out_rows x n_vocab into
    /// logits) and, for each layer in `feat_layers`, every token's input to that layer (the file's layer count names
    /// the normalised output): feats is n x feat_layers.len() x d. With features, the block's convolution inputs are
    /// kept so that keep() can stop after any of its tokens.
    pub fn forward_rows(
        &mut self,
        tokens: &[u32],
        out_rows: usize,
        feat_layers: &[usize],
        feats: &mut Vec<f32>,
        logits: &mut [f32],
    ) -> Result<()> {
        let h = self.h.clone();
        let n = tokens.len();
        let pos0 = self.pos;
        if n == 0 || n > MAX_BLOCK || pos0 + n > self.n_ctx as usize || out_rows == 0 || out_rows > n {
            return err("position past the context (or an empty or too long block)");
        }
        // the GPU's copies of the caches are stale from here on (this block writes from pos0)
        #[cfg(feature = "gpu")]
        super::gpu::rewound(pos0);
        let nf = feat_layers.len();
        // a verification (several rows of logits) keeps its convolution inputs for keep()
        let capture = nf > 0 && out_rows > 1;
        feats.clear();
        feats.resize(n * nf * h.d, 0.0);
        let mut taken: Vec<Conv> = Vec::new();
        let before = if capture { self.conv.clone() } else { Vec::new() };
        // a reply step: the decode width (pool::Width); a prompt block keeps every thread
        let _w = (n <= 16).then(crate::pool::Width::decode);
        let (d, nh, nkv, hd, nc) = (h.d, h.n_head, h.n_kv, h.hd, h.n_conv);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let mut lap = crate::Laps::start(&PROF);
        // the embedding, normalised
        let emb = self.w.need("token_embd.weight")?;
        let (rb, nv) = (emb.row_bytes(), emb.shape().1);
        let mut x = vec![0.0f32; n * d];
        {
            let mut row = vec![0.0f32; d];
            for (t, &tok) in tokens.iter().enumerate() {
                // an image's row goes in as the tower made it (not normalised, as llama.cpp feeds embeddings)
                if crate::vision::is_row(tok) {
                    if !crate::vision::copy_row(tok, &mut x[t * d..(t + 1) * d]) {
                        return err("an image in the prompt is no longer known (send it again)");
                    }
                    continue;
                }
                if tok as usize >= nv {
                    return err("token out of range");
                }
                kops::dequantize(emb.t.ty, &emb.data[tok as usize * rb..(tok as usize + 1) * rb], &mut row);
                rms_norm(&mut x[t * d..(t + 1) * d], &row, &self.tok_norm, h.eps);
            }
        }
        // the full-attention layers' scale of queries and bias, per position
        let tau: Vec<f32> =
            (0..n).map(|t| 1.0 + h.log_alpha * (((pos0 + t + 1) as f32 / h.log_floor).max(1.0)).ln()).collect();
        lap.lap(0);
        // the depth mix's streams, normalised
        let norm_rows = |v: &[f32]| -> Vec<f32> {
            let mut o = vec![0.0f32; n * d];
            for t in 0..n {
                rms_plain(&mut o[t * d..(t + 1) * d], &v[t * d..(t + 1) * d], 1e-6);
            }
            o
        };
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let (mut pre_blocks, mut pre_cur): (Vec<Vec<f32>>, Vec<f32>) = (Vec::new(), Vec::new());
        let (mut bank, mut bank_last): (Vec<Vec<f32>>, Vec<f32>) = (Vec::new(), Vec::new());
        let core = h.loop_end - h.loop_start;
        for il in 0..h.n_layer {
            let ip = h.phys(il);
            let pass = h.pass(il);
            let mut msgs: [Option<Vec<f32>>; 4] = [None, None, None, None];
            if h.in_core(ip) {
                if ip == h.loop_start {
                    if pass == 0 {
                        pre_blocks = blocks.clone();
                        pre_cur = x.clone();
                    } else {
                        bank = blocks[pre_blocks.len() + 1..].to_vec();
                        bank_last = x.clone();
                        blocks = pre_blocks.clone();
                        x = pre_cur.clone();
                    }
                }
                if pass > 0 {
                    // the messages: the previous pass's bank mixed by the layer's four queries (q, k, v, ffn)
                    let mm = mix(&bank, &bank_last, &self.layers[ip].msg, d, n, 1e-6);
                    let part = |j: usize| -> Vec<f32> {
                        (0..n).flat_map(|t| mm[(t * 4 + j) * d..(t * 4 + j + 1) * d].iter().copied()).collect()
                    };
                    msgs = [Some(part(0)), Some(part(1)), Some(part(2)), Some(part(3))];
                }
            }
            let _ = core;
            if let Some(f) = feat_layers.iter().position(|&l| l == il) {
                for t in 0..n {
                    feats[(t * nf + f) * d..(t * nf + f + 1) * d].copy_from_slice(&x[t * d..(t + 1) * d]);
                }
            }
            if capture {
                taken.push(Conv { k: Vec::new(), v: Vec::new(), a: Vec::new(), f: Vec::new() });
            }
            let ly = &self.layers[ip];
            let swa = h.swa[il];
            let inp_sa = x.clone();
            // 1. the attention inputs: the depth mix (one for a window layer, one each for q, k, v otherwise), the
            //    loop messages, the input norms
            let mut inputs: [Vec<f32>; 3] = [x.clone(), Vec::new(), Vec::new()];
            let three = !swa || msgs[0].is_some();
            if let Some(q) = &ly.attn_res {
                let nq = q.len() / d;
                let m = mix(&blocks, &x, q, d, n, 1e-6);
                for (j, inp) in inputs.iter_mut().enumerate() {
                    let qi = if nq == 1 { 0 } else { j };
                    *inp = (0..n).flat_map(|t| m[(t * nq + qi) * d..(t * nq + qi + 1) * d].iter().copied()).collect();
                }
            } else {
                inputs[1] = x.clone();
                inputs[2] = x.clone();
            }
            if let (Some(ctl), true) = (&ly.ctl, msgs[0].is_some()) {
                for j in 0..3 {
                    control(&mut inputs[j], msgs[j].as_ref().unwrap(), &ctl[j], d, n, 1e-6);
                }
            }
            for j in 0..(if three { 3 } else { 1 }) {
                let wn = &ly.norms[if swa { 0 } else { j }];
                let src = inputs[j].clone();
                for t in 0..n {
                    rms_norm(&mut inputs[j][t * d..(t + 1) * d], &src[t * d..(t + 1) * d], wn, h.eps);
                }
            }
            if !three {
                inputs[1] = inputs[0].clone();
                inputs[2] = inputs[0].clone();
            }
            lap.lap(1);
            // 2. the products: q, gate and the bias projection from the query input, k and v from theirs
            let lw = ip as u32;
            let (mut q, mut gate, mut r) = (vec![0.0f32; n * qd], vec![0.0f32; n * qd], vec![0.0f32; n * nh * h.n_rel]);
            let (mut k, mut v) = (vec![0.0f32; n * kvd], vec![0.0f32; n * kvd]);
            {
                let (tq, tg, tr) = (
                    self.w.layer(lw, "attn_q.weight")?,
                    self.w.layer(lw, "attn_gate.weight")?,
                    self.w.layer(lw, "attn_rel.weight")?,
                );
                let (tk, tv) = (self.w.layer(lw, "attn_k.weight")?, self.w.layer(lw, "attn_v.weight")?);
                if three {
                    prod_f(
                        &mut [(Mat::of(&tq), &mut q[..]), (Mat::of(&tg), &mut gate[..]), (Mat::of(&tr), &mut r[..])],
                        &inputs[0],
                        n,
                    );
                    prod_f(&mut [(Mat::of(&tk), &mut k[..])], &inputs[1], n);
                    prod_f(&mut [(Mat::of(&tv), &mut v[..])], &inputs[2], n);
                } else {
                    prod_f(
                        &mut [
                            (Mat::of(&tq), &mut q[..]),
                            (Mat::of(&tg), &mut gate[..]),
                            (Mat::of(&tr), &mut r[..]),
                            (Mat::of(&tk), &mut k[..]),
                            (Mat::of(&tv), &mut v[..]),
                        ],
                        &inputs[0],
                        n,
                    );
                }
            }
            let mut sinks = vec![0.0f32; n * nh];
            matvec_f32(&ly.sink, nh, &inputs[0], n, &mut sinks);
            lap.lap(2);
            // 3. the key and value convolutions (with the dynamic taps on full-attention layers), clipping and norms
            if capture {
                taken[il].k = k.clone();
                taken[il].v = v.clone();
            }
            {
                let st = &mut self.conv[il];
                if swa {
                    convolve(&mut k, &ly.k_conv, None, &mut st.k, n, nc);
                    convolve(&mut v, &ly.v_conv, None, &mut st.v, n, nc);
                } else {
                    let nd = nkv * nc;
                    let (mut dk, mut dv) = (vec![0.0f32; n * nd], vec![0.0f32; n * nd]);
                    matvec_f32(&ly.k_dyn, nd, &inputs[1], n, &mut dk);
                    matvec_f32(&ly.v_dyn, nd, &inputs[2], n, &mut dv);
                    convolve(&mut k, &ly.k_conv, Some(&dk), &mut st.k, n, nc);
                    convolve(&mut v, &ly.v_conv, Some(&dv), &mut st.v, n, nc);
                }
            }
            {
                let (qp, kp, vp, rp) =
                    (SyncPtr::new(&mut q), SyncPtr::new(&mut k), SyncPtr::new(&mut v), SyncPtr::new(&mut r));
                let nr = h.n_rel;
                each(n, &|t| {
                    // SAFETY: item t owns token t's rows of q, k, v and r
                    let (qt, kt, vt, rt) = unsafe {
                        (
                            qp.slice(t * qd, qd),
                            kp.slice(t * kvd, kvd),
                            vp.slice(t * kvd, kvd),
                            rp.slice(t * nh * nr, nh * nr),
                        )
                    };
                    for hh in 0..nh {
                        clip(&mut qt[hh * hd..(hh + 1) * hd], Some(&ly.q_clip[hh * hd..(hh + 1) * hd]), h.qk_clip);
                        clip(&mut rt[hh * nr..(hh + 1) * nr], Some(&ly.rel_clip[hh * nr..(hh + 1) * nr]), h.rel_clip);
                    }
                    for g in 0..nkv {
                        clip(&mut kt[g * hd..(g + 1) * hd], None, h.qk_clip);
                        let src = vt[g * hd..(g + 1) * hd].to_vec();
                        rms_plain(&mut vt[g * hd..(g + 1) * hd], &src, h.eps);
                    }
                    if !swa {
                        for a in qt.iter_mut().chain(rt.iter_mut()) {
                            *a *= tau[t];
                        }
                    }
                });
            }
            // keys and values into the cache
            {
                let c = &mut self.kv[il];
                for t in 0..n {
                    let row = c.row(pos0 + t);
                    for g in 0..nkv {
                        let at = (g * c.cap + row) * hd;
                        c.k[at..at + hd].copy_from_slice(&k[t * kvd + g * hd..t * kvd + (g + 1) * hd]);
                        c.v[at..at + hd].copy_from_slice(&v[t * kvd + g * hd..t * kvd + (g + 1) * hd]);
                    }
                }
            }
            lap.lap(3);
            // 4. attention: each (token, head) over its positions, with the relative bias and the sink
            let mut att = vec![0.0f32; n * qd];
            {
                let c = &self.kv[il];
                let ap = SyncPtr::new(&mut att);
                let (extent, nr) = (if swa { h.window } else { h.rel_extent }, h.n_rel);
                let scale = 1.0 / (hd as f32).sqrt();
                let grp = nh / nkv;
                let (q, r, sinks) = (&q, &r, &sinks);
                // tokens t_lo..t_hi of the block on the CPU (the GPU may take the first ones, gpu.rs)
                let cpu_att = |t_lo: usize, t_hi: usize| {
                    if n >= TILE_MIN {
                        // a block of tokens: tiles of 4 tokens x the query heads of one KV head, their scores in 4 x 4
                        // products, each row then masked to its own positions
                        let tt = 4;
                        let ntile = (t_hi - t_lo).div_ceil(tt);
                        crate::pool::par_for(nkv * ntile, &|i| {
                            let (g, t0) = (i / ntile, t_lo + i % ntile * tt);
                            let t1 = (t0 + tt).min(t_hi);
                            let rows: Vec<(usize, usize)> =
                                (t0..t1).flat_map(|t| (g * grp..(g + 1) * grp).map(move |hh| (t, hh))).collect();
                            let first_of = |p: usize| if swa { (p + 1).saturating_sub(h.window) } else { 0 };
                            let (lo, hi) = (first_of(pos0 + t0), pos0 + t1 - 1);
                            let nk = hi - lo + 1;
                            let key = |j: usize| {
                                let at = (g * c.cap + c.row(lo + j.min(nk - 1))) * hd;
                                &c.k[at..at + hd]
                            };
                            let qrow = |ri: usize| {
                                let (t, hh) = rows[ri.min(rows.len() - 1)];
                                &q[t * qd + hh * hd..t * qd + (hh + 1) * hd]
                            };
                            let nrow = rows.len();
                            let mut sc = vec![0.0f32; nrow.div_ceil(4) * 4 * nk];
                            for r0 in (0..nrow).step_by(4) {
                                let qa: [&[f32]; 4] = core::array::from_fn(|x| qrow(r0 + x));
                                for j0 in (0..nk).step_by(4) {
                                    let kb: [&[f32]; 4] = core::array::from_fn(|x| key(j0 + x));
                                    let s4 = dot4x4(qa, kb, hd);
                                    for (x, sx) in s4.iter().enumerate() {
                                        for (y, &v) in sx.iter().enumerate() {
                                            if j0 + y < nk {
                                                sc[(r0 + x) * nk + j0 + y] = v;
                                            }
                                        }
                                    }
                                }
                            }
                            for (ri, &(t, hh)) in rows.iter().enumerate() {
                                let p = pos0 + t;
                                let first = first_of(p);
                                let rv = &r[(t * nh + hh) * nr..(t * nh + hh + 1) * nr];
                                let span = (p - first + 1).min(extent);
                                let bias: Vec<f32> = (0..span)
                                    .map(|dd| kops::dot_f32(&ly.rel_bias[dd * nr..(dd + 1) * nr], rv))
                                    .collect();
                                let sink = sinks[t * nh + hh];
                                // this row's keys are first..=p
                                let s = &mut sc[ri * nk + (first - lo)..ri * nk + (p - lo) + 1];
                                let mut mx = sink;
                                for (j, sj) in s.iter_mut().enumerate() {
                                    let dist = p - first - j;
                                    *sj = *sj * scale + if dist < span { bias[dist] } else { 0.0 };
                                    mx = mx.max(*sj);
                                }
                                let mut den = (sink - mx).exp();
                                for sj in s.iter_mut() {
                                    *sj = (*sj - mx).exp();
                                    den += *sj;
                                }
                                // SAFETY: item i owns the heads of KV head g in tokens t0..t1 of att
                                let o = unsafe { ap.slice(t * qd + hh * hd, hd) };
                                for (j, &e) in s.iter().enumerate() {
                                    let at = (g * c.cap + c.row(first + j)) * hd;
                                    kops::axpy_f32(o, e / den, &c.v[at..at + hd]);
                                }
                            }
                        });
                    } else {
                        crate::pool::par_for((t_hi - t_lo) * nh, &|i| {
                            let (t, hh) = (t_lo + i / nh, i % nh);
                            let g = hh / grp;
                            let p = pos0 + t;
                            let first = if swa { (p + 1).saturating_sub(h.window) } else { 0 };
                            let qv = &q[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                            let rv = &r[(t * nh + hh) * nr..(t * nh + hh + 1) * nr];
                            // the bias for each distance the layer covers (0 beyond the table)
                            let span = (p - first + 1).min(extent);
                            let bias: Vec<f32> =
                                (0..span).map(|dd| kops::dot_f32(&ly.rel_bias[dd * nr..(dd + 1) * nr], rv)).collect();
                            let sink = sinks[t * nh + hh];
                            let mut s = vec![0.0f32; p - first + 1];
                            let mut mx = sink;
                            for (j, sj) in s.iter_mut().enumerate() {
                                let kp = first + j;
                                let at = (g * c.cap + c.row(kp)) * hd;
                                let dist = p - kp;
                                let b = if dist < span { bias[dist] } else { 0.0 };
                                *sj = kops::dot_f32(qv, &c.k[at..at + hd]) * scale + b;
                                mx = mx.max(*sj);
                            }
                            let mut den = (sink - mx).exp();
                            // SAFETY: item i owns head hh of token t's row of att
                            let o = unsafe { ap.slice(t * qd + hh * hd, hd) };
                            for (j, sj) in s.iter().enumerate() {
                                let e = (sj - mx).exp();
                                den += e;
                                let at = (g * c.cap + c.row(first + j)) * hd;
                                kops::axpy_f32(o, e, &c.v[at..at + hd]);
                            }
                            let inv = 1.0 / den;
                            for a in o.iter_mut() {
                                *a *= inv;
                            }
                        });
                    }
                };
                #[cfg(feature = "gpu")]
                let gp = super::gpu::submit(&super::gpu::Job {
                    il,
                    kv: c,
                    nkv,
                    nh,
                    hd,
                    window: if swa { h.window } else { 0 },
                    extent,
                    table: &ly.rel_bias,
                    q,
                    r,
                    sinks,
                    pos0,
                    n,
                });
                #[cfg(feature = "gpu")]
                let m = gp.as_ref().map_or(0, |p| p.m);
                #[cfg(not(feature = "gpu"))]
                let m = 0;
                let tc = std::time::Instant::now();
                cpu_att(m, n);
                #[cfg(feature = "gpu")]
                if let Some(p) = gp {
                    match super::gpu::collect(p, n, tc.elapsed().as_secs_f64()) {
                        // SAFETY: the CPU's tasks are done; these are the GPU's tokens' rows of att
                        Some(rows) => unsafe { ap.slice(0, m * qd) }.copy_from_slice(&rows),
                        None => cpu_att(0, m),
                    }
                }
                let _ = tc;
            }
            lap.lap(4);
            // 5. the gate, the output product and its convolution, then the residual (or a new stream)
            for (a, &gv) in att.iter_mut().zip(&gate) {
                *a *= crate::ops::sigmoid(gv);
            }
            let mut o = vec![0.0f32; n * d];
            {
                let two = self.w.layer(lw, "attn_output.weight")?;
                prod_f(&mut [(Mat::of(&two), &mut o[..])], &att, n);
            }
            if capture {
                taken[il].a = o.clone();
            }
            convolve(&mut o, &ly.a_conv, None, &mut self.conv[il].a, n, nc);
            if ip % h.res_block == 0 {
                blocks.push(norm_rows(&inp_sa));
                x = o;
            } else {
                for (a, b) in o.iter_mut().zip(&inp_sa) {
                    *a += b;
                }
                x = o;
            }
            lap.lap(5);
            // 6. the experts, on the depth mix of the streams (and the loop message), then their convolution
            let mut xe = mix(&blocks, &x, &ly.ffn_res, d, n, 1e-6);
            if let (Some(ctl), Some(m)) = (&ly.ctl, &msgs[3]) {
                control(&mut xe, m, &ctl[3], d, n, 1e-6);
            }
            let mut xn = vec![0.0f32; n * d];
            for t in 0..n {
                rms_norm(&mut xn[t * d..(t + 1) * d], &xe[t * d..(t + 1) * d], &ly.ffn_norm, h.eps);
            }
            let xnq = quant(&xn, n, d);
            let mut y = vec![0.0f32; n * d];
            if n == 1 {
                moe_token(&self.w, &ly.moe, &xn, xnq.view(), &mut y, &mut self.scratch)?;
            } else {
                moe_tokens(&self.w, &ly.moe, &xn, xnq.view(), &mut y, n)?;
            }
            lap.lap(6);
            if capture {
                taken[il].f = y.clone();
            }
            convolve(&mut y, &ly.f_conv, None, &mut self.conv[il].f, n, nc);
            for (a, b) in x.iter_mut().zip(&y) {
                *a += b;
            }
            lap.lap(7);
        }
        // the output: the depth mix of the rows wanted (all of them when the output is a feature), the norm, the
        // head on the last out_rows, the soft cap
        let fo = feat_layers.iter().position(|&l| l == h.n_layer);
        let r0 = if fo.is_some() { 0 } else { n - out_rows };
        let m = n - r0;
        let sub_blocks: Vec<Vec<f32>> = blocks.iter().map(|b| b[r0 * d..n * d].to_vec()).collect();
        let xo = mix(&sub_blocks, &x[r0 * d..n * d], &self.out_res, d, m, 1e-6);
        let mut xf = vec![0.0f32; m * d];
        for t in 0..m {
            rms_norm(&mut xf[t * d..(t + 1) * d], &xo[t * d..(t + 1) * d], &self.out_norm, h.eps);
        }
        if let Some(f) = fo {
            for t in 0..n {
                feats[(t * nf + f) * d..(t * nf + f + 1) * d].copy_from_slice(&xf[t * d..(t + 1) * d]);
            }
        }
        let first = n - out_rows - r0;
        let xfq = quant(&xf[first * d..], out_rows, d);
        let head = self.w.need("output.weight")?;
        let mut full = vec![0.0f32; out_rows * h.n_vocab_pad];
        prod(&mut [(Mat::of(&head), &mut full[..])], xfq.view(), out_rows);
        if logits.len() < out_rows * h.n_vocab {
            return err("logits buffer too small");
        }
        for r in 0..out_rows {
            let src = &full[r * h.n_vocab_pad..r * h.n_vocab_pad + h.n_vocab];
            for (o, &l) in logits[r * h.n_vocab..(r + 1) * h.n_vocab].iter_mut().zip(src) {
                *o = if h.softcap > 0.0 { h.softcap * (l / h.softcap).tanh() } else { l };
            }
        }
        self.blk = capture.then(|| Blk { pos0, n, before, inputs: taken });
        self.pos = pos0 + n;
        self.hi = self.hi.max(self.pos);
        lap.lap(0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hp() -> InkHp {
        InkHp {
            n_layer: 48,
            n_phys: 24,
            d: 256,
            n_head: 2,
            n_kv: 1,
            hd: 128,
            n_rel: 16,
            rel_extent: 1024,
            window: 1024,
            n_conv: 4,
            res_block: 6,
            loop_start: 6,
            loop_end: 18,
            n_pass: 3,
            n_expert: 4,
            n_used: 2,
            d_ff: 1152,
            eps: 1e-6,
            qk_clip: 1.0,
            rel_clip: 1.0,
            log_floor: 8192.0,
            log_alpha: 0.1,
            softcap: 30.0,
            n_vocab: 1,
            n_vocab_pad: 1,
            situ_beta: 4.0,
            situ_lb: 25.0,
            w_scale: 8.0,
            swa: vec![true; 48],
        }
    }

    /// llama.cpp's loop_layer: 0..6 themselves, 6..42 the core three times, 42..48 the file's 18..24.
    #[test]
    fn loop_layers() {
        let h = hp();
        let got: Vec<usize> = (0..48).map(|il| h.phys(il)).collect();
        let mut want: Vec<usize> = (0..6).collect();
        for _ in 0..3 {
            want.extend(6..18);
        }
        want.extend(18..24);
        assert_eq!(got, want);
        assert_eq!((h.pass(5), h.pass(6), h.pass(17), h.pass(18), h.pass(41), h.pass(42)), (0, 0, 0, 1, 2, 0));
    }

    /// The convolution against its definition: out_t = x_t + sum_j w_j x_(t - 3 + j), scaled by 1 / sqrt(5), and a
    /// block of 3 then a block of 2 give the same as one block of 5 (the state carries the inputs over).
    #[test]
    fn convolution_carries_state() {
        // convolve runs on the pool, which takes one caller at a time
        let _one = crate::pool::one_caller();
        let (ch, nc) = (3usize, 4usize);
        let taps: Vec<f32> = (0..ch * nc).map(|i| 0.1 * i as f32 - 0.4).collect();
        let xs: Vec<f32> = (0..5 * ch).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut one = xs.clone();
        let mut st = vec![0.0f32; 3 * ch];
        convolve(&mut one, &taps, None, &mut st, 5, nc);
        let (mut a, mut b) = (xs[..3 * ch].to_vec(), xs[3 * ch..].to_vec());
        let mut st2 = vec![0.0f32; 3 * ch];
        convolve(&mut a, &taps, None, &mut st2, 3, nc);
        convolve(&mut b, &taps, None, &mut st2, 2, nc);
        assert_eq!([a, b].concat(), one);
        assert_eq!(st, st2);
        let xi = |t: isize, c: usize| if t < 0 { 0.0 } else { xs[t as usize * ch + c] };
        for t in 0..5 {
            for c in 0..ch {
                let mut o = xi(t as isize, c);
                for j in 0..nc {
                    o += taps[c * nc + j] * xi(t as isize - 3 + j as isize, c);
                }
                assert!((one[t * ch + c] - o / 5f32.sqrt()).abs() < 1e-5);
            }
        }
    }
}
