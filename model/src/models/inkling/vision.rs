//! vision.rs - Inkling 2's vision tower (an mmproj GGUF with projector type inkling2v), after llama.cpp's
//! tools/mtmd/models/inkling2v.cpp and mtmd_image_preprocessor_inkling2v.
//!
//! The picture is padded at the right and bottom to whole 40-pixel squares (a 20-pixel patch, merged 2 x 2), with the
//! padding at raw value -1 before the normalisation (mean and deviation 0.5), as the reference pads; it is only scaled
//! down when its rows would pass the budget (TORC_VISION_TOKENS). Each 20 x 20 patch is embedded, the learned 32 x 32
//! position table (bilinear, half-pixel centres, as ggml_interpolate) is added, a CLS row goes first, and a pre-norm
//! runs before 23 ViT blocks (LayerNorm, attention with 2-D RoPE: the first half of each head's dimensions by column,
//! the second by row, adjacent pairs, theta 10000; layer scales; a GELU feed-forward). The CLS row is dropped, each
//! 2 x 2 window's four rows are put side by side, and two products with GELU between them give rows as wide as the
//! language model. Those rows go into the prompt in place of the image (not normalised by token_embd_norm).
//!
//! The products are the Qwen tower's (qwen/vision.rs). The attention rotates pairs (i, i + half) of each head; the q
//! and k weights are laid out at load so that their adjacent pairs land there, which leaves every dot product the
//! reference's.

use crate::legacy_vision::{ImageRows, add_into, bf16, f16, linear_16, linear_f32, register};
use format::gguf::Gguf;
use format::meta::Meta;
use format::{Result, err};
use std::sync::Arc;

/// The 16 dot products of a[r] and b[c] (r, c < 4) over their first len numbers (len a multiple of 4): each pass
/// loads 4 numbers of every row once for 16 multiply-adds.
#[inline]
fn dot4x4(a: [&[f32]; 4], b: [&[f32]; 4], len: usize) -> [[f32; 4]; 4] {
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
    core::array::from_fn(|r| core::array::from_fn(|c| kernels::ops::dot_f32(&a[r][..len], &b[c][..len])))
}

struct Block {
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    ls1: Vec<f32>,
    ls2: Vec<f32>,
    /// q, k and v as one BF16 matrix (q and k rows laid out for the pair rotation), and its bias
    qkv: (Vec<u16>, Vec<f32>),
    out: (Vec<u16>, Vec<f32>),
    up: (Vec<u16>, Vec<f32>),
    down: (Vec<u16>, Vec<f32>),
}

pub struct Tower {
    dim: usize,
    heads: usize,
    patch: usize,
    merge: usize,
    grid: usize,
    ffn: usize,
    eps: f32,
    out_dim: usize,
    patch_w: Vec<f32>,
    pos: Vec<f32>,
    cls: Vec<f32>,
    pre_ln: (Vec<f32>, Vec<f32>),
    blocks: Vec<Block>,
    mm1: Vec<u16>,
    mm2: Vec<u16>,
    /// the matrices' type: 30 (BF16) or 1 (F16)
    wty: u32,
}

/// GELU with erf (ggml_gelu_erf). erf by Abramowitz and Stegun 7.1.26 (error under 1.5e-7).
fn gelu_erf(x: f32) -> f32 {
    let z = x as f64 / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z.abs());
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-z * z).exp();
    let erf = if z >= 0.0 { y } else { -y };
    (0.5 * x as f64 * (1.0 + erf)) as f32
}

fn layer_norm(x: &[f32], d: usize, w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    crate::legacy_vision::par_pieces(out, 16 * d, &|off, piece| {
        for (xr, or) in x[off..off + piece.len()].chunks_exact(d).zip(piece.chunks_exact_mut(d)) {
            let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = xr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            let s = 1.0 / (var as f32 + eps).sqrt();
            for i in 0..d {
                or[i] = (xr[i] - mean as f32) * s * w[i] + b[i];
            }
        }
    });
}

/// Full attention over all n rows, per head, from the fused qkv rows (q, k, v each nh * hd wide): q and k rotated
/// first (pairs i, i + hd / 2, with each row's table), then scores by 4 x 4 tiles (inkling.rs dot4x4), a softmax, and
/// the values summed. out is n x nh * hd.
fn attention(qkv: &[f32], n: usize, nh: usize, hd: usize, rope: &[(Vec<f32>, Vec<f32>)], out: &mut [f32]) {
    let d = nh * hd;
    let half = hd / 2;
    // head-major copies: [head][row][hd], q and k rotated
    let (mut q, mut k, mut v) = (vec![0.0f32; n * d], vec![0.0f32; n * d], vec![0.0f32; n * d]);
    for r in 0..n {
        let row = &qkv[r * 3 * d..(r + 1) * 3 * d];
        let (cs, sn) = &rope[r];
        for h in 0..nh {
            let dst = (h * n + r) * hd;
            for (src, tgt, rot) in [(0, &mut q, true), (d, &mut k, true), (2 * d, &mut v, false)] {
                let sv = &row[src + h * hd..src + (h + 1) * hd];
                let t = &mut tgt[dst..dst + hd];
                if rot {
                    for i in 0..half {
                        t[i] = sv[i] * cs[i] - sv[i + half] * sn[i];
                        t[i + half] = sv[i + half] * cs[i] + sv[i] * sn[i];
                    }
                } else {
                    t.copy_from_slice(sv);
                }
            }
        }
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let nq = n.div_ceil(4);
    let op = crate::pool::SyncPtr::new(out);
    crate::pool::par_for(nh * nq, &|c| {
        let (h, q0) = (c / nq, c % nq * 4);
        let at = |r: usize| (h * n + r.min(n - 1)) * hd..(h * n + r.min(n - 1) + 1) * hd;
        let qa: [&[f32]; 4] = std::array::from_fn(|i| &q[at(q0 + i)]);
        let mut sc = vec![0.0f32; 4 * n];
        for j in (0..n).step_by(4) {
            let kb: [&[f32]; 4] = std::array::from_fn(|i| &k[at(j + i)]);
            let s4 = dot4x4(qa, kb, hd);
            for (i, si) in s4.iter().enumerate() {
                for (l, &x) in si.iter().enumerate() {
                    if j + l < n {
                        sc[i * n + j + l] = x * scale;
                    }
                }
            }
        }
        for i in 0..4 {
            let r = q0 + i;
            if r >= n {
                break;
            }
            let s = &mut sc[i * n..(i + 1) * n];
            let mx = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut den = 0.0f32;
            for x in s.iter_mut() {
                *x = (*x - mx).exp();
                den += *x;
            }
            // SAFETY: this task alone writes head h of rows q0..q0 + 4
            let o = unsafe { op.slice(r * d + h * hd, hd) };
            o.fill(0.0);
            for (j, &e) in s.iter().enumerate() {
                kernels::ops::axpy_f32(o, e / den, &v[at(j)]);
            }
        }
    });
}

impl Tower {
    pub fn open(path: &str) -> Result<Tower> {
        let g = Gguf::open(path)?;
        let m = Meta::parse(&g.metadata)?;
        if m.str("clip.projector_type").or(m.str("clip.vision.projector_type")) != Some("inkling2v") {
            return err(format!("{path}: not an inkling2v projector"));
        }
        let need = |k: &str| m.u32(k).map(|v| v as usize).ok_or_else(|| format::Error(format!("{path}: missing {k}")));
        let (dim, nb, heads) = (
            need("clip.vision.embedding_length")?,
            need("clip.vision.block_count")?,
            need("clip.vision.attention.head_count")?,
        );
        let (patch, size, merge, ffn) = (
            need("clip.vision.patch_size")?,
            need("clip.vision.image_size")?,
            need("clip.vision.spatial_merge_size")?,
            need("clip.vision.feed_forward_length")?,
        );
        let out_dim = need("clip.vision.projection_dim")?;
        let eps = m.f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5);
        let hd = dim / heads;
        if merge != 2 || dim % heads != 0 || hd % 4 != 0 || size % patch != 0 {
            return err(format!("{path}: unexpected vision geometry"));
        }
        let file = std::fs::File::open(path).map_err(|e| format::Error(format!("{path}: {e}")))?;
        // SAFETY: the file is only read, and nothing here outlives the map but owned copies
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format::Error(format!("{path}: {e}")))?;
        let t = |name: &str| g.tensor(name).ok_or_else(|| format::Error(format!("{path}: missing tensor {name}")));
        let f32s = |name: &str| -> Result<Vec<f32>> {
            let t = t(name)?;
            let b = &map[t.offset as usize..(t.offset + t.bytes) as usize];
            match t.ty {
                0 => Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
                30 => Ok(b.chunks_exact(2).map(|c| bf16(u16::from_le_bytes(c.try_into().unwrap()))).collect()),
                1 => Ok(b.chunks_exact(2).map(|c| f16(u16::from_le_bytes(c.try_into().unwrap()))).collect()),
                ty => err(format!("{path}: tensor {name}: type {ty}")),
            }
        };
        // the matrices' type, BF16 or F16 (Unsloth ships both projectors), the projector's first one telling
        let wty = t("mm.1.weight")?.ty;
        if wty != 30 && wty != 1 {
            return err(format!("{path}: matrices of type {wty} (BF16 or F16 expected)"));
        }
        // a BF16 or F16 matrix's rows (rows x cols), as u16
        let rows16 = |name: &str, rows: usize, cols: usize| -> Result<Vec<u16>> {
            let t = t(name)?;
            if t.ty != wty || t.dims[0] as usize != cols || t.dims[1] as usize != rows {
                return err(format!(
                    "{path}: tensor {name}: expected a BF16 or F16 matrix of {rows} x {cols}, all one type"
                ));
            }
            let b = &map[t.offset as usize..(t.offset + t.bytes) as usize];
            Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        // within each head, row 2j goes to j and row 2j + 1 to j + hd / 2
        let lay = |rows: &[u16], bias: &[f32]| -> (Vec<u16>, Vec<f32>) {
            let (mut w, mut b) = (vec![0u16; rows.len()], vec![0.0f32; bias.len()]);
            for h in 0..heads {
                for i in 0..hd {
                    let dst = h * hd + if i % 2 == 0 { i / 2 } else { hd / 2 + i / 2 };
                    let src = h * hd + i;
                    w[dst * dim..(dst + 1) * dim].copy_from_slice(&rows[src * dim..(src + 1) * dim]);
                    b[dst] = bias[src];
                }
            }
            (w, b)
        };
        let mut blocks = Vec::with_capacity(nb);
        for i in 0..nb {
            let p = format!("v.blk.{i}");
            let f = |s: &str| f32s(&format!("{p}.{s}"));
            let (qw, qb) = lay(&rows16(&format!("{p}.attn_q.weight"), dim, dim)?, &f("attn_q.bias")?);
            let (kw, kb) = lay(&rows16(&format!("{p}.attn_k.weight"), dim, dim)?, &f("attn_k.bias")?);
            let mut qkv = qw;
            qkv.extend(kw);
            qkv.extend(rows16(&format!("{p}.attn_v.weight"), dim, dim)?);
            let mut qkv_b = qb;
            qkv_b.extend(kb);
            qkv_b.extend(f("attn_v.bias")?);
            blocks.push(Block {
                ln1: (f("ln1.weight")?, f("ln1.bias")?),
                ln2: (f("ln2.weight")?, f("ln2.bias")?),
                ls1: f("ls1.weight")?,
                ls2: f("ls2.weight")?,
                qkv: (qkv, qkv_b),
                out: (rows16(&format!("{p}.attn_out.weight"), dim, dim)?, f("attn_out.bias")?),
                up: (rows16(&format!("{p}.ffn_up.weight"), ffn, dim)?, f("ffn_up.bias")?),
                down: (rows16(&format!("{p}.ffn_down.weight"), dim, ffn)?, f("ffn_down.bias")?),
            });
        }
        let md = dim * merge * merge;
        let grid = size / patch;
        let pos = f32s("v.position_embd.weight")?;
        let patch_w = f32s("v.patch_embd.weight")?;
        if pos.len() != grid * grid * dim || patch_w.len() != dim * 3 * patch * patch {
            return err(format!("{path}: position table or patch embedding of an unexpected size"));
        }
        let cls: Vec<f32> =
            f32s("v.class_embd")?.iter().zip(f32s("v.class_position_embd.weight")?).map(|(a, b)| a + b).collect();
        let mm1 = rows16("mm.1.weight", md, md)?;
        let mm2 = rows16("mm.2.weight", out_dim, md)?;
        Ok(Tower {
            dim,
            heads,
            patch,
            merge,
            grid,
            ffn,
            eps,
            out_dim,
            patch_w,
            pos,
            cls,
            pre_ln: (f32s("v.pre_ln.weight")?, f32s("v.pre_ln.bias")?),
            blocks,
            mm1,
            mm2,
            wty,
        })
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// The position table resized to w x h patches (ggml_interpolate, bilinear, half-pixel centres), row-major.
    fn pos_rows(&self, w: usize, h: usize) -> Vec<f32> {
        let (d, g) = (self.dim, self.grid);
        if (w, h) == (g, g) {
            return self.pos.clone();
        }
        let src = |i: usize, n: usize| -> (usize, usize, f32) {
            let f = (i as f32 + 0.5) * g as f32 / n as f32 - 0.5;
            let lo = f.floor();
            let t = f - lo;
            let a = (lo.max(0.0) as usize).min(g - 1);
            let b = ((lo + 1.0).max(0.0) as usize).min(g - 1);
            (a, b, t)
        };
        let mut out = vec![0.0f32; w * h * d];
        for y in 0..h {
            let (y0, y1, ty) = src(y, h);
            for x in 0..w {
                let (x0, x1, tx) = src(x, w);
                let row = |yy: usize, xx: usize| &self.pos[(yy * g + xx) * d..(yy * g + xx + 1) * d];
                let (a, b, c, e) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
                let o = &mut out[(y * w + x) * d..(y * w + x + 1) * d];
                for i in 0..d {
                    let top = a[i] + (b[i] - a[i]) * tx;
                    let bot = c[i] + (e[i] - c[i]) * tx;
                    o[i] = top + (bot - top) * ty;
                }
            }
        }
        out
    }

    /// The rows of an RGB picture (w x h, values 0..255), padded to whole windows.
    pub fn encode(&self, rgb: &[u8], w: usize, h: usize) -> Result<ImageRows> {
        let (p, d, a) = (self.patch, self.dim, self.patch * self.merge);
        let (pw, ph) = (w.div_ceil(a) * a, h.div_ceil(a) * a);
        let (gw, gh) = (pw / p, ph / p);
        let n = gw * gh;
        // the patches, channel-major within each (as the patch embedding's weights are), the padding at raw -1
        let k = 3 * p * p;
        let mut patches = vec![0.0f32; n * k];
        let norm = |v: f32| (v - 127.5) / 127.5;
        for gy in 0..gh {
            for gx in 0..gw {
                let o = &mut patches[(gy * gw + gx) * k..(gy * gw + gx + 1) * k];
                for c in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            let (x, y) = (gx * p + kx, gy * p + ky);
                            let v = if x < w && y < h { rgb[(y * w + x) * 3 + c] as f32 } else { -1.0 };
                            o[(c * p + ky) * p + kx] = norm(v);
                        }
                    }
                }
            }
        }
        // the rows: CLS, then the patches with their positions
        let mut x = vec![0.0f32; (n + 1) * d];
        x[..d].copy_from_slice(&self.cls);
        linear_f32(&patches, n, k, &self.patch_w, d, &vec![0.0; d], &mut x[d..]);
        add_into(&mut x[d..], &self.pos_rows(gw, gh));
        let mut xn = vec![0.0f32; (n + 1) * d];
        layer_norm(&x, d, &self.pre_ln.0, &self.pre_ln.1, self.eps, &mut xn);
        std::mem::swap(&mut x, &mut xn);
        // each row's rotation: half its pairs by its column, half by its row (CLS at 0, 0; patches from 1)
        let (hd, nh) = (d / self.heads, self.heads);
        let (half, quarter) = (hd / 2, hd / 4);
        let inv: Vec<f32> = (0..quarter).map(|j| 10000f32.powf(-2.0 * j as f32 / half as f32)).collect();
        let rope: Vec<(Vec<f32>, Vec<f32>)> = (0..=n)
            .map(|r| {
                let (cx, cy) = if r == 0 { (0, 0) } else { ((r - 1) % gw + 1, (r - 1) / gw + 1) };
                let (mut cs, mut sn) = (vec![0.0f32; half], vec![0.0f32; half]);
                for i in 0..half {
                    let pos = if i < quarter { cx } else { cy } as f32;
                    let t = pos * inv[i % quarter];
                    cs[i] = t.cos();
                    sn[i] = t.sin();
                }
                (cs, sn)
            })
            .collect();
        let rows = n + 1;
        let mut qkv = vec![0.0f32; rows * 3 * d];
        let mut att = vec![0.0f32; rows * d];
        let mut tmp = vec![0.0f32; rows * d];
        let mut mid = vec![0.0f32; rows * self.ffn];
        for b in &self.blocks {
            layer_norm(&x, d, &b.ln1.0, &b.ln1.1, self.eps, &mut xn);
            linear_16(&xn, rows, d, &b.qkv.0, self.wty, 3 * d, &b.qkv.1, &mut qkv);
            attention(&qkv, rows, nh, hd, &rope, &mut att);
            linear_16(&att, rows, d, &b.out.0, self.wty, d, &b.out.1, &mut tmp);
            for (i, v) in tmp.iter_mut().enumerate() {
                *v *= b.ls1[i % d];
            }
            add_into(&mut x, &tmp);
            layer_norm(&x, d, &b.ln2.0, &b.ln2.1, self.eps, &mut xn);
            linear_16(&xn, rows, d, &b.up.0, self.wty, self.ffn, &b.up.1, &mut mid);
            crate::legacy_vision::par_pieces(&mut mid, 1 << 14, &|_, piece| {
                piece.iter_mut().for_each(|v| *v = gelu_erf(*v))
            });
            linear_16(&mid, rows, self.ffn, &b.down.0, self.wty, d, &b.down.1, &mut tmp);
            for (i, v) in tmp.iter_mut().enumerate() {
                *v *= b.ls2[i % d];
            }
            add_into(&mut x, &tmp);
        }
        // the CLS row dropped, each 2 x 2 window side by side: (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)
        let (mw, mh) = (gw / self.merge, gh / self.merge);
        let md = d * self.merge * self.merge;
        let mut merged = vec![0.0f32; mw * mh * md];
        for my in 0..mh {
            for mx in 0..mw {
                let o = &mut merged[(my * mw + mx) * md..(my * mw + mx + 1) * md];
                for (j, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                    let r = 1 + (2 * my + dy) * gw + 2 * mx + dx;
                    o[j * d..(j + 1) * d].copy_from_slice(&x[r * d..(r + 1) * d]);
                }
            }
        }
        let nm = mw * mh;
        let mut h1 = vec![0.0f32; nm * md];
        linear_16(&merged, nm, md, &self.mm1, self.wty, md, &vec![0.0; md], &mut h1);
        crate::legacy_vision::par_pieces(&mut h1, 1 << 14, &|_, piece| {
            piece.iter_mut().for_each(|v| *v = gelu_erf(*v))
        });
        let mut out = vec![0.0f32; nm * self.out_dim];
        linear_16(&h1, nm, md, &self.mm2, self.wty, self.out_dim, &vec![0.0; self.out_dim], &mut out);
        Ok(ImageRows { mh, mw, dim: self.out_dim, rows: out })
    }

    /// The image bytes (PNG or JPEG) as row ids for the prompt, encoded once per distinct image (the registry keeps
    /// them). Scaled down, keeping its proportions, only when its rows would pass `max_rows`.
    pub fn embed(&self, bytes: &[u8], max_rows: usize) -> Result<Vec<u32>> {
        let hash = *blake3::hash(bytes).as_bytes();
        if let Some(ids) = crate::legacy_vision::known(hash) {
            return Ok(ids);
        }
        let img = image::load_from_memory(bytes).map_err(|e| format::Error(format!("image: {e}")))?;
        let rgba = img.to_rgba8();
        let (mut w, mut h) = (rgba.width() as usize, rgba.height() as usize);
        if w == 0 || h == 0 {
            return err("image: empty");
        }
        // transparency over white
        let mut rgb = image::RgbImage::new(w as u32, h as u32);
        for (o, px) in rgb.pixels_mut().zip(rgba.pixels()) {
            let a = px[3] as u32;
            for c in 0..3 {
                o[c] = ((px[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
            }
        }
        let a = self.patch * self.merge;
        let rows_of = |w: usize, h: usize| w.div_ceil(a) * h.div_ceil(a);
        let max_rows = max_rows.clamp(1, crate::legacy_vision::MAX_ROWS);
        let rgb = if rows_of(w, h) > max_rows {
            let s = (max_rows as f64 / rows_of(w, h) as f64).sqrt();
            let (mut tw, mut th) = (((w as f64 * s) as usize).max(1), ((h as f64 * s) as usize).max(1));
            while rows_of(tw, th) > max_rows {
                tw = (tw * 97 / 100).max(1);
                th = (th * 97 / 100).max(1);
            }
            (w, h) = (tw, th);
            image::imageops::resize(&rgb, tw as u32, th as u32, image::imageops::FilterType::CatmullRom)
        } else {
            rgb
        };
        let t = std::time::Instant::now();
        let rows = Arc::new(self.encode(rgb.as_raw(), w, h)?);
        eprintln!("torc-server: image {} x {} rows read in {:.2} s", rows.mh, rows.mw, t.elapsed().as_secs_f64());
        Ok(register(hash, rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot4x4_matches_scalar_products() {
        let a: [[f32; 8]; 4] = std::array::from_fn(|r| std::array::from_fn(|i| (r * 8 + i) as f32 - 9.0));
        let b: [[f32; 8]; 4] = std::array::from_fn(|r| std::array::from_fn(|i| (r + 2 * i) as f32 - 5.0));
        let out = dot4x4(a.each_ref().map(|v| &v[..]), b.each_ref().map(|v| &v[..]), 8);
        for r in 0..4 {
            for c in 0..4 {
                let want: f32 = a[r].iter().zip(&b[c]).map(|(x, y)| x * y).sum();
                assert_eq!(out[r][c], want, "row {r}, column {c}");
            }
        }
    }

    #[test]
    fn gelu_erf_matches_known_values() {
        for (x, want) in [(0.0f32, 0.0f32), (1.0, 0.841_344_7), (-1.0, -0.158_655_3), (2.5, 2.484_475)] {
            assert!((gelu_erf(x) - want).abs() < 1e-5, "{x}: {} vs {want}", gelu_erf(x));
        }
    }
}
