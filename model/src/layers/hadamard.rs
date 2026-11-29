//! hadamard.rs - PrismML's Hadamard-folded weights (the `prism.hadamard.*` metadata of the Ternary Bonsai GGUFs). Each
//! listed weight is stored as W*D*H: the weight times a +1/-1 sign vector D (one per input width) and the normalised
//! Sylvester Walsh-Hadamard matrix H, block-diagonal in blocks of `block_size` along the input. Since H*H = I and
//! D*D = I, W*x = (W*D*H)*(H*(D*x)), so the matmul input gets the signs, then the block transform. The token
//! embedding stores rotated rows: its lookup gets the inverse, h = D*(H*z). With `gdn_v_grouped`, ssm_out was folded
//! with its value heads in grouped order, while the DeltaNet writes them tiled, so its input is permuted first.
//!
//! The transform is applied where each folded weight's input is quantised, and only when every foldable weight of the
//! file is listed (load refuses a file that folds only some of them): the f32 rows next to the Q8 rows stay in the
//! primal basis, for the unfolded f32 products (ssm_alpha, ssm_beta) that read them.

use format::meta::{Meta, Value};
use format::{Result, err};
use kernels::{Q8m, ops as kops};
use std::collections::HashMap;
use std::sync::OnceLock;

pub struct Hd {
    block: usize,
    /// the sign vector of each input width (empty: identity signs)
    signs: HashMap<usize, Vec<f32>>,
    /// ssm_out's value-head geometry (key heads, value heads per key head), when gdn_v_grouped
    gdn: Option<(usize, usize)>,
}

static HD: OnceLock<Option<Hd>> = OnceLock::new();

/// The weight kinds the transform is applied to (as llama.cpp's loader accepts them), within a layer.
const KINDS: [&str; 9] =
    ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];

fn foldable(name: &str) -> bool {
    if name == "output.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("blk.") else { return false };
    let Some((l, kind)) = rest.split_once('.') else { return false };
    !l.is_empty()
        && l.bytes().all(|b| b.is_ascii_digit())
        && (kind == "ssm_out.weight" || KINDS.iter().any(|k| kind.strip_suffix(".weight") == Some(k)))
}

/// Reads the file's prism.hadamard metadata (none: no transform). `tensors` are the file's tensor names; the list of
/// folded weights must be exactly its foldable ones. `gdn` is (value heads, key heads) of the DeltaNet, if any.
pub fn load(m: &Meta, tensors: &[String], gdn: Option<(usize, usize)>) -> Result<()> {
    let hd = parse(m, tensors, gdn)?;
    if let Some(h) = &hd {
        eprintln!(
            "hadamard: folded weights in blocks of {}, {} sign vector(s){}",
            h.block,
            h.signs.len(),
            if h.gdn.is_some() { ", ssm_out in grouped value-head order" } else { "" }
        );
    }
    let _ = HD.set(hd);
    Ok(())
}

fn strs(m: &Meta, key: &str) -> Vec<String> {
    match m.get(key) {
        Some(Value::Array(_, v)) => {
            v.iter().filter_map(|x| if let Value::Str(s) = x { Some(s.clone()) } else { None }).collect()
        }
        _ => Vec::new(),
    }
}

fn parse(m: &Meta, tensors: &[String], gdn: Option<(usize, usize)>) -> Result<Option<Hd>> {
    let Some(ver) = m.u32("prism.hadamard.version") else { return Ok(None) };
    if ver != 1 {
        return err(format!("prism.hadamard.version {ver} is not supported (only 1, an untied output)"));
    }
    if m.str("prism.hadamard.transform") != Some("normalized-sylvester-walsh-hadamard")
        || m.str("prism.hadamard.axis") != Some("input-last-dimension")
    {
        return err("prism.hadamard: unsupported transform or axis");
    }
    let block = m.u32("prism.hadamard.block_size").unwrap_or(0) as usize;
    if block == 0 || !block.is_power_of_two() {
        return err(format!("prism.hadamard.block_size {block} is not a power of two"));
    }
    let mut signs = HashMap::new();
    match m.str("prism.hadamard.sign_mode") {
        Some("identity") => {}
        Some("explicit") => {
            let widths = m.ints("prism.hadamard.sign_widths").unwrap_or_default();
            let vals = m.ints("prism.hadamard.sign_values").unwrap_or_default();
            if widths.is_empty() {
                return err("prism.hadamard: explicit signs without sign_widths");
            }
            let mut off = 0usize;
            for w in widths {
                let w = w as usize;
                if w == 0 || !w.is_multiple_of(block) || off + w > vals.len() {
                    return err(format!("prism.hadamard: bad sign width {w}"));
                }
                let v: Vec<f32> = vals[off..off + w].iter().map(|&s| s as f32).collect();
                if v.iter().any(|&s| s != 1.0 && s != -1.0) || signs.insert(w, v).is_some() {
                    return err("prism.hadamard: sign values must be +/-1, one vector per width");
                }
                off += w;
            }
            if off != vals.len() {
                return err("prism.hadamard: sign_values length mismatch");
            }
        }
        s => return err(format!("prism.hadamard: unsupported sign_mode {s:?}")),
    }
    let mut listed = strs(m, "prism.hadamard.weight_names");
    let mut want: Vec<String> = tensors.iter().filter(|n| foldable(n)).cloned().collect();
    listed.sort();
    want.sort();
    if listed != want {
        return err(format!(
            "prism.hadamard: the file folds {} weights, but {} are on the transformed paths",
            listed.len(),
            want.len()
        ));
    }
    if strs(m, "prism.hadamard.inverse_weight_names") != ["token_embd.weight"] {
        return err("prism.hadamard: only a latent token_embd is supported");
    }
    let grouped = matches!(m.get("prism.hadamard.gdn_v_grouped"), Some(Value::Bool(true)));
    let gdn = match (grouped, gdn) {
        (false, _) => None,
        (true, Some((nv, nk))) if nk > 0 && nv.is_multiple_of(nk) => Some((nk, nv / nk)),
        _ => return err("prism.hadamard: gdn_v_grouped without a DeltaNet head geometry"),
    };
    Ok(Some(Hd { block, signs, gdn }))
}

/// Whether the loaded model's weights are folded.
pub fn on() -> bool {
    HD.get().is_some_and(|h| h.is_some())
}

/// The block size of the transform (when on).
pub fn block() -> usize {
    HD.get().and_then(|h| h.as_ref()).map_or(1, |h| h.block)
}

/// The normalised Walsh-Hadamard transform of one block, in place (Sylvester order: H[r][c] = (-1)^popcount(r & c)).
/// The first two butterfly stages go a quad at a time, the others over contiguous halves (which vectorise), with the
/// scale folded into the last stage.
fn fwht(v: &mut [f32]) {
    let n = v.len();
    let k = 1.0 / (n as f32).sqrt();
    if n < 8 {
        let mut s = 1;
        while s < n {
            for i in (0..n).step_by(2 * s) {
                for j in i..i + s {
                    let (a, b) = (v[j], v[j + s]);
                    (v[j], v[j + s]) = (a + b, a - b);
                }
            }
            s *= 2;
        }
        v.iter_mut().for_each(|x| *x *= k);
        return;
    }
    for q in v.chunks_exact_mut(4) {
        let (s0, d0, s1, d1) = (q[0] + q[1], q[0] - q[1], q[2] + q[3], q[2] - q[3]);
        (q[0], q[1], q[2], q[3]) = (s0 + s1, d0 + d1, s0 - s1, d0 - d1);
    }
    let mut s = 4;
    while 2 * s < n {
        for blk in v.chunks_exact_mut(2 * s) {
            let (lo, hi) = blk.split_at_mut(s);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        s *= 2;
    }
    let (lo, hi) = v.split_at_mut(s);
    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
        (*a, *b) = ((*a + *b) * k, (*a - *b) * k);
    }
}

/// x <- H*(D*x) for the part of a row of `width` that starts at `off` (a whole number of blocks).
pub fn fwd_part(x: &mut [f32], width: usize, off: usize) {
    let Some(Some(h)) = HD.get() else { return };
    if let Some(s) = h.signs.get(&width) {
        for (v, d) in x.iter_mut().zip(&s[off..]) {
            *v *= d;
        }
    } else if !h.signs.is_empty() {
        panic!("prism.hadamard: no sign vector for width {width}");
    }
    for b in x.chunks_exact_mut(h.block) {
        fwht(b);
    }
}

/// x <- H*(D*x) for a whole row.
pub fn fwd(x: &mut [f32]) {
    fwd_part(x, x.len(), 0);
}

/// ssm_out's input: the value heads from tiled order [hd, nk, rep] to grouped [hd, rep, nk], then fwd.
pub fn fwd_gdn(x: &mut [f32]) {
    let Some(Some(h)) = HD.get() else { return };
    if let Some((nk, rep)) = h.gdn {
        let hd = x.len() / (nk * rep);
        let mut src = crate::scratch::buf::<f32>("hadamard.gdn", x.len());
        src.copy_from_slice(x);
        for r in 0..rep {
            for k in 0..nk {
                let (from, to) = (hd * (k + nk * r), hd * (r + rep * k));
                x[to..to + hd].copy_from_slice(&src[from..from + hd]);
            }
        }
    }
    fwd(x);
}

/// An embedding row from the latent basis: x <- D*(H*x).
pub fn inv(x: &mut [f32]) {
    let Some(Some(h)) = HD.get() else { return };
    for b in x.chunks_exact_mut(h.block) {
        fwht(b);
    }
    if let Some(s) = h.signs.get(&x.len()) {
        for (v, d) in x.iter_mut().zip(s) {
            *v *= d;
        }
    }
}

/// Quantises a normed row for the folded products: as is when off, else its transform (x itself is unchanged).
pub fn quant(x: &[f32], y: Q8m) {
    if !on() {
        return kops::q8k_quantize(x, y);
    }
    let mut t = crate::scratch::buf::<f32>("hadamard.row", x.len());
    t.copy_from_slice(x);
    fwd(&mut t);
    kops::q8k_quantize(&t, y);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_matches_the_matrix_and_is_its_own_inverse() {
        for n in [2usize, 4, 16, 1024] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let mut y = x.clone();
            fwht(&mut y);
            for r in 0..n {
                let dot: f64 =
                    (0..n).map(|c| if (r & c).count_ones() % 2 == 1 { -x[c] as f64 } else { x[c] as f64 }).sum();
                assert!((y[r] as f64 - dot / (n as f64).sqrt()).abs() < 1e-4, "n {n} row {r}");
            }
            fwht(&mut y);
            assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-4), "n {n}: not its own inverse");
        }
    }

    #[test]
    fn foldable_names() {
        assert!(foldable("output.weight"));
        assert!(foldable("blk.12.ssm_out.weight"));
        assert!(foldable("blk.3.attn_qkv.weight"));
        assert!(!foldable("blk.3.ssm_alpha.weight"));
        assert!(!foldable("token_embd.weight"));
        assert!(!foldable("blk.x.ffn_up.weight"));
    }
}
