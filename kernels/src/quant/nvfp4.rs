//! nvfp4.rs - NVFP4 (as ggml stores it): 64 weights a block, four UE4M3 scale bytes (one per run of 16) and 32 bytes
//! of 4-bit E2M1 values. In run s, byte 8 s + j holds weight j in its low nibble and weight j + 8 in its high one.
//! Inkling 2 ships its experts this way, with a per-expert f32 scale on top (applied by the model, not here).
//!
//! The E2M1 values are MXFP4's (crate::MXFP4_LEVELS: twice their size, as small integers), and the scales are halved
//! to match, as ggml's ggml_ue4m3_to_fp32 does, so a run multiplies against Q8 activations as integer dot products of
//! the levels, then one scale per run.

/// A block's size in bytes: the four scales, then 32 bytes of nibbles.
pub const NVFP4_BLOCK: usize = 36;

/// A UE4M3 scale byte as f32, halved (ggml's ggml_ue4m3_to_fp32): 4 exponent bits (bias 7) and 3 mantissa bits, the
/// sign bit ignored, 0 and 0x7f decoded as zero. Exact for every byte.
pub const fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let (e, m) = (((x >> 3) & 15) as u32, (x & 7) as u32);
    if e == 0 {
        // a subnormal: m x 2^-9, halved
        m as f32 / 1024.0
    } else {
        // (1 + m / 8) x 2^(e - 7), halved: the exponent field is e - 8 + 127
        f32::from_bits(((e + 119) << 23) | (m << 20))
    }
}

/// Every UE4M3 byte's halved value.
pub static UE4M3_HALF: [f32; 256] = {
    let mut t = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = ue4m3_half(i as u8);
        i += 1;
    }
    t
};

/// Rows of NVFP4 against nv vectors, portably (the CPUs without a vector kernel for it): for each run of 16, the
/// integer dot of its levels with the activations, times the run's halved scale and the activations' group scale,
/// summed in order. y[v * y_stride + r] for v < nv and r < rows.
pub fn nvfp4_matmul_scalar(
    w: &[u8],
    row_bytes: usize,
    rows: usize,
    x: &[crate::Groups32],
    nv: usize,
    y: &mut [f32],
    y_stride: usize,
) {
    let nb = x.len() / nv.max(1);
    assert!(nv >= 1 && x.len() == nv * nb && row_bytes >= nb * 4 * NVFP4_BLOCK && w.len() >= rows * row_bytes);
    for r in 0..rows {
        let wr = &w[r * row_bytes..];
        for v in 0..nv {
            let mut acc = 0f32;
            for b in 0..nb {
                let g = &x[v * nb + b];
                for k in 0..4 {
                    let blk = &wr[(b * 4 + k) * NVFP4_BLOCK..(b * 4 + k + 1) * NVFP4_BLOCK];
                    for s in 0..4 {
                        let q = &g.qs[64 * k + 16 * s..64 * k + 16 * s + 16];
                        let mut d = 0i32;
                        for j in 0..8 {
                            let byte = blk[4 + 8 * s + j];
                            d += crate::MXFP4_LEVELS[(byte & 15) as usize] as i32 * q[j] as i32;
                            d += crate::MXFP4_LEVELS[(byte >> 4) as usize] as i32 * q[j + 8] as i32;
                        }
                        let dx = g.d[(64 * k + 16 * s) / 32];
                        acc = (UE4M3_HALF[blk[s] as usize] * dx).mul_add(d as f32, acc);
                    }
                }
            }
            y[v * y_stride + r] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table against ggml's ggml_ue4m3_to_fp32 as written there (ldexpf on the decoded fields), for every byte.
    #[test]
    fn ue4m3_matches_ggml() {
        for x in 0..=255u8 {
            let want = if x == 0 || x == 0x7f {
                0.0f32
            } else {
                let (e, m) = (((x >> 3) & 15) as i32, (x & 7) as i32);
                let raw = if e == 0 { m as f32 * 2f32.powi(-9) } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e - 7) };
                raw * 0.5
            };
            assert_eq!(UE4M3_HALF[x as usize].to_bits(), want.to_bits(), "byte {x:#x}");
        }
    }
}
