//! attnbench [threads] [reps]: the vision tower's attention kernels on their own, at the tower's own width, with
//! synthetic qkv rows. Half the tower's time at 1024 picture tokens is attention, and the value pass inside it cost
//! several times the score pass, which the score kernel's own rate said should not be true. This settles that without
//! rebuilding the tower per try: the block shape (`QB` queries, `KB` keys) is fixed as `encoder.rs` fixes it and only
//! the value sweep's register plan is swept — how many value components ride in registers at a time (`tc`) and how
//! many query lanes a step covers (`vl`). Both group outputs that are independent of one another, which is why
//! changing them cannot move a bit. Rates are single-thread: the bench calls the kernels in line, without the pool.

#[cfg(target_arch = "x86_64")]
mod bench {
    #![allow(unsafe_op_in_unsafe_fn)] // whole-kernel bodies are one unsafe contract; calls read bare
    use std::arch::x86_64::*;
    use std::time::Instant;

    pub const QB: usize = 128;
    pub const KB: usize = 4;
    /// The tower's width, its head count and its head dimension: 1152 over 16 heads.
    pub const N: usize = 1152;
    pub const NH: usize = 16;
    pub const D: usize = N / NH;

    /// One key block of scores: `KB` rows of `QB` of them, the plan the tower uses.
    #[target_feature(enable = "avx,fma")]
    unsafe fn score_tile(qt: &[f32], kb: &[f32], rows: &mut [f32], d: usize, scale: f32) {
        let (qp, kp, rp) = (qt.as_ptr(), kb.as_ptr(), rows.as_mut_ptr());
        let vs = _mm256_set1_ps(scale);
        for t0 in (0..QB).step_by(8) {
            let mut a = [_mm256_setzero_ps(); KB];
            for i in 0..d {
                let q = _mm256_loadu_ps(qp.add(i * QB + t0));
                for k in 0..KB {
                    a[k] = _mm256_fmadd_ps(q, _mm256_set1_ps(*kp.add(k * d + i)), a[k]);
                }
            }
            for k in 0..KB {
                _mm256_storeu_ps(rp.add(k * QB + t0), _mm256_mul_ps(a[k], vs));
            }
        }
    }

    /// The same key block with the key elements component-major, so the ones a component needs come in one vector load
    /// and the broadcasts move from the load ports to the shuffle unit. Tried, not adopted: it does not pay here.
    #[target_feature(enable = "avx,fma")]
    unsafe fn score_soa(qt: &[f32], kbt: &[f32], rows: &mut [f32], d: usize, scale: f32) {
        let (qp, kp, rp) = (qt.as_ptr(), kbt.as_ptr(), rows.as_mut_ptr());
        let vs = _mm256_set1_ps(scale);
        for t0 in (0..QB).step_by(8) {
            let mut a = [_mm256_setzero_ps(); 8];
            for i in 0..d {
                let q = _mm256_loadu_ps(qp.add(i * QB + t0));
                let kv = _mm256_loadu_ps(kp.add(i * 8));
                for k in 0..8 {
                    let b = _mm256_permutevar8x32_ps(kv, _mm256_set1_epi32(k as i32));
                    a[k] = _mm256_fmadd_ps(q, b, a[k]);
                }
            }
            for k in 0..8 {
                _mm256_storeu_ps(rp.add(k * QB + t0), _mm256_mul_ps(a[k], vs));
            }
        }
    }

    /// The score tile over runs of `VL` lanes: `KB` keys by `VL / 8` lane vectors of accumulators, which trades the
    /// query load and the key broadcast against each other.
    macro_rules! scorev {
        ($name:ident, $vl:literal) => {
            #[target_feature(enable = "avx,fma")]
            unsafe fn $name(qt: &[f32], kb: &[f32], rows: &mut [f32], d: usize, scale: f32) {
                let (qp, kp, rp) = (qt.as_ptr(), kb.as_ptr(), rows.as_mut_ptr());
                let vs = _mm256_set1_ps(scale);
                for t0 in (0..QB).step_by($vl) {
                    let mut a = [[_mm256_setzero_ps(); $vl / 8]; KB];
                    for i in 0..d {
                        for u in 0..$vl / 8 {
                            let q = _mm256_loadu_ps(qp.add(i * QB + t0 + u * 8));
                            for k in 0..KB {
                                a[k][u] = _mm256_fmadd_ps(q, _mm256_set1_ps(*kp.add(k * d + i)), a[k][u]);
                            }
                        }
                    }
                    for k in 0..KB {
                        for u in 0..$vl / 8 {
                            _mm256_storeu_ps(rp.add(k * QB + t0 + u * 8), _mm256_mul_ps(a[k][u], vs));
                        }
                    }
                }
            }
        };
    }
    scorev!(sv_vl16, 16);
    scorev!(sv_vl32, 32);

    /// The value sweep: `tc` components and `vl` query lanes at a time, the value element broadcast from memory.
    macro_rules! valueg {
        ($name:ident, $tc:literal, $vl:literal) => {
            #[target_feature(enable = "avx,fma")]
            unsafe fn $name(qkv: &[f32], sc: &[f32], acc: &mut [f32], o: usize, n: usize, d: usize, ntok: usize) {
                let (vp0, sp, ap) = (qkv.as_ptr(), sc.as_ptr(), acc.as_mut_ptr());
                for t0 in (0..QB).step_by($vl) {
                    let mut i0 = 0;
                    while i0 + $tc <= d {
                        let mut a = [[_mm256_setzero_ps(); $vl / 8]; $tc];
                        for s in 0..ntok {
                            let ps = sp.add(s * QB + t0);
                            let vp = vp0.add(s * 3 * n + 2 * n + o + i0);
                            for j in 0..$tc {
                                let b = _mm256_set1_ps(*vp.add(j));
                                for u in 0..$vl / 8 {
                                    a[j][u] = _mm256_fmadd_ps(_mm256_loadu_ps(ps.add(u * 8)), b, a[j][u]);
                                }
                            }
                        }
                        for j in 0..$tc {
                            for u in 0..$vl / 8 {
                                _mm256_storeu_ps(ap.add((i0 + j) * QB + t0 + u * 8), a[j][u]);
                            }
                        }
                        i0 += $tc;
                    }
                }
            }
        };
    }

    /// The same sweep with the `tc` components read as one vector and broadcast out of it, which takes the load ports
    /// out of the critical path and hands the work to the shuffles.
    macro_rules! valuebc {
        ($name:ident, $tc:literal, $vl:literal) => {
            #[target_feature(enable = "avx,fma")]
            unsafe fn $name(qkv: &[f32], sc: &[f32], acc: &mut [f32], o: usize, n: usize, d: usize, ntok: usize) {
                let (vp0, sp, ap) = (qkv.as_ptr(), sc.as_ptr(), acc.as_mut_ptr());
                for t0 in (0..QB).step_by($vl) {
                    let mut i0 = 0;
                    while i0 + $tc <= d {
                        let mut a = [[_mm256_setzero_ps(); $vl / 8]; $tc];
                        for s in 0..ntok {
                            let ps = sp.add(s * QB + t0);
                            let v = _mm256_loadu_ps(vp0.add(s * 3 * n + 2 * n + o + i0));
                            for j in 0..$tc {
                                let b = _mm256_permutevar8x32_ps(v, _mm256_set1_epi32(j as i32));
                                for u in 0..$vl / 8 {
                                    a[j][u] = _mm256_fmadd_ps(_mm256_loadu_ps(ps.add(u * 8)), b, a[j][u]);
                                }
                            }
                        }
                        for j in 0..$tc {
                            for u in 0..$vl / 8 {
                                _mm256_storeu_ps(ap.add((i0 + j) * QB + t0 + u * 8), a[j][u]);
                            }
                        }
                        i0 += $tc;
                    }
                }
            }
        };
    }

    /// The same sweep with the keys cut into runs of `KC`: a run of probability rows is small enough to stay in the
    /// core's own cache while every tile of components and lanes goes over it, and the accumulators are folded into
    /// `acc` once per run instead of being streamed from it per key.
    macro_rules! valuekc {
        ($name:ident, $tc:literal, $vl:literal, $kc:literal) => {
            #[target_feature(enable = "avx,fma")]
            unsafe fn $name(qkv: &[f32], sc: &[f32], acc: &mut [f32], o: usize, n: usize, d: usize, ntok: usize) {
                let (vp0, sp, ap) = (qkv.as_ptr(), sc.as_ptr(), acc.as_mut_ptr());
                for s0 in (0..ntok).step_by($kc) {
                    let kn = $kc.min(ntok - s0);
                    for t0 in (0..QB).step_by($vl) {
                        let mut i0 = 0;
                        while i0 + $tc <= d {
                            let mut a = [[_mm256_setzero_ps(); $vl / 8]; $tc];
                            for s in 0..kn {
                                let ps = sp.add((s0 + s) * QB + t0);
                                let vp = vp0.add((s0 + s) * 3 * n + 2 * n + o + i0);
                                for j in 0..$tc {
                                    let bb = _mm256_set1_ps(*vp.add(j));
                                    for u in 0..$vl / 8 {
                                        a[j][u] = _mm256_fmadd_ps(_mm256_loadu_ps(ps.add(u * 8)), bb, a[j][u]);
                                    }
                                }
                            }
                            for j in 0..$tc {
                                for u in 0..$vl / 8 {
                                    let p = ap.add((i0 + j) * QB + t0 + u * 8);
                                    _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), a[j][u]));
                                }
                            }
                            i0 += $tc;
                        }
                    }
                }
            }
        };
    }

    // every shape here divides both 72, the head dimension, and 128, `QB`, which is what the sweeps assume
    valueg!(vg_tc2_vl8, 2, 8);
    valueg!(vg_tc8_vl8, 8, 8);
    valueg!(vg_tc12_vl8, 12, 8);
    valueg!(vg_tc6_vl16, 6, 16);
    valueg!(vg_tc3_vl32, 3, 32);
    valuebc!(vbc_tc6_vl16, 6, 16);
    valuekc!(vk_tc6_vl16_kc256, 6, 16, 256);
    valuekc!(vk_tc6_vl16_kc512, 6, 16, 512);
    valuekc!(vk_tc6_vl16_kc1024, 6, 16, 1024);
    valuekc!(vk_tc12_vl8_kc512, 12, 8, 512);
    valuekc!(vk_tc6_vl16_kc64, 6, 16, 64);
    valuekc!(vk_tc6_vl16_kc128, 6, 16, 128);
    valuekc!(vk_tc4_vl16_kc128, 4, 16, 128);
    valuekc!(vk_tc6_vl8_kc128, 6, 8, 128);
    valuekc!(vk_tc12_vl8_kc128, 12, 8, 128);
    valuekc!(vk_tc6_vl16_kc32, 6, 16, 32);
    valuekc!(vk_tc6_vl16_kc48, 6, 16, 48);
    valuekc!(vk_tc6_vl16_kc96, 6, 16, 96);
    valuekc!(vk_tc9_vl16_kc64, 9, 16, 64);
    valuekc!(vk_tc4_vl32_kc64, 4, 32, 64);

    /// The kernels against the same arithmetic done a scalar at a time, on the same inputs: the fused path may round
    /// differently from the portable one, and this says by how much, which is what the tower's embedding drift has to
    /// be measured against.
    pub fn check() {
        let d = D;
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut qt = vec![0.0f32; d * QB];
        let mut kb = vec![0.0f32; KB * d];
        let mut seed = 0x9e3779b9u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 8388608.0) - 1.0
        };
        for x in qt.iter_mut() {
            *x = next();
        }
        for x in kb.iter_mut() {
            *x = next();
        }
        let mut got = vec![0.0f32; KB * QB];
        let mut want = vec![0.0f32; KB * QB];
        unsafe { score_tile(&qt, &kb, &mut got, d, scale) };
        for k in 0..KB {
            for t in 0..QB {
                let mut s = 0.0f32;
                for i in 0..d {
                    s += qt[i * QB + t] * kb[k * d + i];
                }
                want[k * QB + t] = s * scale;
            }
        }
        let (mut worst, mut worst_rel, mut sum_abs) = (0.0f32, 0.0f32, 0.0f32);
        for (g, w) in got.iter().zip(want.iter()) {
            worst = worst.max((g - w).abs());
            if w.abs() > 1e-3 {
                worst_rel = worst_rel.max((g - w).abs() / w.abs());
            }
            sum_abs += (g - w).abs();
        }
        println!(
            "check score: max abs {worst:.3e}, max rel {worst_rel:.3e}, mean abs {:.3e}",
            sum_abs / got.len() as f32
        );

        // the value sweep against the same sum taken a key at a time
        let ntok = 512;
        let n = N;
        let mut qkv = vec![0.0f32; 3 * n * ntok];
        for x in qkv.iter_mut() {
            *x = next();
        }
        let mut sc = vec![0.0f32; (ntok + KB) * QB];
        for x in sc.iter_mut() {
            *x = next().abs() * 0.02;
        }
        let o = 3 * d;
        let mut gacc = vec![0.0f32; d * QB];
        let mut wacc = vec![0.0f32; d * QB];
        unsafe { vg_tc6_vl16(&qkv, &sc, &mut gacc, o, n, d, ntok) };
        for i in 0..d {
            for t in 0..QB {
                let mut s = 0.0f32;
                for k in 0..ntok {
                    s += sc[k * QB + t] * qkv[k * 3 * n + 2 * n + o + i];
                }
                wacc[i * QB + t] = s;
            }
        }
        let (mut worst, mut worst_rel) = (0.0f32, 0.0f32);
        for (g, w) in gacc.iter().zip(wacc.iter()) {
            worst = worst.max((g - w).abs());
            if w.abs() > 1e-3 {
                worst_rel = worst_rel.max((g - w).abs() / w.abs());
            }
        }
        println!("check value: max abs {worst:.3e}, max rel {worst_rel:.3e}");
    }

    pub fn run(reps: usize) {
        println!("attnbench: reps {}, head dim {}, QB {}, KB {} (single thread rates)", reps, D, QB, KB);
        let mut sink = 0.0f32;
        for ntok in [1024usize, 4096] {
            // one picture's worth of qkv, in the range a tower actually sees
            let mut qkv = vec![0.0f32; 3 * N * ntok];
            let mut seed = 0x12345678u32;
            for x in qkv.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = ((seed >> 8) as f32 / 8388608.0) - 1.0;
            }
            let scale = 1.0 / (D as f32).sqrt();
            let nqb = ntok.div_ceil(QB);
            let mut qt = vec![0.0f32; D * QB];
            let mut kb = vec![0.0f32; KB * D];
            let mut kbt = vec![0.0f32; 8 * D];
            let mut rows = vec![0.0f32; 8 * QB];
            let mut sc = vec![0.0f32; (ntok + KB) * QB];
            let mut acc = vec![0.0f32; D * QB];
            let gmac = NH as f64 * ntok as f64 * ntok as f64 * D as f64 / 1e9;

            // the block's queries laid out a component a row, as the tower lays them out
            for hd in 0..NH {
                let o = hd * D;
                for qb_i in 0..nqb {
                    let tb = qb_i * QB;
                    for t in 0..QB.min(ntok - tb) {
                        let src = &qkv[(tb + t) * 3 * N + o..(tb + t) * 3 * N + o + D];
                        for i in 0..D {
                            qt[i * QB + t] = src[i];
                        }
                    }
                }
            }
            let t0 = Instant::now();
            for _ in 0..reps {
                for hd in 0..NH {
                    let o = hd * D;
                    for _ in 0..nqb {
                        for s0 in (0..ntok).step_by(KB) {
                            for k in 0..KB {
                                let a = (s0 + k) * 3 * N + N + o;
                                kb[k * D..k * D + D].copy_from_slice(&qkv[a..a + D]);
                            }
                            unsafe { score_tile(&qt, &kb, &mut rows[..KB * QB], D, scale) };
                        }
                    }
                }
            }
            let secs = t0.elapsed().as_secs_f64() / reps as f64;
            sink += rows[0] + rows[KB * QB - 1];
            println!("  ntok {ntok:>5} score kb4      {:>8.3} s {:>8.1} GMAC/s", secs, gmac / secs);

            for (name, f) in
                [("score vl16", sv_vl16 as unsafe fn(&[f32], &[f32], &mut [f32], usize, f32)), ("score vl32", sv_vl32)]
            {
                let tx = Instant::now();
                for _ in 0..reps {
                    for hd in 0..NH {
                        let o = hd * D;
                        for _ in 0..nqb {
                            for s0 in (0..ntok).step_by(KB) {
                                for k in 0..KB {
                                    let a = (s0 + k) * 3 * N + N + o;
                                    kb[k * D..k * D + D].copy_from_slice(&qkv[a..a + D]);
                                }
                                unsafe { f(&qt, &kb, &mut rows[..KB * QB], D, scale) };
                            }
                        }
                    }
                }
                let secs = tx.elapsed().as_secs_f64() / reps as f64;
                sink += rows[0];
                println!("  ntok {ntok:>5} {name:<15} {:>8.3} s {:>8.1} GMAC/s", secs, gmac / secs);
            }
            let t1 = Instant::now();
            for _ in 0..reps {
                for hd in 0..NH {
                    let o = hd * D;
                    for _ in 0..nqb {
                        for s0 in (0..ntok).step_by(8) {
                            for k in 0..8 {
                                let a = (s0 + k) * 3 * N + N + o;
                                for i in 0..D {
                                    kbt[i * 8 + k] = qkv[a + i];
                                }
                            }
                            unsafe { score_soa(&qt, &kbt, &mut rows, D, scale) };
                        }
                    }
                }
            }
            let secs = t1.elapsed().as_secs_f64() / reps as f64;
            sink += rows[0] + rows[8 * QB - 1];
            println!("  ntok {ntok:>5} score kb8 soa  {:>8.3} s {:>8.1} GMAC/s", secs, gmac / secs);

            // probability rows for the value legs: a softmax-shaped spread rather than raw dots
            for s in 0..ntok {
                for t in 0..QB {
                    let e = ((s * 31 + t * 7) % 97) as f32;
                    sc[s * QB + t] = 0.02 * (0.05 * e).exp() + 1e-5 * e;
                }
            }
            type Vfn = unsafe fn(&[f32], &[f32], &mut [f32], usize, usize, usize, usize);
            for (name, f) in [
                ("value g tc2 vl8", vg_tc2_vl8 as Vfn),
                ("value g tc8 vl8", vg_tc8_vl8),
                ("value g tc12 vl8", vg_tc12_vl8),
                ("value g tc6 vl16", vg_tc6_vl16),
                ("value g tc3 vl32", vg_tc3_vl32),
                ("value b tc6 vl16", vbc_tc6_vl16),
                ("value kc512 tc6", vk_tc6_vl16_kc512),
                ("value kc256 tc6", vk_tc6_vl16_kc256),
                ("value kc1k tc6", vk_tc6_vl16_kc1024),
                ("value kc512 tc12", vk_tc12_vl8_kc512),
                ("value kc64  tc6", vk_tc6_vl16_kc64),
                ("value kc128 tc6", vk_tc6_vl16_kc128),
                ("value kc128 tc4", vk_tc4_vl16_kc128),
                ("value kc128 tc6v8", vk_tc6_vl8_kc128),
                ("value kc128 tc12", vk_tc12_vl8_kc128),
                ("value kc32  tc6", vk_tc6_vl16_kc32),
                ("value kc48  tc6", vk_tc6_vl16_kc48),
                ("value kc96  tc6", vk_tc6_vl16_kc96),
                ("value kc64  tc9", vk_tc9_vl16_kc64),
                ("value kc64  tc4v32", vk_tc4_vl32_kc64),
            ] {
                let t2 = Instant::now();
                for _ in 0..reps {
                    for hd in 0..NH {
                        let o = hd * D;
                        for _ in 0..nqb {
                            unsafe { f(&qkv, &sc, &mut acc, o, N, D, ntok) };
                        }
                    }
                }
                let secs = t2.elapsed().as_secs_f64() / reps as f64;
                sink += acc[0] + acc[D * QB - 1];
                println!("  ntok {ntok:>5} {name:<15} {:>8.3} s {:>8.1} GMAC/s", secs, gmac / secs);
            }
        }
        println!("attnbench done, sink {sink:e}");
    }
}

#[cfg(target_arch = "x86_64")]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let reps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    model::pool::init(a.get(1).and_then(|s| s.parse().ok()).unwrap_or(8));
    bench::check();
    bench::run(reps);
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("attnbench: the kernels it sweeps are written for x86-64; on this target the tower is timed end to end");
}
