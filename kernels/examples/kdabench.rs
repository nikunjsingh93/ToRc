// Dev harness: times the two KDA shapes on this host, portable vs whatever the ISA dispatch picks.
// Not part of the shipped surface: a binary under examples/, so nothing here links into the library.
//
//     cargo run --release --example kdabench
//
// The decode row step is the one that decides decode speed; the chunked form is what prefill
// pays per token. Both are given the same dimensions as the KDA layers here: 4 heads, each with
// 64 key and value channels, and the per-channel gate arrays that the layer feeds them.

const DIM: usize = 64;
const HEADS: usize = 4;
const STEPS: usize = 20_000;

fn main() {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s >> 40) as f32 / (1u64 << 24) as f32;
        u * 2.0 - 1.0
    };
    let alpha: Vec<f32> = (0..DIM).map(|_| 0.990 + 0.008 * next()).collect();
    let beta = 1e-4f32; // below the delta-rule stability bound (1 - alpha) / sqrt(dim)
    let q_scale = 1.0f32;

    // A decode row of f16 state, kept in a realistic range rather than uniform noise: values
    // that a running product has already decayed.
    // Half-float bit patterns only, exponents 8..23: every row entry is a finite ordinary f16,
    // which is the range a decayed running product actually lives in.
    let mut state: Vec<u16> = vec![0u16; HEADS * DIM];
    for (i, x) in state.iter_mut().enumerate() {
        *x = (((8 + (i % 14)) as u16) << 10) | ((i as u16 & 1) << 15) | (((i % 7) as u16) * 37);
    }
    let k: Vec<f32> = (0..DIM).map(|_| next()).collect();
    let q: Vec<f32> = (0..DIM).map(|_| next()).collect();
    let v: Vec<f32> = (0..HEADS).map(|_| next()).collect();

    let mut ref_state = state.clone();
    let mut ref_out = vec![0.0f32; HEADS];
    let t0 = std::time::Instant::now();
    for _ in 0..STEPS {
        kernels::delta_rule_h_kda_portable(&mut ref_state, &q, &k, &v, &alpha, beta, q_scale, &mut ref_out, DIM);
    }
    let seq = t0.elapsed();

    let mut got_state = state.clone();
    let mut got_out = vec![0.0f32; HEADS];
    let t1 = std::time::Instant::now();
    for _ in 0..STEPS {
        kernels::delta_rule_h_kda(&mut got_state, &q, &k, &v, &alpha, beta, q_scale, &mut got_out, DIM);
    }
    let fast = t1.elapsed();

    // The dispatch must agree with the reference to the bit, not just to a tolerance: the state
    // row feeds the next token, and any drift is a different run.
    let exact =
        got_state == ref_state && got_out.iter().zip(ref_out.iter()).all(|(a, b)| a == b || (a.is_nan() && b.is_nan()));
    assert!(ref_out.iter().all(|x| x.is_finite()), "harness saturated: pick a decay regime that stays finite");
    if !exact {
        let ns = got_state.iter().zip(ref_state.iter()).filter(|(a, b)| a != b).count();
        let no = got_out.iter().zip(ref_out.iter()).filter(|(a, b)| a != b).count();
        println!(
            "first row got={:?} ref={:?}\nstate diffs {}/{}  out diffs {}  got_out={:?} ref_out={:?}",
            &got_state[..4],
            &ref_state[..4],
            ns,
            state.len(),
            no,
            &got_out[..HEADS.min(4)],
            &ref_out[..HEADS.min(4)],
        );
    }
    println!(
        "row step 64 x4 heads: portable {:.2} ns, dispatched {:.2} ns, x{:.2}, bits {}",
        seq.as_nanos() as f64 / STEPS as f64,
        fast.as_nanos() as f64 / STEPS as f64,
        seq.as_secs_f64() / fast.as_secs_f64(),
        if exact { "exact" } else { "DIVERGED" }
    );
    assert!(exact, "the dispatch must reproduce the portable row step exactly");
}
