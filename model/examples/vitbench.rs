//! vitbench.rs - how fast the vision tower's products are, with no picture in sight.
//!
//! `Q8_0` weight rows against `Q8_K` vectors through `moe::apply_group_multi`, at the shapes one Qwen3 VL tower needs
//! (1152 wide, 4304 feed-forward, `cols` padded to whole 256-blocks) over a range of vector counts a call takes. The
//! tower's own time is the same calls plus norms, rope, gelu and the merger, so this says where its rate can and
//! cannot come from, and it lets a kernel change be judged without a 1.1 GB projector.
//!
//! `cargo run --release --example vitbench -- [threads] [reps]`

use kernels::{Q8, QK, ops as kops};
use std::time::Instant;

use model::moe::{Mat, apply_group_multi};

/// rows x cols of the tower, `cols` as the encoder pads it
const SHAPES: [(usize, usize); 4] = [(3456, 1280), (1152, 1280), (4304, 1280), (1152, 4352)];
const NVS: [usize; 5] = [16, 64, 256, 512, 1024];

/// A weight tensor the kernels will accept: bytes that look like `Q8_0` rows, deterministic, never all zero so no
/// scale path is skipped by accident.
fn weights(rows: usize, pc: usize) -> Vec<u8> {
    let row_bytes = pc / 32 * 34; // one f16 scale and 32 weights a block
    let mut w = vec![0u8; rows * row_bytes];
    for (i, b) in w.iter_mut().enumerate() {
        *b = (i as u64).wrapping_mul(37).wrapping_add(11) as u8;
    }
    w
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let nt: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(8);
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(6);
    if nt > 0 && model::pool::init(nt).threads == 0 {
        panic!("the pool did not start");
    }
    println!("threads {nt}, {reps} calls per line");
    println!("{:>6} {:>6} {:>6} {:>10} {:>12}", "rows", "cols", "nv", "ms/call", "GMAC/s");
    for &(rows, pc) in SHAPES.iter() {
        let nb = pc / QK;
        let w = weights(rows, pc);
        // activations: nv rows of pc f32, quantised the way the encoder quantises them
        let src: Vec<f32> = (0..pc).map(|i| ((i as f64 * 0.37).sin() * 1.7) as f32).collect();
        for &nv in NVS.iter() {
            let mut q = Q8::new(nv * nb);
            {
                let mut qvm = q.view_mut();
                for v in 0..nv {
                    let mut blk = qvm.sub(v * nb..(v + 1) * nb);
                    kops::q8k_quantize(&src, blk.sub(0..nb));
                }
            }
            let mut dst = vec![0.0f32; nv * rows];
            let mat = Mat { ty: 8, rows, cols: pc, data: &w };
            let qv = q.view();
            let t0 = Instant::now();
            for _ in 0..reps {
                apply_group_multi(&mut [(mat, dst.as_mut_slice())], qv.sub(0..nv * nb), nv);
            }
            let secs = t0.elapsed().as_secs_f64();
            let gmac = rows as f64 * pc as f64 * nv as f64 * reps as f64 / 1e9;
            println!("{rows:>6} {pc:>6} {nv:>6} {:>10.2} {:>12.1}", secs / reps as f64 * 1e3, gmac / secs);
        }
    }
}
