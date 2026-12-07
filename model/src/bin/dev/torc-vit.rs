//! torc-vit <mmproj> [pattern] [n] [threads]: runs a vision projector on its own, with no language model.
//!
//! `pattern` is a synthetic picture (`gray`, `white`, `black`, `cb`, `red`, `rainbow`), built the same way the
//! reference implementation's own debug tool builds it, at `n` pixels a side; or `--image <file>` reads a JPEG or a
//! PNG. It prints the sizes the file states, one line per stage of the tower (its name, how many rows, the sum of all
//! its values), and with `--out <file>` writes the merger's rows as little-endian f32.
//!
//! The stage sums are what a comparison against another implementation is made of: the reference prints a sum after
//! every node of its graph, and the stages below are those nodes in the same order. `--out` is for a row-by-row
//! comparison of the final embeddings.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: torc-vit <mmproj.gguf> [pattern=gray] [n=64] [threads] [--image <file>] [--out <file>]");
        eprintln!("       pattern: gray white black cb red green blue rainbow");
        std::process::exit(2);
    }
    let mut pos: Vec<String> = Vec::new();
    let mut image = String::new();
    let mut out = String::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--image" => {
                image = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--out" => {
                out = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            a => {
                pos.push(a.to_string());
                i += 1;
            }
        }
    }
    let pattern = pos.get(1).map(|s| s.as_str()).unwrap_or("gray").to_string();
    let n: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let nt: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    if nt > 0 && model::pool::init(nt).threads == 0 {
        eprintln!("torc-vit: the pool did not start");
        std::process::exit(1);
    }

    let t0 = std::time::Instant::now();
    let mp = match model::vision::Mmproj::load(&pos[0]) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("torc-vit: {e}");
            std::process::exit(1);
        }
    };
    let hp = mp.tower.hp.clone();
    println!(
        "tower: {} layers, {n_embd} features, {n_head} heads, ff {n_ff}, patch {patch}, merge {merge}, \
         language width {proj}, gelu {}",
        hp.n_layer,
        if hp.gelu_erf { "exact" } else { "tanh" },
        n_embd = hp.n_embd,
        n_head = hp.n_head,
        n_ff = hp.n_ff,
        patch = hp.patch,
        merge = hp.merge,
        proj = hp.proj
    );
    println!("loaded in {:.1} s", t0.elapsed().as_secs_f64());

    // the picture: synthetic (the same numbers the reference tool feeds its tower), or a file
    let (w, h, px) = if image.is_empty() {
        let s = n * n * 3;
        let mut planar = vec![0.0f32; s];
        let at = |x: usize, y: usize| y * n + x;
        for y in 0..n {
            for x in 0..n {
                let (r, g, b) = match pattern.as_str() {
                    "white" => (1.0, 1.0, 1.0),
                    "black" => (0.0, 0.0, 0.0),
                    "gray" => (0.5, 0.5, 0.5),
                    "cb" => {
                        let v = if (x + y) % 2 == 0 { 1.0 } else { 0.0 };
                        (v, v, v)
                    }
                    "red" => (1.0, 0.0, 0.0),
                    "green" => (0.0, 1.0, 0.0),
                    "blue" => (0.0, 0.0, 1.0),
                    "rainbow" => rainbow(x, y, n),
                    other => {
                        eprintln!("torc-vit: unknown pattern {other}");
                        std::process::exit(2);
                    }
                };
                planar[at(x, y)] = r;
                planar[s / 3 + at(x, y)] = g;
                planar[2 * s / 3 + at(x, y)] = b;
            }
        }
        println!("input: {n} x {n} {pattern}, sum = {:.4}", planar.iter().map(|&v| v as f64).sum::<f64>());
        (n, n, planar)
    } else {
        let bytes = match std::fs::read(&image) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("torc-vit: cannot read {image}: {e}");
                std::process::exit(1);
            }
        };
        let img = match model::vision::decode(&bytes) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("torc-vit: {image}: {e}");
                std::process::exit(1);
            }
        };
        let (dw, dh) = (img.w, img.h);
        let (tw, th) = model::vision::encoder::fit(&hp, dw, dh);
        let img = img.resize(tw, th, model::vision::Resize::Bicubic);
        let mut planar = vec![0.0f32; 3 * tw * th];
        img.normalize_into(hp.mean, hp.std, &mut planar);
        println!("picture: {dw} x {dh} -> {tw} x {th} ({} tokens)", tw * th / (hp.patch * hp.merge).pow(2));
        (tw, th, planar)
    };

    let probe = pos.iter().any(|a| a == "--probe");
    if probe {
        let nt = model::pool::get().threads;
        for ntask in [16usize, 16] {
            let t0 = std::time::Instant::now();
            model::pool::par_for(ntask, &|_| {
                let mut s = 0.0f64;
                for k in 1..30_000_000u64 {
                    s += k as f64 * 1e-9;
                }
                std::hint::black_box(s);
            });
            println!("pool check: {nt} threads, {ntask} spins in {:.3} s", t0.elapsed().as_secs_f64());
        }
    }
    let mut naive_out: Vec<f32> = Vec::new();
    if probe {
        // the first two rows of the convolution as the kernels see them, and the first patches' pixels
        for row in 0..2 {
            let o = row * (mp.tower.conv.cols / 32) * 34;
            for blk in 0..2 {
                let b = &mp.tower.conv.bytes[o + blk * 34..o + blk * 34 + 34];
                let s = kernels::f16_to_f32(b[0] as u16 | ((b[1] as u16) << 8));
                let v: Vec<String> = b[2..10].iter().map(|&q| format!("{:.5}", s * (q as i8) as f32)).collect();
                println!("conv row {row} block {blk} scale {s:.6}: {}", v.join(", "));
            }
        }
        let (tx, ty) = model::vision::encoder::patch_order(w / hp.patch, h / hp.patch, hp.merge);
        let tk: Vec<String> = tx.iter().zip(ty.iter()).take(8).map(|(a, b)| format!("({a},{b})")).collect();
        println!("tokens: {}", tk.join(" "));
        // the same convolution in plain f32, straight from the file: what the Q8 product has to reproduce
        let mm = format::gguf::Gguf::open(&pos[0]).unwrap();
        let part = std::fs::read(&mm.files[0]).unwrap();
        let rd = |name: &str| -> Vec<f32> {
            let t = mm.tensors.iter().find(|t| t.name == name).expect("tensor");
            let n: usize = t.dims[..t.n_dims as usize].iter().map(|&d| d as usize).product();
            let a = t.offset as usize;
            (0..n).map(|i| kernels::f16_to_f32(u16::from_le_bytes([part[a + i * 2], part[a + i * 2 + 1]]))).collect()
        };
        let w0 = rd("v.patch_embd.weight");
        let w1 = rd("v.patch_embd.weight.1");
        let (tx, ty) = model::vision::encoder::patch_order(w / hp.patch, h / hp.patch, hp.merge);
        let cp = 3 * hp.patch * hp.patch;
        let mut pv = vec![0.0f32; cp];
        let mut naive = 0.0f64;
        naive_out.clear();
        let mut allpix: Vec<f32> = Vec::new();
        for t in 0..tx.len() {
            let (x0, y0) = ((tx[t] as usize) * hp.patch, (ty[t] as usize) * hp.patch);
            let mut k = 0;
            for c in 0..3 {
                for i in 0..hp.patch {
                    let off = c * w * h + (y0 + i) * w + x0;
                    pv[k..k + hp.patch].copy_from_slice(&px[off..off + hp.patch]);
                    k += hp.patch;
                }
            }
            if t == 1 {
                println!("patch 1 pixels: {:?} .. {:?}", &pv[..4], &pv[cp - 4..cp]);
            }
            allpix.extend_from_slice(&pv);
            naive_out.resize(naive_out.len().max((t + 1) * hp.n_embd), 0.0);
            for o in 0..hp.n_embd {
                let mut s = 0.0f32;
                for j in 0..cp {
                    s += (w0[o * cp + j] + w1[o * cp + j]) * pv[j];
                }
                naive += s as f64;
                naive_out[t * hp.n_embd + o] = s;
            }
        }
        println!("naive f32 conv sum = {naive:.4}");
        // the same product through the engine's kernels, on the same bytes the tower holds
        let nb = cp / kernels::QK;
        let nv = tx.len();
        let mut q = kernels::Q8::new(nv * nb);
        for v in 0..nv {
            kernels::ops::q8k_quantize(&allpix[v * cp..(v + 1) * cp], q.sub_mut(v * nb..(v + 1) * nb));
        }
        let mut out = vec![0.0f32; nv * hp.n_embd];
        model::moe::apply_group_multi(&mut [(mp.tower.conv.mat(), &mut out[..])], q.view(), nv);
        let ss: Vec<String> = (0..nv)
            .map(|t| {
                let s: f64 = out[t * hp.n_embd..(t + 1) * hp.n_embd].iter().map(|&v| f64::from(v)).sum();
                format!("{s:.3}")
            })
            .collect();
        println!("kernels per-patch sums: {}", ss.join(" "));
        let ss: Vec<String> = (0..nv)
            .map(|t| {
                let s: f64 = naive_out[t * hp.n_embd..(t + 1) * hp.n_embd].iter().map(|&v| f64::from(v)).sum();
                format!("{s:.3}")
            })
            .collect();
        println!("f32     per-patch sums: {}", ss.join(" "));
    }
    let t1 = std::time::Instant::now();
    let mut last = std::time::Instant::now();
    let enc = match mp.tower.encode_watch(&px, w, h, &mut |name, rows| {
        let dt = last.elapsed().as_secs_f64();
        last = std::time::Instant::now();
        if probe {
            eprintln!("   {dt:6.3} s in the work before {name}");
        }
        // The stage values the reference dump shows: three rows at each end of a stage, three features at each end
        // of a row. A matching sum with the rows in the wrong order, or one row gone wrong, shows up here.
        if probe {
            let wide = |name: &str| -> Option<usize> {
                if name == "inp" || name == "post_ln" || name.ends_with(".res2") {
                    Some(hp.n_embd)
                } else if name == "mm0" {
                    Some(hp.n_embd * hp.merge * hp.merge)
                } else if name == "emb" {
                    Some(hp.proj)
                } else {
                    None
                }
            };
            if let Some(n) = wide(name) {
                let nr = rows.len() / n;
                let mut ts = vec![0, 1, 2];
                if nr > 3 {
                    ts.extend([nr - 3, nr - 2, nr - 1]);
                }
                for t in ts.into_iter().filter(|&t| t < nr) {
                    let a = &rows[t * n..(t + 1) * n];
                    println!(
                        "anchor {name} row {t}: {:.4} {:.4} {:.4} .. {:.4} {:.4} {:.4}",
                        a[0],
                        a[1],
                        a[2],
                        a[n - 3],
                        a[n - 2],
                        a[n - 1]
                    );
                }
            }
        }
        if name == "patch" && !naive_out.is_empty() {
            let mut worst = 0.0f32;
            let mut wi = 0usize;
            for (i, (&a, &b)) in naive_out.iter().zip(rows.iter()).enumerate() {
                if (a - b).abs() > worst {
                    worst = (a - b).abs();
                    wi = i;
                }
            }
            println!(
                "patch stage vs f32: max diff {worst:.5} at {wi} (f32 {:.5}, torc {:.5})",
                naive_out[wi], rows[wi]
            );
            for t in 0..4 {
                let (a, b) = (&naive_out[t * hp.n_embd..], &rows[t * hp.n_embd..]);
                let mut md = 0.0f32;
                let mut mi = 0usize;
                for (i, (&x, &y)) in a.iter().zip(b.iter()).take(hp.n_embd).enumerate() {
                    if (x - y).abs() > md {
                        md = (x - y).abs();
                        mi = i;
                    }
                }
                let sa: f64 = a.iter().map(|&v| f64::from(v)).sum();
                let sb: f64 = b.iter().map(|&v| f64::from(v)).sum();
                println!(
                    "patch {t}: sum f32 {sa:.4} torc {sb:.4} | max diff {md:.4} at {mi} (f32 {:.4}, torc {:.4})",
                    a[mi], b[mi]
                );
            }
        }
        let sum: f64 = rows.iter().map(|&v| f64::from(v)).sum();
        let rms = (rows.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / rows.len() as f64).sqrt();
        println!("{name:>16} = {} rows, sum = {sum:.6}, rms = {rms:.6}", rows.len() / hp.n_embd);
        // the reference's dump prints the first three and the last three values of every row: the same anchors here
        if name == "emb" {
            for (r, row) in rows.chunks(hp.proj).enumerate() {
                let a: Vec<String> =
                    row[..3].iter().chain(row.iter().skip(hp.proj - 3)).map(|v| format!("{v:.4}")).collect();
                println!("  row {r}: {}", a.join(", "));
            }
        }
    }) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("torc-vit: {e}");
            std::process::exit(1);
        }
    };
    let dt = t1.elapsed().as_secs_f64();
    // a tower with deepstack projectors hands over one plane per projector besides the merger's rows: the row count
    // is what a picture costs the language model in each of them
    let deep = if enc.deep.is_empty() {
        String::new()
    } else {
        format!(", {} deepstack plane(s) of {} rows", enc.deep.len(), enc.deep[0].len() / hp.proj)
    };
    println!(
        "done: {} tokens ({} x {} grid), {} features a token{deep}, {dt:.2} s, \
         {:.1} M token-features/s",
        enc.nx * enc.ny,
        enc.nx,
        enc.ny,
        hp.proj,
        (enc.nx * enc.ny * hp.proj) as f64 / dt / 1e6
    );
    if !out.is_empty() {
        let mut b = Vec::with_capacity(enc.emb.len() * 4);
        for &v in &enc.emb {
            b.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = std::fs::write(&out, &b) {
            eprintln!("torc-vit: cannot write {out}: {e}");
            std::process::exit(1);
        }
        println!("wrote {} rows of {} f32 to {out}", enc.nx * enc.ny, hp.proj);
    }
}

/// The reference tool's rainbow: a hue by the angle from the centre, a saturation by the distance from it.
fn rainbow(x: usize, y: usize, n: usize) -> (f32, f32, f32) {
    let (cx, cy) = (n as f32 / 2.0, n as f32 / 2.0);
    let (dx, dy) = (x as f32 - cx, y as f32 - cy);
    let max_dist = (cx * cx + cy * cy).sqrt();
    let mut hue = dy.atan2(dx) / (2.0 * std::f32::consts::PI);
    if hue < 0.0 {
        hue += 1.0;
    }
    let mut sat = (dx * dx + dy * dy).sqrt() / max_dist;
    if sat > 1.0 {
        sat = 1.0;
    }
    let h6 = hue * 6.0;
    let i6 = h6 as i32;
    let f = h6 - i6 as f32;
    let p = 1.0 - sat;
    let q = 1.0 - sat * f;
    let t = 1.0 - sat * (1.0 - f);
    match i6 % 6 {
        0 => (1.0, t, p),
        1 => (q, 1.0, p),
        2 => (p, 1.0, t),
        3 => (p, q, 1.0),
        4 => (t, p, 1.0),
        _ => (1.0, p, q),
    }
}
