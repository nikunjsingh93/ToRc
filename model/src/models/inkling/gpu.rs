//! gpu.rs - Inkling 2's attention for prompt blocks on a GPU (Vulkan, wgpu), with the `gpu` feature and
//! TORC_GPU_ATTN=1: the first tokens of a block go to the GPU (gpu_attn.wgsl: a workgroup per 4 tokens and KV head)
//! while the CPU does the rest (inkling.rs), and the GPU's share follows the two sides' measured speeds (TORC_GPU_SHARE
//! fixes it). TORC_GPU picks the adapter by a piece of its name (default: the integrated GPU). Only blocks of at least
//! 32 tokens come here; replies and draft checks stay on the CPU, whose path is unchanged. The GPU sums in another
//! order, so its rows agree with the CPU's to rounding, not to the bit.
//!
//! The GPU keeps a copy of each layer's keys and values in the CPU's layout (a window layer's ring as it is, a full
//! layer's rows grown as the context does), brought up to date before each block from the first position it has not
//! seen; a block that starts earlier (a rewind) marks everything from its start as unseen.

use super::inkling::Kv;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    m: u32,
    pos0: u32,
    cap: u32,
    ring: u32,
    window: u32,
    extent: u32,
    nh: u32,
    grp: u32,
    scale: f32,
    pad: [u32; 3],
}

/// A layer's copy: keys and values ([kv head][row][hd]), `rows` rows a head, and the positions below `seen` that match
/// the CPU's.
struct Layer {
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    rows: usize,
    seen: usize,
}

struct Gpu {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    pipe: wgpu::ComputePipeline,
    max_binding: u64,
    layers: HashMap<usize, Layer>,
    /// the bias tables, by the table's address
    tables: HashMap<usize, wgpu::Buffer>,
    /// the GPU's share of a block's tokens, and whether it was fixed
    share: f64,
    fixed: bool,
}

static GPU: OnceLock<Option<Mutex<Gpu>>> = OnceLock::new();

/// Nanoseconds spent submitting (uploads included), on the CPU's tokens and waiting for the GPU, and the GPU's and the
/// blocks' tokens (TORC_GPU_STATS=1 prints them with each reply's profile).
pub static NS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// TORC_GPU_STATS=1: where the time went since the last call, and the share now.
pub fn report() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(g) = GPU.get().and_then(|g| g.as_ref()) else { return };
    if !crate::switches::on("TORC_GPU_STATS") {
        return;
    }
    let v: Vec<u64> = NS.iter().map(|a| a.swap(0, Relaxed)).collect();
    eprintln!(
        "inkling gpu attention: submitting {:.2} s, CPU's tokens {:.2} s, waiting {:.2} s; {} of {} tokens; share {:.2}",
        v[0] as f64 * 1e-9,
        v[1] as f64 * 1e-9,
        v[2] as f64 * 1e-9,
        v[3],
        v[4],
        g.lock().unwrap().share
    );
}

fn gpu() -> Option<&'static Mutex<Gpu>> {
    GPU.get_or_init(|| {
        if !crate::switches::on("TORC_GPU_ATTN") {
            return None;
        }
        match open() {
            Ok(g) => Some(Mutex::new(g)),
            Err(e) => {
                eprintln!("inkling gpu attention: off ({e})");
                None
            }
        }
    })
    .as_ref()
}

fn open() -> Result<Gpu, String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let inst = wgpu::Instance::new(desc);
    let ads = pollster::block_on(inst.enumerate_adapters(wgpu::Backends::VULKAN));
    let pick = match crate::switches::get("TORC_GPU") {
        Some(w) => ads.iter().position(|a| a.get_info().name.contains(w.as_str())),
        None => ads
            .iter()
            .position(|a| a.get_info().device_type == wgpu::DeviceType::IntegratedGpu)
            .or(if ads.is_empty() { None } else { Some(0) }),
    };
    let ad = pick.map(|i| &ads[i]).ok_or("no Vulkan GPU matches")?;
    let lim = ad.limits();
    let name = ad.get_info().name;
    let max_binding = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
    if crate::switches::on("TORC_GPU_STATS") {
        eprintln!("inkling gpu attention: workgroup storage {} bytes", lim.max_compute_workgroup_storage_size);
    }
    let (dev, queue) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor {
        label: Some("torc inkling"),
        required_features: wgpu::Features::empty(),
        required_limits: lim,
        experimental_features: Default::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: Default::default(),
    }))
    .map_err(|e| e.to_string())?;
    dev.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
        eprintln!("inkling gpu attention: {e}");
    }));
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("inkling attention"),
        source: wgpu::ShaderSource::Wgsl(include_str!("gpu_attn.wgsl").into()),
    });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("inkling attention"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let fixed = crate::switches::num::<f64>("TORC_GPU_SHARE").map(|s| s.clamp(0.0, 1.0));
    eprintln!(
        "inkling gpu attention: {name}, {}",
        fixed.map_or("share by measured speed".to_string(), |s| format!("share {s}"))
    );
    Ok(Gpu {
        dev,
        queue,
        pipe,
        max_binding,
        layers: HashMap::new(),
        tables: HashMap::new(),
        share: fixed.unwrap_or(0.4),
        fixed: fixed.is_some(),
    })
}

/// Every layer's copy is stale from position `pos` on (the CPU is about to write there).
pub fn rewound(pos: usize) {
    if let Some(g) = GPU.get().and_then(|g| g.as_ref()) {
        for ly in g.lock().unwrap().layers.values_mut() {
            ly.seen = ly.seen.min(pos);
        }
    }
}

/// A block's attention for one layer, as inkling.rs hands it over.
pub(super) struct Job<'a> {
    /// the pass layer (its copy's key)
    pub il: usize,
    pub kv: &'a Kv,
    pub nkv: usize,
    pub nh: usize,
    pub hd: usize,
    /// 0 for a full layer
    pub window: usize,
    pub extent: usize,
    pub table: &'a [f32],
    pub q: &'a [f32],
    pub r: &'a [f32],
    pub sinks: &'a [f32],
    pub pos0: usize,
    pub n: usize,
}

/// The GPU's tokens in flight: the first m of the block.
pub struct Pending {
    pub m: usize,
    rb: wgpu::Buffer,
    bytes: u64,
    t0: std::time::Instant,
}

fn storage(dev: &wgpu::Device, bytes: &[u8]) -> wgpu::Buffer {
    dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Starts the first tokens of the block on the GPU and returns them, or None when the tier is off or takes none.
pub(super) fn submit(j: &Job) -> Option<Pending> {
    let g = gpu()?;
    let ts = std::time::Instant::now();
    let mut g = g.lock().unwrap();
    let n = j.n;
    let m = ((n as f64 * g.share).round() as usize).min(n);
    // the kernel's shape: heads of 128, 3 query heads per KV head
    if n < 32 || m < 8 || j.hd != 128 || j.nh != 3 * j.nkv {
        return None;
    }
    let (hd, nkv) = (j.hd, j.nkv);
    let hi = j.pos0 + n;
    let need = if j.window > 0 { (j.pos0 + 1).saturating_sub(j.window) } else { 0 };
    // the copy: a ring as the CPU's; a full layer's grown to the next power of two of the positions it holds
    let rows = if j.kv.ring { j.kv.cap } else { hi.next_power_of_two().max(1024).min(j.kv.cap) };
    let bytes = (nkv * rows * hd * 4) as u64;
    if bytes > g.max_binding {
        return None;
    }
    let remake = g.layers.get(&j.il).is_none_or(|ly| ly.rows < rows);
    if remake {
        let mk = |dev: &wgpu::Device| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let ly = Layer { k: mk(&g.dev), v: mk(&g.dev), rows, seen: 0 };
        g.layers.insert(j.il, ly);
    }
    {
        let ly = &g.layers[&j.il];
        let lo = ly.seen.max(need);
        // the positions lo..hi, a KV head at a time, in runs that do not wrap the ring
        let mut p = lo;
        while p < hi {
            let row = if j.kv.ring { p % rows } else { p };
            let run = if j.kv.ring { (rows - row).min(hi - p) } else { hi - p };
            for gh in 0..nkv {
                let src = (gh * j.kv.cap + row) * hd;
                let dst = ((gh * rows + row) * hd * 4) as u64;
                g.queue.write_buffer(&ly.k, dst, bytemuck::cast_slice(&j.kv.k[src..src + run * hd]));
                g.queue.write_buffer(&ly.v, dst, bytemuck::cast_slice(&j.kv.v[src..src + run * hd]));
            }
            p += run;
        }
    }
    g.layers.get_mut(&j.il).unwrap().seen = hi;
    let key = j.table.as_ptr() as usize;
    if !g.tables.contains_key(&key) {
        let b = storage(&g.dev, bytemuck::cast_slice(j.table));
        g.tables.insert(key, b);
    }
    let (qd, nr) = (j.nh * hd, j.r.len() / n / j.nh);
    let pr = Params {
        m: m as u32,
        pos0: j.pos0 as u32,
        cap: rows as u32,
        ring: j.kv.ring as u32,
        window: j.window as u32,
        extent: j.extent as u32,
        nh: j.nh as u32,
        grp: (j.nh / nkv) as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        pad: [0; 3],
    };
    let ub = g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&pr),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let qb = storage(&g.dev, bytemuck::cast_slice(&j.q[..m * qd]));
    let rbuf = storage(&g.dev, bytemuck::cast_slice(&j.r[..m * j.nh * nr]));
    let sb = storage(&g.dev, bytemuck::cast_slice(&j.sinks[..m * j.nh]));
    let out_bytes = (m * qd * 4) as u64;
    let ob = g.dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let rb = g.dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let ly = &g.layers[&j.il];
    fn e(i: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding: i, resource: b.as_entire_binding() }
    }
    let bg = g.dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &g.pipe.get_bind_group_layout(0),
        entries: &[
            e(0, &ub),
            e(1, &qb),
            e(2, &rbuf),
            e(3, &sb),
            e(4, &g.tables[&key]),
            e(5, &ly.k),
            e(6, &ly.v),
            e(7, &ob),
        ],
    });
    let mut enc = g.dev.create_command_encoder(&Default::default());
    {
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&g.pipe);
        cp.set_bind_group(0, &bg, &[]);
        cp.dispatch_workgroups(m.div_ceil(4) as u32, nkv as u32, 1);
    }
    enc.copy_buffer_to_buffer(&ob, 0, &rb, 0, out_bytes);
    g.queue.submit([enc.finish()]);
    use std::sync::atomic::Ordering::Relaxed;
    NS[0].fetch_add(ts.elapsed().as_nanos() as u64, Relaxed);
    NS[3].fetch_add(m as u64, Relaxed);
    NS[4].fetch_add(n as u64, Relaxed);
    Some(Pending { m, rb, bytes: out_bytes, t0: std::time::Instant::now() })
}

/// The GPU's rows of the block (m x nh x hd), once it is done; `cpu` is how long the CPU took for its n - m tokens, to
/// move the share toward both finishing together. None if the GPU failed (the caller then runs those tokens itself).
pub fn collect(p: Pending, n: usize, cpu: f64) -> Option<Vec<f32>> {
    let g = gpu()?;
    let mut g = g.lock().unwrap();
    let sl = p.rb.slice(..p.bytes);
    let ok = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = ok.clone();
    sl.map_async(wgpu::MapMode::Read, move |r| flag.store(r.is_ok(), std::sync::atomic::Ordering::Relaxed));
    let tw = std::time::Instant::now();
    let waited = g.dev.poll(wgpu::PollType::wait_indefinitely()).is_ok();
    let (wait, gpu_s) = (tw.elapsed().as_secs_f64(), p.t0.elapsed().as_secs_f64());
    NS[1].fetch_add((cpu * 1e9) as u64, std::sync::atomic::Ordering::Relaxed);
    NS[2].fetch_add((wait * 1e9) as u64, std::sync::atomic::Ordering::Relaxed);
    if !waited || !ok.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let out: Vec<f32> = bytemuck::cast_slice(&sl.get_mapped_range().ok()?).to_vec();
    p.rb.unmap();
    if !g.fixed && n > p.m {
        if wait < 0.02 * cpu {
            // the GPU was done before the CPU (its own time is not known, only that it was shorter): a larger share
            g.share = (g.share + 0.05).min(0.95);
        } else {
            // tokens a second on each side; the share that would have them finish together, moved halfway there
            let (rg, rc) = (p.m as f64 / gpu_s.max(1e-6), (n - p.m) as f64 / cpu.max(1e-6));
            let fair = rg / (rg + rc);
            g.share = (0.5 * g.share + 0.5 * fair).clamp(0.05, 0.95);
        }
    }
    Some(out)
}
