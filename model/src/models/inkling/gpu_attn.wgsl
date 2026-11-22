// gpu_attn.wgsl - Inkling 2's attention for a block of tokens (gpu.rs). A workgroup takes 4 tokens and one KV head:
// 12 query rows (the 3 query heads that share the KV head, for each token). The keys go in chunks of 16, each chunk
// read into workgroup memory once for all 12 rows. A row's score is q . k / sqrt(128) plus the relative bias (the row's
// 16-wide r dotted with the table's row for the distance, 0 past the table), and each chunk joins the row's running
// softmax, which starts from the row's sink (an extra logit with no value). A window layer's row sees its last
// `window` positions, a full layer's every position up to its own. The caches are the CPU's layout: [kv head][row][128],
// a window layer's rows a ring (row = position % cap). 64 threads; thread i keeps dimensions i and i + 64 of each row.

struct Params {
    m: u32,        // the tokens here
    pos0: u32,     // the first one's position
    cap: u32,      // rows per KV head in the cache copy
    ring: u32,     // 1: rows are position % cap
    window: u32,   // 0: full attention
    extent: u32,   // the bias table's distances
    nh: u32,
    grp: u32,      // query heads per KV head (3)
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> Q: array<f32>;      // m x nh x 128
@group(0) @binding(2) var<storage, read> R: array<f32>;      // m x nh x 16
@group(0) @binding(3) var<storage, read> S: array<f32>;      // m x nh (sinks)
@group(0) @binding(4) var<storage, read> T: array<f32>;      // extent x 16 (bias table)
@group(0) @binding(5) var<storage, read> K: array<f32>;
@group(0) @binding(6) var<storage, read> V: array<f32>;
@group(0) @binding(7) var<storage, read_write> O: array<f32>; // m x nh x 128

const TT: u32 = 4u;     // tokens a workgroup
const NR: u32 = 12u;    // rows: TT x grp (grp = 3)
const KC: u32 = 16u;    // keys a chunk

var<workgroup> qs: array<vec4<f32>, 384>;   // NR x 32
var<workgroup> rs: array<f32, 192>;    // NR x 16
// KC rows of 32 vec4, each row padded to 33 so that rows read side by side fall in different banks (keys, then values)
var<workgroup> kv: array<vec4<f32>, 528>;
var<workgroup> sc: array<f32, 192>;    // NR x KC
var<workgroup> mrow: array<f32, 12>;
var<workgroup> lrow: array<f32, 12>;
var<workgroup> arow: array<f32, 12>;

fn row_of(pos: u32) -> u32 {
    if (P.ring == 1u) {
        return pos % P.cap;
    }
    return pos;
}

fn first_of(p: u32) -> u32 {
    if (P.window > 0u && p + 1u > P.window) {
        return p + 1u - P.window;
    }
    return 0u;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let t0 = wg.x * TT;
    let g = wg.y;
    let tlast = min(t0 + TT, P.m) - 1u;
    // the rows' queries, biases' r and sinks
    for (var i = lid; i < NR * 32u; i = i + 64u) {
        let r = i / 32u;
        let t = min(t0 + r / P.grp, P.m - 1u);
        let h = g * P.grp + r % P.grp;
        let b = (t * P.nh + h) * 128u + (i % 32u) * 4u;
        qs[i] = vec4<f32>(Q[b], Q[b + 1u], Q[b + 2u], Q[b + 3u]);
    }
    for (var i = lid; i < NR * 16u; i = i + 64u) {
        let r = i / 16u;
        let t = min(t0 + r / P.grp, P.m - 1u);
        let h = g * P.grp + r % P.grp;
        rs[i] = R[(t * P.nh + h) * 16u + i % 16u];
    }
    if (lid < NR) {
        let t = min(t0 + lid / P.grp, P.m - 1u);
        let h = g * P.grp + lid % P.grp;
        mrow[lid] = S[t * P.nh + h];
        lrow[lid] = 1.0;
    }
    var o0: array<f32, 12>;
    var o1: array<f32, 12>;
    for (var r = 0u; r < NR; r = r + 1u) {
        o0[r] = 0.0;
        o1[r] = 0.0;
    }
    workgroupBarrier();
    let lo = first_of(P.pos0 + t0);
    let hi = P.pos0 + tlast;
    var c0 = lo;
    loop {
        if (c0 > hi) {
            break;
        }
        // the chunk's keys
        for (var i = lid; i < KC * 32u; i = i + 64u) {
            let jj = i / 32u;
            let j = c0 + jj;
            var x = vec4<f32>(0.0);
            if (j <= hi) {
                let b = (g * P.cap + row_of(j)) * 128u + (i % 32u) * 4u;
                x = vec4<f32>(K[b], K[b + 1u], K[b + 2u], K[b + 3u]);
            }
            kv[jj * 33u + i % 32u] = x;
        }
        workgroupBarrier();
        // the scores: 192 (row, key) pairs, 3 a thread
        for (var e = lid; e < NR * KC; e = e + 64u) {
            let r = e / KC;
            let jj = e % KC;
            let j = c0 + jj;
            let t = t0 + r / P.grp;
            var s = -3.0e38;
            if (t <= tlast) {
                let p = P.pos0 + t;
                if (j <= p && j >= first_of(p)) {
                    var acc = 0.0;
                    for (var i = 0u; i < 32u; i = i + 1u) {
                        acc = acc + dot(qs[r * 32u + i], kv[jj * 33u + i]);
                    }
                    let dist = p - j;
                    var bias = 0.0;
                    if (dist < P.extent) {
                        for (var i = 0u; i < 16u; i = i + 1u) {
                            bias = bias + rs[r * 16u + i] * T[dist * 16u + i];
                        }
                    }
                    s = acc * P.scale + bias;
                }
            }
            sc[e] = s;
        }
        workgroupBarrier();
        // each row's running max and sum, and the chunk's weights
        if (lid < NR) {
            var cm = mrow[lid];
            for (var jj = 0u; jj < KC; jj = jj + 1u) {
                cm = max(cm, sc[lid * KC + jj]);
            }
            let alpha = exp(mrow[lid] - cm);
            var l = lrow[lid] * alpha;
            for (var jj = 0u; jj < KC; jj = jj + 1u) {
                let w = exp(sc[lid * KC + jj] - cm);
                sc[lid * KC + jj] = w;
                l = l + w;
            }
            mrow[lid] = cm;
            lrow[lid] = l;
            arow[lid] = alpha;
        }
        // the chunk's values, over its keys
        for (var i = lid; i < KC * 32u; i = i + 64u) {
            let jj = i / 32u;
            let j = c0 + jj;
            var x = vec4<f32>(0.0);
            if (j <= hi) {
                let b = (g * P.cap + row_of(j)) * 128u + (i % 32u) * 4u;
                x = vec4<f32>(V[b], V[b + 1u], V[b + 2u], V[b + 3u]);
            }
            kv[jj * 33u + i % 32u] = x;
        }
        workgroupBarrier();
        for (var r = 0u; r < NR; r = r + 1u) {
            var a0 = o0[r] * arow[r];
            var a1 = o1[r] * arow[r];
            for (var jj = 0u; jj < KC; jj = jj + 1u) {
                let w = sc[r * KC + jj];
                a0 = a0 + w * kv[jj * 33u + lid / 4u][lid % 4u];
                a1 = a1 + w * kv[jj * 33u + 16u + lid / 4u][lid % 4u];
            }
            o0[r] = a0;
            o1[r] = a1;
        }
        workgroupBarrier();
        c0 = c0 + KC;
    }
    for (var r = 0u; r < NR; r = r + 1u) {
        let t = t0 + r / P.grp;
        if (t <= tlast) {
            let h = g * P.grp + r % P.grp;
            let ob = (t * P.nh + h) * 128u;
            O[ob + lid] = o0[r] / lrow[r];
            O[ob + lid + 64u] = o1[r] / lrow[r];
        }
    }
}
