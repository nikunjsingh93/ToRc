//! pixel.rs - decoding one uploaded jpeg or png into rgb, resizing the way llama.cpp's mtmd resize_pillow does,
//! and normalising into the planar f32 layout a vision tower eats. std only: no image libraries, no unsafe. Every
//! malformed input is an Err that names why, never a panic.

/// One RGB image: 3 bytes a pixel, row-major, no padding.
#[derive(Clone, Debug)]
pub struct Pixmap {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

/// The resize filter. Both match Pillow (and llama.cpp's mtmd): bilinear is the triangle with support 1.0, bicubic
/// is the cubic kernel with a = -0.5 and support 2.0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resize {
    Bilinear,
    Bicubic,
}

/// Images above this many pixels are refused: they bound the allocations a hostile upload can force.
const MAX_PIXELS: u64 = 1 << 26;

/// A resize target above this per side is refused, the same cap llama.cpp's resize_pillow puts on the target.
const MAX_DIM: usize = 65536;

/// Decodes a JPEG or a PNG into RGB. Sniffs the magic bytes. The error names the reason (unsupported marker,
/// truncated stream, bad checksum, colour type we do not read).
pub fn decode(bytes: &[u8]) -> Result<Pixmap, String> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        return png_decode(bytes);
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return jpeg_decode(bytes);
    }
    Err("decode: the bytes start with neither the png signature nor a jpeg soi marker".to_string())
}

impl Pixmap {
    /// Resizes to w x h. The filter and its coefficient precomputation follow llama.cpp's mtmd resize_pillow
    /// (see compute_weights) so both engines pick the same pixels. A target equal to the source is a plain copy;
    /// a target of 0 or above MAX_DIM a side gives an empty 0x0 pixmap rather than an unusable allocation.
    pub fn resize(&self, w: usize, h: usize, algo: Resize) -> Pixmap {
        if self.w == w && self.h == h {
            return self.clone();
        }
        if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM || self.w == 0 || self.h == 0 {
            return Pixmap { w: 0, h: 0, rgb: Vec::new() };
        }

        // the filter support radius, as in resize_pillow
        let support = match algo {
            Resize::Bilinear => 1.0f32,
            Resize::Bicubic => 2.0f32,
        };

        // the two separable passes work on f32 samples; the intermediate stays f32 (llama.cpp keeps u8 between
        // the passes after its fixed-point rounding, the source of the +-1 the tests allow against PIL)
        let mut cur: Vec<f32> = self.rgb.iter().map(|&v| v as f32).collect();
        let mut cw = self.w;
        if w != self.w {
            let (bounds, weights, ksize) = compute_weights(self.w, w, support, algo);
            cur = resample_horizontal(&cur, self.w, self.h, w, &bounds, &weights, ksize);
            cw = w;
        }
        if h != self.h {
            let (bounds, weights, ksize) = compute_weights(self.h, h, support, algo);
            cur = resample_vertical(&cur, cw, h, &bounds, &weights, ksize);
        }

        // clip8 over the rounding the fixed-point bias (0.5 added before the shift) performs in C++
        let rgb: Vec<u8> = cur.iter().map(|&v| clip8(v + 0.5)).collect();
        Pixmap { w, h, rgb }
    }

    /// One f32 per channel per pixel, planar: channel c of pixel (x, y) at c * (h * w) + y * w + x.
    /// Each sample is (v as f32 / 255.0 - mean[c]) / std[c]. out must hold 3 * w * h; a shorter out is filled as
    /// far as it reaches rather than panicking.
    pub fn normalize_into(&self, mean: [f32; 3], std: [f32; 3], out: &mut [f32]) {
        let plane = self.w * self.h;
        for c in 0..3 {
            for i in 0..plane {
                let at = c * plane + i;
                if at >= out.len() {
                    return;
                }
                let v = match self.rgb.get(i * 3 + c) {
                    Some(v) => *v,
                    None => 0,
                };
                out[at] = (v as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }
}

/// clip8 from resize_pillow: an already rounded value clamped to the 8-bit range (a NaN falls to 0).
fn clip8(rounded: f32) -> u8 {
    if !(rounded > 0.0) {
        0
    } else if rounded > 255.0 {
        255
    } else {
        rounded as u8
    }
}

/// resample_filter from resize_pillow: the weight for a distance x from the pixel centre. a = -0.5 is the cubic
/// Pillow (and PyTorch with antialias) uses, not the a = -0.75 GGML uses.
fn resample_filter(x: f32, algo: Resize) -> f32 {
    let x = if x < 0.0 { -x } else { x };
    match algo {
        Resize::Bilinear => {
            if x < 1.0 {
                1.0 - x
            } else {
                0.0
            }
        }
        Resize::Bicubic => {
            const A: f32 = -0.5;
            if x < 1.0 {
                ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * A
            } else {
                0.0
            }
        }
    }
}

/// precompute_weights from resize_pillow: the per-output-pixel bounds and filter weights for one axis. scale is
/// in/out with the half-pixel-centre convention (center = (xx + 0.5) * scale), not (in-1)/(out-1): the C++ this
/// mirrors widens the filter by scale when downscaling and keeps support when upscaling (filterscale = max(scale,
/// 1)). The int16-weight variant of the C++ exists only for the torchvision flag, which this enum does not carry,
/// so only the float weights are ported. bounds[xx] is (xmin, xcnt) and weights[xx * ksize + x] the weight of
/// input pixel xmin + x for output pixel xx.
fn compute_weights(
    insize: usize,
    outsize: usize,
    support: f32,
    algo: Resize,
) -> (Vec<(usize, usize)>, Vec<f32>, usize) {
    let scale = insize as f32 / outsize as f32;
    let mut filterscale = scale;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = support * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;

    let mut bounds: Vec<(usize, usize)> = Vec::with_capacity(outsize);
    let mut weights = vec![0.0f32; outsize * ksize];
    for xx in 0..outsize {
        let center = (xx as f32 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // the same truncate-then-clamp the C++ does (as-cast rounds toward zero there too)
        let mut xmin = (center - support + 0.5) as isize;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as isize;
        if xmax > insize as isize {
            xmax = insize as isize;
        }
        xmax -= xmin;

        let base = xx * ksize;
        let mut sum = 0.0f32;
        for x in 0..xmax {
            // distance from the input pixel centre to the output pixel centre, in input space
            let wgt = resample_filter((x as f32 + xmin as f32 - center + 0.5) * ss, algo);
            weights[base + x as usize] = wgt;
            sum += wgt;
        }
        // normalize to sum 1.0 so brightness is preserved (the C++ divides only when the sum is nonzero)
        if sum != 0.0 {
            for x in 0..xmax {
                weights[base + x as usize] /= sum;
            }
        }
        bounds.push((xmin as usize, xmax as usize));
    }
    (bounds, weights, ksize)
}

/// resample_horizontal from resize_pillow: the x pass, kept in f32.
fn resample_horizontal(
    src: &[f32],
    in_nx: usize,
    in_ny: usize,
    out_nx: usize,
    bounds: &[(usize, usize)],
    weights: &[f32],
    ksize: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_nx * in_ny * 3];
    for yy in 0..in_ny {
        let src_row = &src[yy * in_nx * 3..(yy + 1) * in_nx * 3];
        let dst_row = &mut out[yy * out_nx * 3..(yy + 1) * out_nx * 3];
        for xx in 0..out_nx {
            let (xmin, xcnt) = bounds[xx];
            let k = &weights[xx * ksize..xx * ksize + xcnt];
            let (mut s0, mut s1, mut s2) = (0.0f32, 0.0f32, 0.0f32);
            for x in 0..xcnt {
                let p = xmin * 3 + x * 3;
                s0 += src_row[p] * k[x];
                s1 += src_row[p + 1] * k[x];
                s2 += src_row[p + 2] * k[x];
            }
            dst_row[xx * 3] = s0;
            dst_row[xx * 3 + 1] = s1;
            dst_row[xx * 3 + 2] = s2;
        }
    }
    out
}

/// resample_vertical from resize_pillow: the y pass, accumulating whole rows at a time.
fn resample_vertical(
    src: &[f32],
    in_nx: usize,
    out_ny: usize,
    bounds: &[(usize, usize)],
    weights: &[f32],
    ksize: usize,
) -> Vec<f32> {
    let row = in_nx * 3;
    let mut out = vec![0.0f32; row * out_ny];
    for yy in 0..out_ny {
        let (ymin, ycnt) = bounds[yy];
        let k = &weights[yy * ksize..yy * ksize + ycnt];
        let dst_row = &mut out[yy * row..(yy + 1) * row];
        for y in 0..ycnt {
            let src_row = &src[(ymin + y) * row..(ymin + y + 1) * row];
            let w = k[y];
            for i in 0..row {
                dst_row[i] += src_row[i] * w;
            }
        }
    }
    out
}

//
// crc / adler
//

/// The crc32 (the png chunk polynomial, as in zlib) table.
fn crc32_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            j += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::LazyLock<[u32; 256]> = std::sync::LazyLock::new(crc32_table);
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &v in data {
        a = (a + v as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

//
// huffman (canonical: png's deflate and jpeg both assign their codes canonically, so one construction works)
//

struct Huff {
    counts: [u16; 17],
    symbols: Vec<u16>,
}

/// The puff construction from code lengths alone. An over-subscribed code is an error; an incomplete one is kept
/// and simply cannot match when used (a legal empty dist tree in deflate depends on that).
fn huff_build(lengths: &[u8]) -> Result<Huff, String> {
    let mut counts = [0u16; 17];
    for &l in lengths {
        if l > 16 {
            return Err("huffman code longer than 16 bits".to_string());
        }
        counts[l as usize] += 1;
    }
    counts[0] = 0;
    let mut left = 1i32;
    for len in 1..=16 {
        left <<= 1;
        left -= counts[len] as i32;
        if left < 0 {
            return Err("huffman code is over-subscribed".to_string());
        }
    }
    let mut offs = [0u16; 17];
    for len in 1..16 {
        offs[len + 1] = offs[len] + counts[len];
    }
    let mut symbols = vec![0u16; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l != 0 {
            symbols[offs[l as usize] as usize] = sym as u16;
            offs[l as usize] += 1;
        }
    }
    Ok(Huff { counts, symbols })
}

/// Reads one canonical huffman code, one bit at a time (the puff loop). Ok(None) means the bits read are longer
/// than any code in the table.
fn huff_decode_bitwise<E>(h: &Huff, bit: &mut impl FnMut() -> Result<u32, E>) -> Result<Option<u16>, E> {
    let (mut code, mut first, mut index) = (0i32, 0i32, 0usize);
    for len in 1..=16 {
        code += bit()? as i32;
        if code - first < h.counts[len] as i32 {
            return Ok(Some(h.symbols[index + (code - first) as usize]));
        }
        index += h.counts[len] as usize;
        first = (first + h.counts[len] as i32) << 1;
        code <<= 1;
    }
    Ok(None)
}

//
// zlib / deflate for png's idat
//

/// A bit reader over a deflate stream: LSB-first, the deflate order.
struct Infl<'a> {
    src: &'a [u8],
    pos: usize,
    bitbuf: u32,
    bitcnt: u32,
}

impl<'a> Infl<'a> {
    fn get_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        while self.bitcnt < n {
            if self.pos >= self.src.len() {
                return Err("png: the deflate stream ended before the bits it promised".to_string());
            }
            let b = self.src[self.pos];
            self.pos += 1;
            self.bitbuf |= (b as u32) << self.bitcnt;
            self.bitcnt += 8;
        }
        let v = self.bitbuf & (((1u64 << n) - 1) as u32);
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(v)
    }

    /// Drops the leftover bits so the next byte starts on a stream boundary (the stored-block align).
    fn align(&mut self) {
        let drop = self.bitcnt % 8;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }
}

/// The length bases of codes 257..285, straight from the deflate spec. The gap between two bases is the earlier
/// code's extra-bit span, and that span doubles every time the extra bits do: the 3-bit codes run 35, 43, 51, 59
/// and the 4-bit ones then start at 67, 83, 99, 115. Reading the table as if the old gap kept going (code 278 at 59
/// instead of 83) shortens every long match, and the match after it then reads as reaching before the output.
const LEN_BASE: [u32; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CLEN_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// One block's literals and matches. want caps the output: rows that do not fit are a corrupt stream, not a
/// huge upload.
fn inflate_codes(r: &mut Infl, out: &mut Vec<u8>, lit: &Huff, dist: &Huff, want: usize) -> Result<(), String> {
    let too_long = || "png: the deflate output is longer than the image rows need".to_string();
    loop {
        let sym = huff_decode_bitwise(lit, &mut || r.get_bits(1))?
            .ok_or_else(|| "png: a literal code outside the deflate table".to_string())?;
        if sym < 256 {
            if out.len() >= want {
                return Err(too_long());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let li = (sym - 257) as usize;
            let len = LEN_BASE[li] + r.get_bits(LEN_EXTRA[li])?;
            let dsym = huff_decode_bitwise(dist, &mut || r.get_bits(1))?
                .ok_or_else(|| "png: a distance code outside the deflate table".to_string())?;
            if dsym >= 30 {
                return Err(format!("png: reserved distance code {dsym} in the deflate stream"));
            }
            let d = DIST_BASE[dsym as usize] + r.get_bits(DIST_EXTRA[dsym as usize])?;
            if d as usize > out.len() {
                return Err("png: the deflate match reaches before the start of the output".to_string());
            }
            if out.len() + len as usize > want {
                return Err(too_long());
            }
            let start = out.len() - d as usize;
            for i in 0..len as usize {
                let b = out[start + i];
                out.push(b);
            }
        } else {
            return Err(format!("png: reserved length code {sym} in the deflate stream"));
        }
    }
}

/// Unzips a raw zlib stream: deflate (CM 8, 32K window) plus the adler32, no preset dictionary.
fn inflate(src: &[u8], want: usize) -> Result<Vec<u8>, String> {
    if src.len() < 2 {
        return Err("png: the idat stream is too short for a zlib header".to_string());
    }
    let (cmf, flg) = (src[0], src[1]);
    if cmf & 0x0F != 8 {
        return Err(format!("png: zlib compression method {} is not deflate", cmf & 0x0F));
    }
    if cmf >> 4 > 7 {
        return Err(format!("png: zlib window size {} exceeds the 32K deflate window", cmf >> 4));
    }
    if flg & 0x20 != 0 {
        return Err("png: a zlib preset dictionary is not supported".to_string());
    }
    if !((cmf as u32) << 8 | flg as u32).is_multiple_of(31) {
        return Err("png: the zlib header check bits are wrong".to_string());
    }
    let mut r = Infl { src, pos: 2, bitbuf: 0, bitcnt: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(want.min(1 << 24));
    loop {
        let last = r.get_bits(1)?;
        let typ = r.get_bits(2)?;
        match typ {
            0 => {
                r.align();
                let len = r.get_bits(16)? as usize;
                let nlen = r.get_bits(16)? as usize;
                if (len ^ 0xFFFF) != nlen {
                    return Err("png: the stored deflate block length and its complement disagree".to_string());
                }
                if out.len() + len > want {
                    return Err("png: the deflate output is longer than the image rows need".to_string());
                }
                for _ in 0..len {
                    let b = r.get_bits(8)? as u8;
                    out.push(b);
                }
            }
            1 => {
                // the fixed tables of the deflate spec
                let mut lens = [0u8; 288];
                for (i, l) in lens.iter_mut().enumerate() {
                    *l = if i < 144 {
                        8
                    } else if i < 256 {
                        9
                    } else if i < 280 {
                        7
                    } else {
                        8
                    };
                }
                let lit = huff_build(&lens)?;
                let dist = huff_build(&[5u8; 30])?;
                inflate_codes(&mut r, &mut out, &lit, &dist, want)?;
            }
            2 => {
                let hlit = (r.get_bits(5)? + 257) as usize;
                let hdist = (r.get_bits(5)? + 1) as usize;
                let hclen = (r.get_bits(4)? + 4) as usize;
                let mut clen_len = [0u8; 19];
                for i in 0..hclen {
                    clen_len[CLEN_ORDER[i]] = r.get_bits(3)? as u8;
                }
                let clen = huff_build(&clen_len)?;
                let mut lengths: Vec<u8> = Vec::with_capacity(hlit + hdist);
                while lengths.len() < hlit + hdist {
                    let s = huff_decode_bitwise(&clen, &mut || r.get_bits(1))?
                        .ok_or_else(|| "png: a code-length code outside its table".to_string())?;
                    match s {
                        0..=15 => lengths.push(s as u8),
                        16 => {
                            if lengths.is_empty() {
                                return Err("png: a code-length repeat with no previous length".to_string());
                            }
                            let prev = lengths[lengths.len() - 1];
                            for _ in 0..3 + r.get_bits(2)? {
                                lengths.push(prev);
                            }
                        }
                        17 => {
                            lengths.extend(std::iter::repeat_n(0, 3 + r.get_bits(3)? as usize));
                        }
                        18 => {
                            lengths.extend(std::iter::repeat_n(0, 11 + r.get_bits(7)? as usize));
                        }
                        _ => return Err(format!("png: reserved code-length symbol {s}")),
                    }
                }
                let lit = huff_build(&lengths[..hlit])?;
                let dist = huff_build(&lengths[hlit..])?;
                inflate_codes(&mut r, &mut out, &lit, &dist, want)?;
            }
            _ => return Err("png: reserved deflate block type 3".to_string()),
        }
        if last == 1 {
            break;
        }
    }
    // the adler32 sits at the stream end, msb first. the last deflate block can end mid-byte, and zlib
    // zero-pads it to a byte boundary before writing the trailer: drop the leftover padding bits (get_bits
    // would mix them into the first trailer byte) and read the four bytes straight from the stream.
    r.bitbuf = 0;
    r.bitcnt = 0;
    if r.pos + 4 > r.src.len() {
        return Err("png: the idat stream ends before the adler32 trailer".to_string());
    }
    let want_adler = u32::from_be_bytes([r.src[r.pos], r.src[r.pos + 1], r.src[r.pos + 2], r.src[r.pos + 3]]);
    if out.len() != want {
        return Err(format!("png: the deflate output is {} bytes, the image rows need {want}", out.len()));
    }
    let got = adler32(&out);
    if got != want_adler {
        return Err(format!("png: adler32 mismatch (stream says {want_adler:08x}, the data gives {got:08x})"));
    }
    Ok(out)
}

/// The Paeth predictor from the png spec: the neighbour closest to left + up - upleft.
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    (if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }) as u8
}

/// Decodes a png. Non-interlaced only; colour types gray, rgb, palette and rgba at bit depth 8 or 16 (a 16-bit
/// sample keeps only its high byte: the vision towers this feeds consume 8 bits and nothing else needs the low
/// one). tRNS and gray+alpha are an Err: the pipeline carries no alpha. RGBA drops its alpha outright rather than
/// compositing over white, because the upload is treated as opaque and compositing would change the pixels the
/// model sees.
fn png_decode(b: &[u8]) -> Result<Pixmap, String> {
    let mut pos = 8usize;
    let mut ihdr: Option<(u32, u32, u8, u8, u8, u8, u8)> = None;
    let mut plte: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    let mut saw_trns = false;
    let mut saw_iend = false;
    while pos + 12 <= b.len() {
        let len = u32::from_be_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]) as usize;
        if len > 0x7FFF_FFFF {
            return Err(format!("png: the chunk at byte {pos} declares an impossible length {len}"));
        }
        if pos + 12 + len > b.len() {
            return Err("png: the file ends in the middle of a chunk".to_string());
        }
        let ty = [b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]];
        let data = &b[pos + 8..pos + 8 + len];
        let want = u32::from_be_bytes([b[pos + 8 + len], b[pos + 9 + len], b[pos + 10 + len], b[pos + 11 + len]]);
        if crc32(&b[pos + 4..pos + 8 + len]) != want {
            let name = String::from_utf8_lossy(&ty).into_owned();
            return Err(format!("png: crc mismatch in the {name} chunk"));
        }
        pos += 12 + len;
        match &ty {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err("png: a second IHDR chunk".to_string());
                }
                if len != 13 {
                    return Err(format!("png: IHDR has {len} bytes, the spec says 13"));
                }
                let w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                ihdr = Some((w, h, data[8], data[9], data[10], data[11], data[12]));
            }
            b"PLTE" => {
                if !plte.is_empty() {
                    return Err("png: a second PLTE chunk".to_string());
                }
                plte = data.to_vec();
            }
            b"IDAT" => {
                if idat.len() + data.len() > (1 << 29) {
                    return Err("png: the idat stream is too large".to_string());
                }
                idat.extend_from_slice(data); // the spec allows idat split over any number of chunks
            }
            b"tRNS" => saw_trns = true,
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {} // ancillary chunks (tEXt, gAMA, ...) carry nothing this decoder needs
        }
    }
    let Some((w, h, depth, ctype, comp_method, filter_method, interlace)) = ihdr else {
        return Err("png: no IHDR chunk before the data".to_string());
    };
    if !saw_iend {
        return Err("png: the file ends without an IEND chunk".to_string());
    }
    if w == 0 || h == 0 {
        return Err(format!("png: zero-sized image {w}x{h}"));
    }
    if (w as u64) * (h as u64) > MAX_PIXELS {
        return Err(format!("png: {} pixels is above the {MAX_PIXELS} pixel cap", w as u64 * h as u64));
    }
    if interlace != 0 {
        return Err("png: interlaced (adam7) images are not supported".to_string());
    }
    if comp_method != 0 {
        return Err(format!("png: compression method {comp_method} is not the deflate method the spec defines"));
    }
    if filter_method != 0 {
        return Err(format!("png: filter method {filter_method} is not the adaptive-filter method"));
    }
    if depth != 8 && depth != 16 {
        return Err(format!("png: bit depth {depth} is not supported (only 8 and 16)"));
    }
    let channels = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        6 => 4,
        4 => return Err("png: gray with alpha (colour type 4) is not read: the pipeline carries no alpha".to_string()),
        _ => return Err(format!("png: colour type {ctype} is not a type this decoder reads")),
    };
    if ctype == 3 && depth == 16 {
        return Err("png: a palette image cannot have bit depth 16".to_string());
    }
    if saw_trns {
        return Err("png: a tRNS chunk carries transparency the pipeline does not keep".to_string());
    }
    if ctype == 3 {
        if plte.is_empty() {
            return Err("png: a palette image without a PLTE chunk".to_string());
        }
        if !plte.len().is_multiple_of(3) {
            return Err(format!("png: PLTE has {} bytes, not a whole number of rgb triples", plte.len()));
        }
    }
    if idat.is_empty() {
        return Err("png: the image has no IDAT data".to_string());
    }

    let bps = (depth / 8) as usize;
    let bpp = channels * bps;
    let (w, h) = (w as usize, h as usize);
    let rowlen = w * bpp;
    let want = h * (rowlen + 1);
    let raw = inflate(&idat, want)?;

    // unfilter the scanlines: filter byte then row bytes, every row against the one above it
    let mut px = vec![0u8; h * rowlen];
    for y in 0..h {
        let ftype = raw[y * (rowlen + 1)];
        if ftype > 4 {
            return Err(format!("png: unknown scanline filter type {ftype}"));
        }
        let (prev_area, cur) = px.split_at_mut(y * rowlen);
        let up: Option<&[u8]> = if y > 0 { Some(&prev_area[(y - 1) * rowlen..y * rowlen]) } else { None };
        let src = &raw[y * (rowlen + 1) + 1..(y + 1) * (rowlen + 1)];
        for i in 0..rowlen {
            let left = if i >= bpp { cur[i - bpp] } else { 0 };
            let upb = up.map_or(0, |u| u[i]);
            let upleft = up.map_or(0, |u| if i >= bpp { u[i - bpp] } else { 0 });
            cur[i] = match ftype {
                0 => src[i],
                1 => src[i].wrapping_add(left),
                2 => src[i].wrapping_add(upb),
                3 => src[i].wrapping_add(((left as u16 + upb as u16) / 2) as u8),
                _ => src[i].wrapping_add(paeth(left, upb, upleft)),
            };
        }
    }

    // to rgb (16-bit samples are big endian; the high byte sits at the sample start and is the one kept)
    let mut rgb = vec![0u8; w * h * 3];
    for (i, out) in rgb.chunks_exact_mut(3).enumerate() {
        match ctype {
            0 => {
                let g = px[i * bps];
                out[0] = g;
                out[1] = g;
                out[2] = g;
            }
            2 => {
                out[0] = px[i * 3 * bps];
                out[1] = px[i * 3 * bps + bps];
                out[2] = px[i * 3 * bps + 2 * bps];
            }
            3 => {
                let idx = px[i] as usize;
                if idx * 3 + 2 >= plte.len() {
                    return Err(format!("png: palette index {idx} is outside the {} entry palette", plte.len() / 3));
                }
                out.copy_from_slice(&plte[idx * 3..idx * 3 + 3]);
            }
            _ => {
                // rgba: the alpha is dropped outright, never composited
                out[0] = px[i * 4 * bps];
                out[1] = px[i * 4 * bps + bps];
                out[2] = px[i * 4 * bps + 2 * bps];
            }
        }
    }
    Ok(Pixmap { w, h, rgb })
}

//
// jpeg
//

/// The zigzag order: scan position k sits at natural position ZIGZAG[k] in the 8x8 block.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
    47, 55, 62, 63,
];

/// The direct 1d idct constants: round(2^16 * 0.5 * c(u) * cos((2i + 1) u pi / 16)) for u, i in 0..8, with the
/// 1/sqrt(2) scaling folded into the DC row. Two passes give the same integer idct for every input.
const IDCT_T: [[i32; 8]; 8] = [
    [23170, 23170, 23170, 23170, 23170, 23170, 23170, 23170],
    [32138, 27246, 18205, 6393, -6393, -18205, -27246, -32138],
    [30274, 12540, -12540, -30274, -30274, -12540, 12540, 30274],
    [27246, -6393, -32138, -18205, 18205, 32138, 6393, -27246],
    [23170, -23170, -23170, 23170, 23170, -23170, -23170, 23170],
    [18205, -32138, 6393, 27246, -27246, -6393, 32138, -18205],
    [12540, -30274, 30274, -12540, -12540, 30274, -30274, 12540],
    [6393, -18205, 27246, -32138, 32138, -27246, 18205, -6393],
];

/// Why an entropy read stopped: the segment ended, a non-restart marker ended the scan, or the bits were not
/// decodable at all.
enum JStop {
    End,
    Marker(u8),
    Bad(String),
}

/// The entropy bit reader: msb-first bytes, 0xFF stuffed to 0x00, any other FF pair ends the segment.
struct JRead<'a> {
    b: &'a [u8],
    pos: usize,
    bitbuf: u32,
    bitcnt: u32,
}

impl<'a> JRead<'a> {
    fn pull(&mut self) -> Result<(), JStop> {
        loop {
            if self.pos >= self.b.len() {
                return Err(JStop::End);
            }
            let byte = self.b[self.pos];
            if byte == 0xFF {
                if self.pos + 1 >= self.b.len() {
                    self.pos = self.b.len();
                    return Err(JStop::End);
                }
                let next = self.b[self.pos + 1];
                if next == 0x00 {
                    // an entropy 0xFF byte is sent as FF 00: the stuffed zero is not a marker, but the FF
                    // itself is real data and must enter the bit buffer
                    self.pos += 2;
                    self.bitbuf = (self.bitbuf << 8) | 0xFF;
                    self.bitcnt += 8;
                    return Ok(());
                }
                if next == 0xFF {
                    self.pos += 1; // a fill byte
                    continue;
                }
                self.pos += 2;
                return Err(JStop::Marker(next));
            }
            self.pos += 1;
            self.bitbuf = (self.bitbuf << 8) | byte as u32;
            self.bitcnt += 8;
            return Ok(());
        }
    }

    fn get_bit(&mut self) -> Result<u32, JStop> {
        if self.bitcnt == 0 {
            self.pull()?;
        }
        self.bitcnt -= 1;
        Ok((self.bitbuf >> self.bitcnt) & 1)
    }

    fn get_bits(&mut self, n: u32) -> Result<u32, JStop> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.get_bit()?;
        }
        Ok(v)
    }

    fn decode_huff(&mut self, h: &Huff) -> Result<u8, JStop> {
        match huff_decode_bitwise(h, &mut || self.get_bit()) {
            Ok(Some(s)) => Ok(s as u8),
            Ok(None) => Err(JStop::Bad("jpeg: an undecodable huffman code in the entropy stream".to_string())),
            Err(e) => Err(e),
        }
    }
}

/// figure F.12 of the jpeg spec: sign-extend a received bit string of the given size.
fn huff_extend(x: u32, s: u32) -> i32 {
    if s == 0 {
        0
    } else if x < 1 << (s - 1) {
        x as i32 - (1i32 << s) + 1
    } else {
        x as i32
    }
}

/// One component of a frame: sampling factors, table index and the decoded samples. The planes are padded up to
/// the mcu grid so every mcu has a home for its blocks.
struct JComp {
    id: u8,
    hs: usize,
    vs: usize,
    tq: usize,
    pw: usize,
    ph: usize,
    plane: Vec<i16>,
    /// progressive frames accumulate coefficients here (natural order, pre-dequantisation, one block per 8x8)
    coefs: Vec<i32>,
}

struct JFrame {
    w: usize,
    h: usize,
    comps: Vec<JComp>,
    hmax: usize,
    vmax: usize,
    progressive: bool,
}

/// The decoder state across markers: tables and the frame.
struct Jpeg {
    qt: [Option<[u16; 64]>; 4],
    dc: [Option<Huff>; 4],
    ac: [Option<Huff>; 4],
    frame: Option<JFrame>,
}

/// A block stopped mid-decode: restart the block, the scan ended, or the bits were bad.
enum BlockStop {
    Restart,
    Marker(u8),
    Bad(String),
}

/// Maps an entropy-stop into a block-stop.
fn block_stop(e: JStop) -> BlockStop {
    match e {
        JStop::End => BlockStop::Bad("jpeg: the entropy-coded data ended in the middle of a scan".to_string()),
        JStop::Marker(0xD0..=0xD7) => BlockStop::Restart,
        JStop::Marker(m) => BlockStop::Marker(m),
        JStop::Bad(s) => BlockStop::Bad(s),
    }
}

/// Decodes one block of the current scan from the entropy stream into a fresh 64-coefficient array (natural
/// order, not dequantised). Mirrors libjpeg's decode_mcu_{dc,ac}_{first,refine}: a baseline or first-pass block
/// takes the leading bits of each coefficient plus eob runs; a refinement scan adds one new or correction bit per
/// coefficient. src carries the previous scans' values for a refinement (zero elsewhere); the caller writes the
/// result back, so a restart can simply throw the partial block away and re-read it.
fn decode_block(
    rd: &mut JRead,
    dc_h: &Huff,
    ac_h: Option<&Huff>,
    prog: bool,
    ss: usize,
    se: usize,
    ah: usize,
    al: usize,
    src: &[i32],
    pred: &mut i32,
    eobrun: &mut usize,
) -> Result<[i32; 64], BlockStop> {
    let mut coefs = [0i32; 64];
    if prog && src.len() >= 64 {
        coefs.copy_from_slice(&src[..64]);
    }
    let bad = |m: &str| BlockStop::Bad(m.to_string());

    if ss == 0 {
        if ah == 0 {
            // figure F.2.2.1: the dc difference, the running prediction, then the successive-approximation shift
            let s = rd.decode_huff(dc_h).map_err(block_stop)? as u32;
            let diff = if s != 0 { huff_extend(rd.get_bits(s).map_err(block_stop)?, s) } else { 0 };
            // a real dc value fits in 12 bits; clamping the running predictor keeps a hostile stream from
            // overflowing the shift below
            *pred = (*pred + diff).clamp(-(1 << 17), 1 << 17);
            coefs[0] = *pred << al;
        } else {
            // a refinement adds one bit at position al of the two's-complement dc value
            if rd.get_bit().map_err(block_stop)? == 1 {
                coefs[0] |= 1 << al;
            }
        }
    }

    if se > 0 {
        let ac_h = match ac_h {
            Some(h) => h,
            None => return Err(bad("jpeg: an ac scan without an ac table")),
        };
        if ah == 0 && *eobrun > 0 {
            // a run of whole blocks of zeroes: this block contributes none and costs no bits
            *eobrun -= 1;
        } else if ah == 0 {
            // ac first: run length and magnitude size, then the magnitude bits
            let mut k = if ss == 0 { 1 } else { ss };
            while k <= se {
                let sym = rd.decode_huff(ac_h).map_err(block_stop)? as usize;
                let (r, s) = (sym >> 4, sym & 0x0F);
                if s != 0 {
                    k += r;
                    if k > se {
                        return Err(bad("jpeg: a coefficient run reaches past the end of the scan band"));
                    }
                    let v = huff_extend(rd.get_bits(s as u32).map_err(block_stop)?, s as u32) << al;
                    coefs[ZIGZAG[k]] = v;
                    k += 1;
                } else if r == 15 {
                    k += 16; // a run of 16 zeroes
                } else {
                    // an end of block: this block plus the next 2^r + extra - 1 blocks carry no more coefficients
                    *eobrun = (1usize << r) + rd.get_bits(r as u32).map_err(block_stop)? as usize - 1;
                    break;
                }
            }
        } else {
            // ac refine, mirroring decode_mcu_AC_refine: one new or correction bit per coefficient
            let p1 = 1i32 << al;
            let m1 = -(1i32 << al);
            let mut k = ss;
            if *eobrun == 0 {
                while k <= se {
                    let sym = rd.decode_huff(ac_h).map_err(block_stop)? as usize;
                    let (mut r, s) = (sym >> 4, sym & 0x0F);
                    let mut new = 0i32;
                    if s != 0 {
                        // a newly nonzero coefficient takes exactly one magnitude bit (its sign)
                        new = if rd.get_bit().map_err(block_stop)? == 1 { p1 } else { m1 };
                    } else if r != 15 {
                        *eobrun = (1usize << r) + rd.get_bits(r as u32).map_err(block_stop)? as usize;
                        break; // the rest of the block is handled by the eob logic below
                    } // else r == 15 and s == 0: a ZRL, a run of 16 positions with no new value
                    // advance over already-nonzero coefficients (reading their correction bits) and over
                    // still-zero ones until the run target
                    loop {
                        let c = &mut coefs[ZIGZAG[k]];
                        if *c != 0 {
                            if rd.get_bit().map_err(block_stop)? == 1 && *c & p1 == 0 {
                                *c += if *c >= 0 { p1 } else { m1 };
                            }
                        } else {
                            if r == 0 {
                                break;
                            }
                            r -= 1;
                        }
                        k += 1;
                        if k > se {
                            break;
                        }
                    }
                    if new != 0 && k <= se {
                        coefs[ZIGZAG[k]] = new;
                    }
                    // the for-loop step of decode_mcu_AC_refine: the target position is now consumed
                    k += 1;
                }
            }
            if *eobrun > 0 {
                // the block sits inside (or ends) an eob run: coefficients already nonzero still take a
                // correction bit, then one run entry is spent
                while k <= se {
                    let c = &mut coefs[ZIGZAG[k]];
                    if *c != 0 && rd.get_bit().map_err(block_stop)? == 1 && *c & p1 == 0 {
                        *c += if *c >= 0 { p1 } else { m1 };
                    }
                    k += 1;
                }
                *eobrun -= 1;
            }
        }
    }
    Ok(coefs)
}

/// Finds the first marker after the entropy data of a completed scan (fill and stuffed bytes in between are
/// noise). None means the stream simply ended; rd.pos lands past the marker either way.
fn end_of_scan(rd: &mut JRead) -> Option<u8> {
    let b = rd.b;
    let mut pos = rd.pos;
    while pos + 1 < b.len() {
        if b[pos] == 0xFF {
            let next = b[pos + 1];
            if next == 0x00 {
                pos += 2;
                continue;
            }
            if next == 0xFF {
                pos += 1;
                continue;
            }
            rd.pos = pos + 2;
            return Some(next);
        }
        pos += 1;
    }
    rd.pos = b.len();
    None
}

/// One 8x8 block: the direct idct by rows then columns with the integer constants, deterministic for every input.
/// The +-1 the fixed-point scaling introduces stays far inside the clamp to 0..255.
fn idct_block(c: &[i32; 64]) -> [i16; 64] {
    let mut t = [[0i32; 8]; 8];
    for i in 0..8 {
        t[i] = idct1d([
            c[i * 8],
            c[i * 8 + 1],
            c[i * 8 + 2],
            c[i * 8 + 3],
            c[i * 8 + 4],
            c[i * 8 + 5],
            c[i * 8 + 6],
            c[i * 8 + 7],
        ]);
    }
    let mut out = [0i16; 64];
    for j in 0..8 {
        let col = idct1d([t[0][j], t[1][j], t[2][j], t[3][j], t[4][j], t[5][j], t[6][j], t[7][j]]);
        for i in 0..8 {
            out[i * 8 + j] = col[i] as i16; // idct1d already clamps to the i16 range
        }
    }
    out
}

/// The 1d pass: x[i] = (sum_u T[u][i] * c[u] + 2^15) >> 16, clamped so the column pass cannot overflow i32.
fn idct1d(c: [i32; 8]) -> [i32; 8] {
    let mut out = [0i32; 8];
    for i in 0..8 {
        let mut acc = 0i64;
        for u in 0..8 {
            acc += IDCT_T[u][i] as i64 * c[u] as i64;
        }
        out[i] = ((acc + 32768) >> 16).clamp(-32768, 32767) as i32;
    }
    out
}

/// Turns the decoded planes into rgb: nearest sampling for components at lower factors, and the JFSS ycbcr -> rgb
/// conversion (R = Y + 1.402 (Cr-128), G = Y - 0.344136 (Cb-128) - 0.714136 (Cr-128), B = Y + 1.772 (Cb-128))
/// with those coefficients as 2^16 fixed point (91882, 22554, 46802, 116130: the rounded forms libjpeg uses),
/// then clamped to 0..255.
fn jpeg_to_rgb(frame: &JFrame) -> Vec<u8> {
    let (w, h) = (frame.w, frame.h);
    let mut rgb = vec![0u8; w * h * 3];
    let sample = |c: &JComp, x: usize, y: usize| -> i32 {
        c.plane[(y * c.vs / frame.vmax).min(c.ph - 1) * c.pw + (x * c.hs / frame.hmax).min(c.pw - 1)] as i32
    };
    if frame.comps.len() == 1 {
        let c = &frame.comps[0];
        for y in 0..h {
            for x in 0..w {
                let v = sample(c, x, y).clamp(0, 255) as u8;
                let at = (y * w + x) * 3;
                rgb[at] = v;
                rgb[at + 1] = v;
                rgb[at + 2] = v;
            }
        }
        return rgb;
    }
    let (cy, cb, cr) = (&frame.comps[0], &frame.comps[1], &frame.comps[2]);
    for y in 0..h {
        for x in 0..w {
            let yy = sample(cy, x, y);
            let b = sample(cb, x, y) - 128;
            let r = sample(cr, x, y) - 128;
            let rr = yy + ((91882 * r + 32768) >> 16);
            let gg = yy - ((22554 * b + 46802 * r + 32768) >> 16);
            let bb = yy + ((116130 * b + 32768) >> 16);
            let at = (y * w + x) * 3;
            rgb[at] = rr.clamp(0, 255) as u8;
            rgb[at + 1] = gg.clamp(0, 255) as u8;
            rgb[at + 2] = bb.clamp(0, 255) as u8;
        }
    }
    rgb
}

/// Reads a segment length and hands back its payload.
fn segment<'b>(b: &'b [u8], pos: &mut usize) -> Result<&'b [u8], String> {
    if *pos + 2 > b.len() {
        return Err("jpeg: the file ends before a segment length".to_string());
    }
    let len = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as usize;
    if len < 2 || *pos + len > b.len() {
        return Err(format!("jpeg: a segment at byte {pos} declares length {len}, past the file end"));
    }
    *pos += 2;
    let data = &b[*pos..*pos + len - 2];
    *pos += len - 2;
    Ok(data)
}

impl Jpeg {
    fn parse_dht(&mut self, data: &[u8]) -> Result<(), String> {
        let mut at = 0usize;
        while at < data.len() {
            if at + 17 > data.len() {
                return Err("jpeg: a dht table header is cut short".to_string());
            }
            let class = data[at] >> 4;
            let id = (data[at] & 0x0F) as usize;
            if class > 1 || id > 3 {
                return Err(format!("jpeg: a dht table with class {class} id {id} (only DC/AC ids 0..3 exist)"));
            }
            let mut counts = [0u8; 17];
            let mut total = 0usize;
            for l in 1..=16 {
                counts[l] = data[at + l];
                total += data[at + l] as usize;
            }
            if at + 17 + total > data.len() {
                return Err("jpeg: a dht table is cut short".to_string());
            }
            // expand the bit counts into per-symbol code lengths: jpeg codes are canonical, so the lengths
            // alone define the table, and the symbol list has exactly total entries
            let mut lens: Vec<u8> = Vec::with_capacity(total);
            for l in 1..=16usize {
                for _ in 0..counts[l] {
                    lens.push(l as u8);
                }
            }
            let mut h = huff_build(&lens).map_err(|e| format!("jpeg: bad huffman table: {e}"))?;
            // huff_build hands back positions in the vals list; jpeg needs the actual run/size bytes, so
            // translate every position through vals (the dc table happens to be identity, the ac one is not)
            for s in h.symbols.iter_mut() {
                *s = data[at + 17 + *s as usize] as u16;
            }
            if class == 0 {
                self.dc[id] = Some(h);
            } else {
                self.ac[id] = Some(h);
            }
            at += 17 + total;
        }
        Ok(())
    }

    fn parse_dqt(&mut self, data: &[u8]) -> Result<(), String> {
        let mut at = 0usize;
        while at < data.len() {
            let pq = data[at] >> 4;
            let tq = (data[at] & 0x0F) as usize;
            if tq > 3 {
                return Err(format!("jpeg: a quant table id {tq} above 3"));
            }
            at += 1;
            let bytes = if pq == 0 {
                64
            } else if pq == 1 {
                128
            } else {
                return Err(format!("jpeg: quant table precision {pq} is not 8 or 16 bit"));
            };
            if at + bytes > data.len() {
                return Err("jpeg: a quant table is cut short".to_string());
            }
            let mut q = [0u16; 64];
            for v in q.iter_mut() {
                if pq == 0 {
                    *v = data[at] as u16;
                    at += 1;
                } else {
                    *v = u16::from_be_bytes([data[at], data[at + 1]]);
                    at += 2;
                }
                if *v == 0 {
                    return Err("jpeg: a quant table entry of zero".to_string());
                }
            }
            self.qt[tq] = Some(q); // the values arrive in zigzag order, so they are kept that way
        }
        Ok(())
    }

    fn parse_sof(&mut self, marker: u8, data: &[u8]) -> Result<(), String> {
        match marker {
            0xC0..=0xC2 => {}
            0xC3 | 0xC7 | 0xCB | 0xCF => {
                return Err("jpeg: lossless jpeg (SOF3/7/B/F) is not supported".to_string());
            }
            _ => {
                return Err(format!(
                    "jpeg: start-of-frame marker 0x{marker:02X} names arithmetic coding, which is not supported"
                ));
            }
        }
        if data.len() < 8 {
            return Err("jpeg: a sof segment is cut short".to_string());
        }
        if self.frame.is_some() {
            return Err("jpeg: more than one frame in the file".to_string());
        }
        if data[0] != 8 {
            return Err(format!("jpeg: sample precision {} bits is not supported (8 bit only)", data[0]));
        }
        let h = u16::from_be_bytes([data[1], data[2]]) as usize;
        let w = u16::from_be_bytes([data[3], data[4]]) as usize;
        if w == 0 || h == 0 {
            return Err(format!("jpeg: zero-sized frame {w}x{h}"));
        }
        if (w as u64) * (h as u64) > MAX_PIXELS {
            return Err(format!("jpeg: {} pixels is above the {MAX_PIXELS} pixel cap", w as u64 * h as u64));
        }
        let nc = data[5] as usize;
        if nc != 1 && nc != 3 {
            return Err(format!(
                "jpeg: {nc} colour components: only grayscale (1) and YCbCr (3) are read, not CMYK or others"
            ));
        }
        if data.len() < 6 + 3 * nc {
            return Err("jpeg: a sof segment is cut short inside its components".to_string());
        }
        let mut specs = Vec::new();
        let (mut hmax, mut vmax) = (1usize, 1usize);
        for c in 0..nc {
            let id = data[6 + 3 * c];
            let hs = (data[7 + 3 * c] >> 4) as usize;
            let vs = (data[7 + 3 * c] & 0x0F) as usize;
            let tq = data[8 + 3 * c] as usize;
            if hs == 0 || hs > 4 || vs == 0 || vs > 4 {
                return Err(format!("jpeg: sampling factors {hs}x{vs} are outside 1..4"));
            }
            hmax = hmax.max(hs);
            vmax = vmax.max(vs);
            specs.push((id, hs, vs, tq));
        }
        let mut frame = JFrame { w, h, comps: Vec::new(), hmax, vmax, progressive: marker == 0xC2 };
        for (id, hs, vs, tq) in specs {
            let pw = w.div_ceil(hmax * 8) * hs * 8;
            let ph = h.div_ceil(vmax * 8) * vs * 8;
            frame.comps.push(JComp { id, hs, vs, tq, pw, ph, plane: vec![0; pw * ph], coefs: Vec::new() });
        }
        self.frame = Some(frame);
        Ok(())
    }

    fn parse_adobe(&self, data: &[u8]) -> Result<(), String> {
        // an Adobe APP14 names its colourspace: 0 is CMYK, 2 is pure RGB; neither is the YCbCr this decodes
        if data.len() >= 6 && &data[0..5] == b"Adobe" {
            match data[5] {
                0 => return Err("jpeg: an Adobe APP14 declares CMYK, which is not read".to_string()),
                2 => return Err("jpeg: an Adobe APP14 declares plain RGB, not YCbCr".to_string()),
                _ => {}
            }
        }
        Ok(())
    }

    /// Decodes one entropy-coded scan. rd sits inside the entropy data; the marker that ended the scan comes
    /// back (rd.pos past it) or None when the stream just stopped. Mirrors libjpeg's scan drivers: every block
    /// of every mcu in raster order, and a restart marker resets the predictors and the eob run so the current
    /// block re-reads.
    fn scan(&mut self, rd: &mut JRead, sos: &[u8]) -> Result<Option<u8>, String> {
        // a new scan starts on a byte boundary: any bits left in the buffer are the previous scan's
        // end-of-segment padding (libjpeg's start_pass does the same)
        rd.bitbuf = 0;
        rd.bitcnt = 0;
        if sos.is_empty() {
            return Err("jpeg: an empty sos segment".to_string());
        }
        let ns = sos[0] as usize;
        if ns == 0 || sos.len() < 1 + 2 * ns + 3 {
            return Err("jpeg: an sos segment is cut short".to_string());
        }
        let ss = sos[1 + 2 * ns] as usize;
        let se = sos[2 + 2 * ns] as usize;
        let ah = (sos[3 + 2 * ns] >> 4) as usize;
        let al = (sos[3 + 2 * ns] & 0x0F) as usize;

        // the validation libjpeg's start_pass_phuff_decoder runs, as errors
        if ss == 0 && se != 0 && se != 63 {
            return Err(format!("jpeg: a scan starting at band 0 ends at {se}, only 0 (dc) or 63 (full) is legal"));
        }
        if ss > 0 && (ss > se || se >= 64) {
            return Err(format!("jpeg: an ac scan covers bands {ss}..{se}, which is not a legal range"));
        }
        if ss > 0 && ns != 1 {
            return Err(format!("jpeg: an ac scan covers {ns} components, only one is allowed"));
        }
        if ah > 0 && al != ah - 1 {
            return Err(format!(
                "jpeg: a successive-approximation scan named Ah {ah} with Al {al} instead of {}",
                ah - 1
            ));
        }
        if al > 13 {
            return Err(format!("jpeg: Al {al} is above 13"));
        }

        // the scan's plain parameters, gathered before the hot loop borrows the frame mutably
        struct ScanComp {
            ci: usize,
            hs: usize,
            vs: usize,
            td: usize,
            ta: usize,
            tq: usize,
        }
        let (progressive, comps_meta, hmax, vmax, fw, fh) = match &self.frame {
            None => return Err("jpeg: a scan before any frame marker".to_string()),
            Some(f) => {
                if !f.progressive && !(ss == 0 && se == 63 && ah == 0) {
                    return Err(format!("jpeg: a baseline frame carries a spectral-selection scan {ss}..{se}"));
                }
                let mut metas = Vec::new();
                for k in 0..ns {
                    let id = sos[1 + 2 * k];
                    let td = (sos[2 + 2 * k] >> 4) as usize;
                    let ta = (sos[2 + 2 * k] & 0x0F) as usize;
                    if td > 3 || ta > 3 {
                        return Err(format!("jpeg: a scan names huffman table ids {td}/{ta} above 3"));
                    }
                    let ci =
                        f.comps.iter().position(|c| c.id == id).ok_or_else(|| {
                            format!("jpeg: a scan names component {id}, which the frame never declared")
                        })?;
                    metas.push(ScanComp { ci, hs: f.comps[ci].hs, vs: f.comps[ci].vs, td, ta, tq: f.comps[ci].tq });
                }
                (f.progressive, metas, f.hmax, f.vmax, f.w, f.h)
            }
        };
        for m in &comps_meta {
            if self.dc[m.td].is_none() {
                return Err(format!("jpeg: the scan uses dc table {}, which was never defined", m.td));
            }
            if se > 0 && self.ac[m.ta].is_none() {
                return Err(format!("jpeg: the scan uses ac table {}, which was never defined", m.ta));
            }
            if self.qt[m.tq].is_none() {
                return Err(format!("jpeg: component {} names quant table {}, which was never defined", m.ci, m.tq));
            }
        }

        let mcu_cols = fw.div_ceil(hmax * 8);
        let mcu_rows = fh.div_ceil(vmax * 8);
        let n_mcu = mcu_cols * mcu_rows;

        // progressive frames need their coefficient arrays before any scan writes them
        if progressive && let Some(frame) = self.frame.as_mut() {
            for c in frame.comps.iter_mut() {
                if c.coefs.is_empty() {
                    c.coefs = vec![0i32; mcu_cols * mcu_rows * c.hs * c.vs * 64];
                }
            }
        }

        let mut pred = vec![0i32; comps_meta.len()];
        let mut eobrun = 0usize;
        let mut remaining = 0usize;
        for m in &comps_meta {
            remaining += n_mcu * m.hs * m.vs;
        }
        // split the tables and the frame so the loop can read the tables while writing the frame
        let Jpeg { qt, dc, ac, frame } = self;
        let frame = match frame.as_mut() {
            Some(f) => f,
            None => return Err("jpeg: a scan before any frame marker".to_string()),
        };
        // blocks of one component live on a grid of mcu_cols * hs columns (the padded plane is pw = that * 8)
        let mut mcu_done = 0usize;
        while mcu_done < n_mcu {
            let (mx, my) = (mcu_done % mcu_cols, mcu_done / mcu_cols);
            for (k, m) in comps_meta.iter().enumerate() {
                let dc_h = match &dc[m.td] {
                    Some(h) => h,
                    None => return Err("jpeg: the dc table vanished mid-scan".to_string()),
                };
                let ac_h = ac[m.ta].as_ref();
                let comp = &mut frame.comps[m.ci];
                let (chs, cvs, cpw, cph) = (comp.hs, comp.vs, comp.pw, comp.ph);
                let (coefs, plane) = (&mut comp.coefs, &mut comp.plane);
                for blk in 0..chs * cvs {
                    let (bx, by) = (blk % chs, blk / chs);
                    let nbi = (my * cvs + by) * (mcu_cols * chs) + mx * chs + bx;
                    let src64: &[i32] = if progressive { &coefs[nbi * 64..nbi * 64 + 64] } else { &[0i32; 64] };
                    let (row, col) = ((my * cvs + by) * 8, (mx * chs + bx) * 8);
                    let decoded = loop {
                        match decode_block(
                            rd,
                            dc_h,
                            ac_h,
                            progressive,
                            ss,
                            se,
                            ah,
                            al,
                            src64,
                            &mut pred[k],
                            &mut eobrun,
                        ) {
                            Ok(c) => break c,
                            Err(BlockStop::Restart) => {
                                // a restart marker: predictors, the eob run and the bit buffer reset (the
                                // bits left after the last block are padding); the partial block was never
                                // written back, so it simply re-reads from clean state
                                for p in pred.iter_mut() {
                                    *p = 0;
                                }
                                eobrun = 0;
                                rd.bitbuf = 0;
                                rd.bitcnt = 0;
                            }
                            Err(BlockStop::Marker(mk)) => {
                                if remaining == 0 {
                                    return Ok(Some(mk));
                                }
                                return Err(format!(
                                    "jpeg: marker 0x{mk:02X} ended the scan with {remaining} blocks still missing"
                                ));
                            }
                            Err(BlockStop::Bad(s)) => return Err(s),
                        }
                    };
                    remaining -= 1;
                    if progressive {
                        coefs[nbi * 64..nbi * 64 + 64].copy_from_slice(&decoded);
                    } else {
                        // baseline: dequantise (the tables are in zigzag order) and transform into the plane now
                        let q = match &qt[m.tq] {
                            Some(q) => *q,
                            None => return Err("jpeg: the quant table vanished mid-scan".to_string()),
                        };
                        let mut blk64 = [0i32; 64];
                        for z in 0..64 {
                            blk64[ZIGZAG[z]] = (decoded[ZIGZAG[z]] as i64 * q[z] as i64).clamp(-32768, 32767) as i32;
                        }
                        let px = idct_block(&blk64);
                        for y in 0..8 {
                            let py = row + y;
                            if py >= cph {
                                break;
                            }
                            for x in 0..8 {
                                let pxx = col + x;
                                if pxx < cpw {
                                    // the level shift back: baseline samples are stored centered on zero,
                                    // +128 brings them to the 0..255 the conversion expects
                                    plane[py * cpw + pxx] = px[y * 8 + x] + 128;
                                }
                            }
                        }
                    }
                }
            }
            mcu_done += 1;
        }
        if remaining != 0 {
            return Err("jpeg: the scan finished its mcus with blocks unaccounted".to_string());
        }
        // the scan wrote every block; whatever marker follows just closes the segment
        Ok(end_of_scan(rd))
    }
}

/// Decodes a jpeg: baseline sequential (SOF0/SOF1) and progressive (SOF2), 8-bit, grayscale or YCbCr, any
/// sampling factors, huffman coding, restart markers; CMYK, arithmetic coding, 12-bit and lossless are an Err
/// that names the reason.
fn jpeg_decode(b: &[u8]) -> Result<Pixmap, String> {
    if b.len() < 2 {
        return Err("jpeg: the file is shorter than a soi marker".to_string());
    }
    let mut j = Jpeg { qt: [const { None }; 4], dc: [const { None }; 4], ac: [const { None }; 4], frame: None };
    let mut rd = JRead { b, pos: 2, bitbuf: 0, bitcnt: 0 };
    let mut pos = 2usize;
    let mut saw_eoi = false;
    let mut pending: Option<u8> = None;
    loop {
        let marker = match pending.take() {
            Some(m) => m,
            None => {
                // fill bytes (FF FF) are legal noise; every segment starts at FF xx
                while pos + 1 < b.len() && b[pos] == 0xFF && b[pos + 1] == 0xFF {
                    pos += 1;
                }
                if pos + 1 >= b.len() || b[pos] != 0xFF {
                    break;
                }
                let m = b[pos + 1];
                pos += 2;
                m
            }
        };
        match marker {
            0xD9 => {
                saw_eoi = true;
                break;
            }
            0xC4 => {
                let seg = segment(b, &mut pos)?;
                j.parse_dht(seg)?;
            }
            0xDB => {
                let seg = segment(b, &mut pos)?;
                j.parse_dqt(seg)?;
            }
            0xDD => {
                let seg = segment(b, &mut pos)?;
                if seg.len() != 2 {
                    return Err("jpeg: a dri segment must hold its 16-bit interval".to_string());
                }
                // the restart interval itself needs no state: restart markers are handled where they are read
            }
            0xC0..=0xCF => {
                let seg = segment(b, &mut pos)?;
                j.parse_sof(marker, seg)?;
            }
            0xEE => {
                let seg = segment(b, &mut pos)?;
                j.parse_adobe(seg)?;
            }
            0xD8 => return Err("jpeg: an soi marker in the middle of the file".to_string()),
            0xD0..=0xD7 => return Err("jpeg: a restart marker outside any scan".to_string()),
            0xDA => {
                let seg = segment(b, &mut pos)?.to_vec();
                // a new scan starts on a byte boundary: libjpeg's start_pass resets the bit buffer,
                // and the padding bits left over from the previous scan's last block must not leak in
                rd.pos = pos;
                rd.bitbuf = 0;
                rd.bitcnt = 0;
                let end = j.scan(&mut rd, &seg)?;
                pos = rd.pos;
                pending = end;
            }
            0xE0..=0xEF | 0xFE => {
                let _ = segment(b, &mut pos)?; // APPn and COM are skipped
            }
            _ => return Err(format!("jpeg: unsupported marker 0x{marker:02X}")),
        }
    }
    if !saw_eoi {
        return Err("jpeg: the file ends without an eoi marker".to_string());
    }
    let mut frame = j.frame.take().ok_or("jpeg: the file has no start-of-frame marker".to_string())?;
    if frame.progressive {
        // every scan wrote coefficients; dequantise and transform them into the planes now. the block rows sit
        // on the padded grid: pw / 8 blocks per row
        for c in frame.comps.iter_mut() {
            let q = match j.qt[c.tq] {
                Some(q) => q,
                None => return Err(format!("jpeg: progressive component {} needs quant table {}", c.id, c.tq)),
            };
            let blocks_w = c.pw / 8;
            for bi in 0..c.coefs.len() / 64 {
                let mut blk = [0i32; 64];
                for z in 0..64 {
                    blk[ZIGZAG[z]] = (c.coefs[bi * 64 + ZIGZAG[z]] as i64 * q[z] as i64).clamp(-32768, 32767) as i32;
                }
                let px = idct_block(&blk);
                let (row, col) = ((bi / blocks_w) * 8, (bi % blocks_w) * 8);
                for y in 0..8 {
                    let py = row + y;
                    if py >= c.ph {
                        break;
                    }
                    for x in 0..8 {
                        let pxx = col + x;
                        if pxx < c.pw {
                            c.plane[py * c.pw + pxx] = px[y * 8 + x] + 128; // the same +128 level shift
                        }
                    }
                }
            }
        }
    }
    Ok(Pixmap { w: frame.w, h: frame.h, rgb: jpeg_to_rgb(&frame) })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAY8: &[u8] = include_bytes!("fixtures/png-gray8.png");
    const RGB8: &[u8] = include_bytes!("fixtures/png-rgb8.png");
    const RGBA8: &[u8] = include_bytes!("fixtures/png-rgba8.png");
    const PAL8: &[u8] = include_bytes!("fixtures/png-pal8.png");
    const RGB8_2IDAT: &[u8] = include_bytes!("fixtures/png-rgb8-2idat.png");
    const GRAY16: &[u8] = include_bytes!("fixtures/png-gray16.png");
    const RGB16: &[u8] = include_bytes!("fixtures/png-rgb16.png");
    const RGBA16: &[u8] = include_bytes!("fixtures/png-rgba16.png");

    const BAD_INTERLACED: &[u8] = include_bytes!("fixtures/png-bad-interlaced.png");
    const BAD_GRAYA: &[u8] = include_bytes!("fixtures/png-bad-graya.png");
    const BAD_PAL_TRNS: &[u8] = include_bytes!("fixtures/png-bad-pal-trns.png");
    const BAD_PAL16: &[u8] = include_bytes!("fixtures/png-bad-pal16.png");
    const BAD_DEPTH4: &[u8] = include_bytes!("fixtures/png-bad-depth4.png");
    const BAD_ZLIB: &[u8] = include_bytes!("fixtures/png-bad-zlib.png");

    /// 32 x 32 white, written by Pillow: the filtered rows repeat every 97 bytes, so the compressor covers them with
    /// the longest match deflate has.
    const LONG_RUN: &[u8] = include_bytes!("fixtures/png-long-run.png");

    /// A zlib stream over runs of 80, 130, 200 and 250 identical bytes plus one 400 byte block written twice, made by
    /// Python's zlib at level 9: deflate puts those matches on length codes 277, 280, 281, 283, 284 and 285, which no
    /// png fixture in this directory ever reaches.
    const LONG_MATCHES: &[u8] = include_bytes!("fixtures/deflate-long-matches.zlib");

    /// The bytes LONG_MATCHES inflates to, rebuilt here so the fixture is checked against the spec of its content
    /// rather than against a second copy of the same file.
    fn long_match_payload() -> Vec<u8> {
        let block: Vec<u8> = (0..400u32).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let mut out: Vec<u8> = Vec::new();
        for (byte, run) in [(0x11u8, 3usize), (b'A', 80), (b'B', 130), (b'C', 200), (b'D', 250)] {
            out.extend(std::iter::repeat_n(byte, run));
        }
        out.extend_from_slice(&block);
        out.extend_from_slice(&block);
        out
    }

    fn check(bytes: &[u8], w: usize, h: usize, want: &[u8]) {
        let pm = decode(bytes).expect("fixture decodes");
        assert_eq!((pm.w, pm.h), (w, h));
        assert_eq!(pm.rgb.len(), w * h * 3);
        assert_eq!(&pm.rgb[..], want);
    }

    // the reference pixels below were computed in python from the pixel grids the fixtures were built from
    const GRAY8_EXPECT: &[u8] = &[
        0, 0, 0, 23, 23, 23, 46, 46, 46, 69, 69, 69, 92, 92, 92, 57, 57, 57, 80, 80, 80, 103, 103, 103, 126, 126, 126,
        149, 149, 149, 114, 114, 114, 137, 137, 137, 160, 160, 160, 183, 183, 183, 206, 206, 206, 171, 171, 171, 194,
        194, 194, 217, 217, 217, 240, 240, 240, 7, 7, 7, 228, 228, 228, 251, 251, 251, 18, 18, 18, 41, 41, 41, 64, 64,
        64,
    ];
    const RGB8_EXPECT: &[u8] = &[
        0, 0, 9, 77, 13, 160, 154, 26, 55, 231, 39, 206, 52, 52, 101, 31, 122, 14, 108, 135, 165, 185, 148, 60, 6, 161,
        211, 83, 174, 106, 62, 244, 19, 139, 1, 170, 216, 14, 65, 37, 27, 216, 114, 40, 111, 93, 110, 24, 170, 123,
        175, 247, 136, 70, 68, 149, 221, 145, 162, 116, 124, 232, 29, 201, 245, 180, 22, 2, 75, 99, 15, 226, 176, 28,
        121,
    ];
    const RGBA8_EXPECT: &[u8] = &[
        200, 3, 0, 160, 102, 5, 120, 201, 10, 80, 44, 15, 40, 143, 20, 177, 14, 88, 137, 113, 93, 97, 212, 98, 57, 55,
        103, 17, 154, 108, 154, 25, 176, 114, 124, 181, 74, 223, 186, 34, 66, 191, 250, 165, 196, 131, 36, 8, 91, 135,
        13, 51, 234, 18, 11, 77, 23, 227, 176, 28, 108, 47, 96, 68, 146, 101, 28, 245, 106, 244, 88, 111, 204, 187,
        116,
    ];
    const PAL8_EXPECT: &[u8] = &[
        255, 0, 0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 0, 255, 0, 255, 0, 255, 255, 0, 17, 34, 51, 0, 255, 0, 255,
        255, 0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 17, 34, 51, 0, 255, 0, 255,
        255, 0, 17, 34, 51, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 255, 0, 0,
    ];
    const RGB8_2IDAT_EXPECT: &[u8] = &[
        0, 0, 21, 12, 7, 161, 24, 14, 45, 36, 21, 185, 48, 28, 69, 9, 61, 24, 21, 68, 164, 33, 75, 48, 45, 82, 188, 57,
        89, 72, 18, 122, 27, 30, 129, 167, 42, 136, 51, 54, 143, 191, 66, 150, 75, 27, 183, 30, 39, 190, 170, 51, 197,
        54, 63, 204, 194, 75, 211, 78, 36, 244, 33, 48, 251, 173, 60, 2, 57, 72, 9, 197, 84, 16, 81,
    ];
    const GRAY16_EXPECT: &[u8] = &[18, 18, 18, 127, 127, 127, 255, 255, 255, 0, 0, 0];
    const RGB16_EXPECT: &[u8] = &[17, 51, 85, 119, 153, 187, 221, 1, 19, 69, 103, 137];
    const RGBA16_EXPECT: &[u8] = &[254, 186, 118, 1, 69, 137, 17, 34, 51, 85, 102, 119];

    #[test]
    fn png_colour_types_and_filters() {
        check(GRAY8, 5, 5, GRAY8_EXPECT);
        check(RGB8, 5, 5, RGB8_EXPECT);
        check(RGBA8, 5, 5, RGBA8_EXPECT);
        check(PAL8, 5, 5, PAL8_EXPECT);
        check(RGB8_2IDAT, 5, 5, RGB8_2IDAT_EXPECT);
        check(GRAY16, 2, 2, GRAY16_EXPECT);
        check(RGB16, 2, 2, RGB16_EXPECT);
        check(RGBA16, 2, 2, RGBA16_EXPECT);
    }

    /// Rows that repeat are covered by deflate's longest match: code 285, a whole 258 bytes, no extra bits. The length
    /// table read that code as 115, which puts every symbol after it out of step, so a PNG of any real size failed with
    /// "the deflate match reaches before the start of the output" while the 5 x 5 fixtures above — whose streams are
    /// literals only — passed.
    #[test]
    fn a_png_of_repeating_rows_uses_the_whole_258_match() {
        check(LONG_RUN, 32, 32, &vec![255u8; 32 * 32 * 3]);
    }

    /// Matches in the 70..258 byte range decode to their full length. The small png fixtures here are literals-only and
    /// the row-repeat fixture above only asks codes 272, 273, 278 and 285, so codes 274 to 277 and 279 to 284 stay
    /// untouched: with those bases one extra-bit span too small the fixture inflates short and this test fails.
    #[test]
    fn a_long_match_across_the_whole_length_table_decodes() {
        let want = long_match_payload();
        let got = inflate(LONG_MATCHES, want.len()).expect("the long-match fixture inflates");
        assert_eq!(got.len(), want.len(), "the fixture inflated to a different length");
        assert_eq!(&got[..], &want[..], "the fixture inflated to different bytes");
    }

    /// The same bug pinned without a stream: a code's base has to be the previous base plus the previous code's whole
    /// extra-bit span, so the gap doubles whenever the extra bits do. Code 284 is the one place the spec breaks that,
    /// because its 5 bits would reach 259 while a match stops at 258 and code 285 is exactly that length.
    #[test]
    fn the_length_and_distance_bases_cover_their_extra_bit_spans() {
        for i in 0..27 {
            assert_eq!(LEN_BASE[i] + (1 << LEN_EXTRA[i]), LEN_BASE[i + 1], "length code {}", 257 + i);
        }
        assert_eq!(LEN_BASE[27] + (1 << LEN_EXTRA[27]), 259, "length code 284 is capped by the 258 byte match");
        assert_eq!(LEN_BASE[28], 258, "length code 285 is the whole match");
        assert_eq!(LEN_EXTRA[28], 0, "length code 285 carries no extra bits");
        for i in 0..29 {
            assert_eq!(DIST_BASE[i] + (1 << DIST_EXTRA[i]), DIST_BASE[i + 1], "distance code {}", i);
        }
    }

    #[test]
    fn png_rejects_bad_data() {
        // a flipped idat byte breaks the chunk crc: an Err, not a panic
        let mut bad = RGB8.to_vec();
        bad[50] ^= 0xFF;
        assert!(decode(&bad).is_err());
        // cut in the middle of a chunk
        assert!(decode(&RGB8[..60]).is_err());
        // a signature with no IHDR
        assert!(decode(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]).is_err());
        // the fixture files that declare something this decoder does not read
        assert!(decode(BAD_INTERLACED).is_err());
        assert!(decode(BAD_GRAYA).is_err());
        assert!(decode(BAD_PAL_TRNS).is_err());
        assert!(decode(BAD_PAL16).is_err());
        assert!(decode(BAD_DEPTH4).is_err());
        assert!(decode(BAD_ZLIB).is_err());
    }

    /// 640x488 baseline 4:2:0 jpeg with restart intervals, from llama.cpp's `tools/mtmd/test-1.jpeg` (MIT), plus the
    /// smaller files here: those were written out with python's PIL and zlib, and the numbers the tests check against
    /// are the ones PIL reads from the same bytes.
    const JPEG_TEST1: &[u8] = include_bytes!("fixtures/test-1.jpeg");
    const JPEG_GRAY: &[u8] = include_bytes!("fixtures/jpeg-gray.jpg");
    const JPEG_420: &[u8] = include_bytes!("fixtures/jpeg-420.jpg");
    const JPEG_444: &[u8] = include_bytes!("fixtures/jpeg-444.jpg");
    const JPEG_PROG: &[u8] = include_bytes!("fixtures/jpeg-prog.jpg");

    fn channel_means(pm: &Pixmap) -> (f64, f64, f64) {
        let n = (pm.w * pm.h) as f64;
        let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
        for px in pm.rgb.chunks_exact(3) {
            r += px[0] as f64;
            g += px[1] as f64;
            b += px[2] as f64;
        }
        (r / n, g / n, b / n)
    }

    fn near_means(pm: &Pixmap, want: (f64, f64, f64), tol: f64) {
        let got = channel_means(pm);
        let got = [got.0, got.1, got.2];
        let want = [want.0, want.1, want.2];
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() <= tol, "mean {c}: got {}, python/pil says {}", got[c], want[c]);
        }
    }

    /// test-1.jpeg: a 640x488 4:2:0 baseline jpeg with a restart interval of 40. the channel means python's PIL
    /// computes on the same file: 170.8733 162.6627 159.2626, allowed +-2 (the integer idct moves single pixels
    /// by about a unit, but the mean over 312k pixels barely shifts).
    #[test]
    fn jpeg_test1() {
        let pm = decode(JPEG_TEST1).expect("test-1 decodes");
        assert_eq!((pm.w, pm.h), (640, 488));
        near_means(&pm, (170.8733, 162.6627, 159.2626), 2.0);
    }

    /// the pil-generated fixtures: gray 127.7852 x3, 4:2:0 127.3919 157.0160 136.7197, 4:4:4 127.5166 156.9492
    /// 137.7422, progressive 4:2:0 with restarts 127.2298 156.9398 138.6823.
    #[test]
    fn jpeg_generated_variants() {
        let pm = decode(JPEG_GRAY).expect("gray decodes");
        assert_eq!((pm.w, pm.h), (64, 48));
        near_means(&pm, (127.7852, 127.7852, 127.7852), 2.0);
        let pm = decode(JPEG_420).expect("420 decodes");
        assert_eq!((pm.w, pm.h), (64, 48));
        near_means(&pm, (127.3919, 157.0160, 136.7197), 2.0);
        let pm = decode(JPEG_444).expect("444 decodes");
        assert_eq!((pm.w, pm.h), (64, 48));
        near_means(&pm, (127.5166, 156.9492, 137.7422), 2.0);
        let pm = decode(JPEG_PROG).expect("progressive decodes");
        assert_eq!((pm.w, pm.h), (64, 48));
        near_means(&pm, (127.2298, 156.9398, 138.6823), 2.0);
    }

    #[test]
    fn jpeg_rejects_bad_data() {
        // cut in the middle of the scan data: no eoi, an Err rather than a hang or a panic
        assert!(decode(&JPEG_420[..600]).is_err());
        // hand-built frames naming markers this decoder does not read
        let mut lossless = vec![0xFF, 0xC3, 0x00, 0x0A, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x11, 0x00];
        lossless.extend([0xFF, 0xD9]);
        assert!(decode(&lossless).is_err());
        let mut arith = vec![0xFF, 0xC9, 0x00, 0x0A, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x11, 0x00];
        arith.extend([0xFF, 0xD9]);
        assert!(decode(&arith).is_err());
        // 12-bit precision (the sof marker itself is fine, the precision byte is not)
        let mut wide = vec![0xFF, 0xC2, 0x00, 0x0A, 0x0C, 0x00, 0x01, 0x00, 0x01, 0x01, 0x11, 0x00];
        wide.extend([0xFF, 0xD9]);
        assert!(decode(&wide).is_err());
        // four components (CMYK)
        let mut cmyk = vec![0xFF, 0xC0, 0x00, 0x14, 0x08, 0x00, 0x01, 0x00, 0x01, 0x04, 0x01, 0x11, 0x00];
        cmyk.extend([0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0x04, 0x11, 0x01]);
        cmyk.extend([0xFF, 0xD9]);
        assert!(decode(&cmyk).is_err());
        // neither magic
        assert!(decode(b"hello world, not an image").is_err());
    }

    /// resize numbers from python PIL. the 2x2 (10,200,40 / 200,40,190 / 40,90,250 / 250,10,5) to 1x1: pil gives
    /// (125,85,122) for both bilinear and bicubic; this port keeps the intermediate in f32 instead of pillow's
    /// rounded u8, which lands one lower on the blue channel (125,85,121), inside the +-1 the tests allow.
    #[test]
    fn resize_2x2_to_1x1() {
        let src = Pixmap { w: 2, h: 2, rgb: vec![10, 200, 40, 200, 40, 190, 40, 90, 250, 250, 10, 5] };
        for algo in [Resize::Bilinear, Resize::Bicubic] {
            let out = src.resize(1, 1, algo);
            assert_eq!((out.w, out.h), (1, 1));
            for c in 0..3 {
                let pil = [125u8, 85, 122][c] as i32;
                assert!((out.rgb[c] as i32 - pil).abs() <= 1, "{algo:?} channel {c}: got {}", out.rgb[c]);
            }
        }
    }

    /// the 64x64 gradient (r = 4x mod 256, g = 4y mod 256, b = 2(x+y) mod 256) down to 33x33. PIL gives mean
    /// (126,126,126) for both filters and these (x, y) samples: bilinear (0,0)=(3,3,2), (32,0)=(249,3,126),
    /// (0,32)=(3,249,126), (32,32)=(249,249,250), (16,16)=(126,126,126), (24,8)=(188,64,126); bicubic
    /// (0,0)=(2,2,2), (32,0)=(250,2,126), (0,32)=(2,250,126), (32,32)=(250,250,250), (16,16)=(126,126,126),
    /// (24,8)=(188,64,126). tolerance +-1 for the f32 intermediate against pillow's fixed-point u8 passes.
    #[test]
    fn resize_gradient() {
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                rgb.push((x * 4 % 256) as u8);
                rgb.push((y * 4 % 256) as u8);
                rgb.push(((x + y) * 2 % 256) as u8);
            }
        }
        let src = Pixmap { w: 64, h: 64, rgb };
        for (ai, algo) in [Resize::Bilinear, Resize::Bicubic].iter().enumerate() {
            let out = src.resize(33, 33, *algo);
            assert_eq!((out.w, out.h), (33, 33));
            let m = channel_means(&out);
            for (c, v) in [m.0, m.1, m.2].iter().enumerate() {
                assert!((v - 126.0).abs() < 0.5, "mean {c}: {v}");
            }
            let expect: [(usize, usize, u8, u8, u8); 6] = if ai == 0 {
                [
                    (0, 0, 3, 3, 2),
                    (32, 0, 249, 3, 126),
                    (0, 32, 3, 249, 126),
                    (32, 32, 249, 249, 250),
                    (16, 16, 126, 126, 126),
                    (24, 8, 188, 64, 126),
                ]
            } else {
                [
                    (0, 0, 2, 2, 2),
                    (32, 0, 250, 2, 126),
                    (0, 32, 2, 250, 126),
                    (32, 32, 250, 250, 250),
                    (16, 16, 126, 126, 126),
                    (24, 8, 188, 64, 126),
                ]
            };
            for &(x, y, r, g, b) in expect.iter() {
                let at = (y * 33 + x) * 3;
                for c in 0..3 {
                    let want = [r, g, b][c] as i32;
                    assert!(
                        (out.rgb[at + c] as i32 - want).abs() <= 1,
                        "{algo:?} at {x},{y} channel {c}: got {}, want {want}",
                        out.rgb[at + c]
                    );
                }
            }
        }
    }

    #[test]
    fn resize_same_size_is_exact() {
        let pm = decode(RGB8).expect("rgb8 decodes");
        let out = pm.resize(5, 5, Resize::Bicubic);
        assert_eq!(out.rgb, pm.rgb);
        assert_eq!((out.w, out.h), (5, 5));
    }

    #[test]
    fn normalize_planar_layout() {
        let pm = Pixmap { w: 1, h: 1, rgb: vec![10, 128, 250] };
        let mut out = [0.0f32; 3];
        pm.normalize_into([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], &mut out);
        assert_eq!(out[0], (10.0f32 / 255.0 - 0.5) / 0.5);
        assert_eq!(out[1], (128.0f32 / 255.0 - 0.5) / 0.5);
        assert_eq!(out[2], (250.0f32 / 255.0 - 0.5) / 0.5);
        // planar: pixel values 1..6 with mean 0 std 1 give c0 = [1, 4], c1 = [2, 5], c2 = [3, 6] in /255
        let pm2 = Pixmap { w: 2, h: 1, rgb: vec![1, 2, 3, 4, 5, 6] };
        let mut out = [0.0f32; 6];
        pm2.normalize_into([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], &mut out);
        assert_eq!(out, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0].map(|v| v / 255.0));
    }
}
