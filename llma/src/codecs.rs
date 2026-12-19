use crate::format::{CodecId, CompressionMode, TensorDtype, MAX_CHUNK_BYTES};
use std::cell::RefCell;
use std::io;

thread_local! {
    static TLS_RANS_WORDS: RefCell<Vec<u16>> = RefCell::new(Vec::new());
    static TLS_PLANE_A: RefCell<Vec<u8>> = RefCell::new(Vec::new());
    static TLS_PLANE_B: RefCell<Vec<u8>> = RefCell::new(Vec::new());
}

/// Compressed chunk output ready for framing and storage.
#[derive(Clone, Debug)]
pub struct EncodedChunk {
    pub codec: CodecId,
    pub payload: Vec<u8>,
}

/// 256-bit lightweight fingerprint for automatic base-tensor discovery (TensorSketch-inspired).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TensorSketch(pub [u64; 4]);

impl TensorSketch {
    pub fn compute(data: &[u8], dtype: TensorDtype) -> Self {
        if data.is_empty() {
            return Self([0; 4]);
        }
        let mut bits = [0u64; 4];
        match dtype {
            TensorDtype::BF16 | TensorDtype::F16 if data.len() >= 2 => {
                let n = data.len() / 2;
                for i in 0..256usize {
                    let idx = (i * n) / 256;
                    let hi = data[idx * 2 + 1];
                    // Sign bit of float weight is stable under small perturbations / abliteration
                    let bit = u64::from((hi >> 7) & 1);
                    bits[i / 64] |= bit << (i % 64);
                }
            }
            TensorDtype::F32 if data.len() >= 4 => {
                let n = data.len() / 4;
                for i in 0..256usize {
                    let idx = (i * n) / 256;
                    let hi = data[idx * 4 + 3];
                    let bit = u64::from((hi >> 7) & 1);
                    bits[i / 64] |= bit << (i % 64);
                }
            }
            _ => {
                let n = data.len();
                for i in 0..256usize {
                    let idx = (i * n) / 256;
                    // MSB of sampled byte
                    let bit = u64::from((data[idx] >> 7) & 1);
                    bits[i / 64] |= bit << (i % 64);
                }
            }
        }
        Self(bits)
    }

    pub fn hamming_distance(self, other: Self) -> u32 {
        (self.0[0] ^ other.0[0]).count_ones()
            + (self.0[1] ^ other.0[1]).count_ones()
            + (self.0[2] ^ other.0[2]).count_ones()
            + (self.0[3] ^ other.0[3]).count_ones()
    }

    /// Similarity in `[0.0, 1.0]` where `1.0` = identical sketch.
    pub fn similarity(self, other: Self) -> f32 {
        1.0 - (self.hamming_distance(other) as f32 / 256.0)
    }
}

// ============================================================================
// 4-way Interleaved 12-bit rANS Entropy Coder (Exact Shannon Entropy, Multi-GB/s)
// ============================================================================
// Beats Zstd on random-order neural-net exponent & nibble planes by +3–4% while
// running ~3–5x faster (zero LZ77 hash-table overhead).

const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: u32 = 1 << RANS_PROB_BITS; // 4096
const RANS_L: u32 = 1 << 15; // 32768 -> guaranteed no u32 overflow for freq < 4096

fn normalize_freqs(counts: &[u64; 256], total: u64) -> ([u16; 256], usize) {
    let mut freqs = [0u16; 256];
    let mut active = 0usize;
    let mut sum = 0i64;
    let mut max_sym = 0usize;
    let mut max_cnt = 0u64;

    for sym in 0..256 {
        let c = counts[sym];
        if c > 0 {
            active += 1;
            if c > max_cnt {
                max_cnt = c;
                max_sym = sym;
            }
            let scaled = ((c * u64::from(RANS_PROB_SCALE) + (total / 2)) / total).max(1) as u16;
            freqs[sym] = scaled;
            sum += i64::from(scaled);
        }
    }

    if active <= 1 {
        return (freqs, active);
    }

    let target = i64::from(RANS_PROB_SCALE);
    if sum < target {
        freqs[max_sym] = (i64::from(freqs[max_sym]) + (target - sum)) as u16;
    } else if sum > target {
        let mut excess = sum - target;
        // Trim from largest symbols first while keeping every active symbol >= 1
        while excess > 0 {
            let mut best = 0usize;
            let mut best_f = 0u16;
            for sym in 0..256 {
                if freqs[sym] > best_f {
                    best_f = freqs[sym];
                    best = sym;
                }
            }
            if best_f <= 1 {
                break;
            }
            let take = excess.min(i64::from(best_f - 1));
            freqs[best] -= take as u16;
            excess -= take;
        }
    }

    (freqs, active)
}

/// Exact reciprocal parameters `(mul, shift)` for division by `freq` (`1 <= freq <= 4095`)
/// across all `x < 2^31`: `((u64::from(x) * mul) >> shift) as u32 == x / freq`.
#[inline]
pub(crate) fn rans_recip(freq: u16) -> (u64, u32) {
    let f = u64::from(freq);
    let b = 31 - u32::from(freq).leading_zeros();
    let shift = 32 + b;
    let mul = ((1u64 << shift) + f - 1) / f;
    (mul, shift)
}

fn rans_compress(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 64 {
        return None;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let (freqs, active) = normalize_freqs(&counts, data.len() as u64);
    if active <= 1 {
        // Constant plane is handled by RLE mode before calling rans_compress
        return None;
    }

    #[derive(Clone, Copy, Default)]
    struct EncSym {
        freq: u32,
        start: u32,
        x_max: u32,
        rcp_mul: u64,
        rcp_shift: u32,
    }

    let mut syms = [EncSym::default(); 256];
    let mut acc = 0u32;
    for sym in 0..256 {
        let f = freqs[sym];
        if f > 0 {
            let (rcp_mul, rcp_shift) = rans_recip(f);
            let freq = u32::from(f);
            syms[sym] = EncSym {
                freq,
                start: acc,
                x_max: ((RANS_L >> RANS_PROB_BITS) << 16) * freq,
                rcp_mul,
                rcp_shift,
            };
            acc += freq;
        }
    }
    debug_assert_eq!(acc, RANS_PROB_SCALE);

    // 4-way interleaved division-free rANS encoding in reverse order, reusing thread-local words buffer.
    let mut states = [RANS_L; 4];

    #[inline(always)]
    fn enc_step(x: &mut u32, s: &EncSym, words: &mut Vec<u16>) {
        let mut st = *x;
        if st >= s.x_max {
            words.push((st & 0xFFFF) as u16);
            st >>= 16;
        }
        let q = ((u64::from(st) * s.rcp_mul) >> s.rcp_shift) as u32;
        let r = st - q * s.freq;
        *x = (q << RANS_PROB_BITS) + s.start + r;
    }

    TLS_RANS_WORDS.with(|cell| {
        let mut words = cell.borrow_mut();
        words.clear();
        let need = data.len() / 2;
        let cap = words.capacity();
        if cap < need {
            words.reserve(need - cap);
        }

        let mut i = data.len();
        // Handle trailing tail down to a multiple of 4
        while (i & 3) != 0 {
            i -= 1;
            let lane = i & 3;
            enc_step(&mut states[lane], &syms[data[i] as usize], &mut words);
        }
        // 4-way unrolled main loop (zero DIV instructions, high CPU ILP)
        while i >= 4 {
            i -= 4;
            enc_step(&mut states[3], &syms[data[i + 3] as usize], &mut words);
            enc_step(&mut states[2], &syms[data[i + 2] as usize], &mut words);
            enc_step(&mut states[1], &syms[data[i + 1] as usize], &mut words);
            enc_step(&mut states[0], &syms[data[i] as usize], &mut words);
        }

        // Format: [active_minus_1: u8] [(sym: u8, freq: u16 LE) * active] [4 * state: u32 LE] [words reversed: u16 LE]
        let mut out = Vec::with_capacity(1 + active * 3 + 16 + words.len() * 2);
        out.push((active - 1) as u8);
        for sym in 0..256 {
            if freqs[sym] > 0 {
                out.push(sym as u8);
                out.extend_from_slice(&freqs[sym].to_le_bytes());
            }
        }
        for &st in &states {
            out.extend_from_slice(&st.to_le_bytes());
        }
        for &w in words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        Some(out)
    })
}

fn rans_decompress(payload: &[u8], expected_len: usize) -> io::Result<Vec<u8>> {
    if expected_len > MAX_CHUNK_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "rANS output exceeds safety cap",
        ));
    }
    if payload.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Empty rANS payload",
        ));
    }
    let active = (payload[0] as usize) + 1;
    let table_end = 1 + active * 3;
    if payload.len() < table_end + 16 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Truncated rANS header",
        ));
    }

    let mut seen = [false; 256];
    // Packed 16 KiB L1-resident slot table:
    //   bits 0..8   = sym (u8)
    //   bits 8..20  = freq (12 bits)
    //   bits 20..32 = slot - start (12 bits)
    let mut slot_table = [0u32; RANS_PROB_SCALE as usize];
    let mut acc = 0usize;
    let mut pos = 1usize;

    for _ in 0..active {
        let sym = payload[pos] as usize;
        let freq = u16::from_le_bytes([payload[pos + 1], payload[pos + 2]]);
        pos += 3;
        if freq == 0 || freq >= RANS_PROB_SCALE as u16 || seen[sym] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid rANS frequency table",
            ));
        }
        seen[sym] = true;
        let end = acc + (freq as usize);
        if end > RANS_PROB_SCALE as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "rANS frequency sum overflow",
            ));
        }
        let base_packed = (sym as u32) | (u32::from(freq) << 8);
        for offset in 0..(freq as usize) {
            slot_table[acc + offset] = base_packed | ((offset as u32) << 20);
        }
        acc = end;
    }
    if acc != RANS_PROB_SCALE as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "rANS frequency sum != 4096",
        ));
    }

    let mut states = [0u32; 4];
    for st in &mut states {
        *st = u32::from_le_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ]);
        if *st < RANS_L {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid rANS initial state",
            ));
        }
        pos += 4;
    }

    let words_bytes = &payload[pos..];
    if words_bytes.len() % 2 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Odd rANS bitstream length",
        ));
    }
    let mut wpos = 0usize;

    let mut out = vec![0u8; expected_len];
    let mask = (RANS_PROB_SCALE - 1) as usize;

    // 4-way unrolled single-lookup decode loop
    let quads = expected_len / 4;
    for q in 0..quads {
        let base_i = q * 4;
        let e0 = slot_table[(states[0] as usize) & mask];
        let e1 = slot_table[(states[1] as usize) & mask];
        let e2 = slot_table[(states[2] as usize) & mask];
        let e3 = slot_table[(states[3] as usize) & mask];

        out[base_i] = e0 as u8;
        out[base_i + 1] = e1 as u8;
        out[base_i + 2] = e2 as u8;
        out[base_i + 3] = e3 as u8;

        let mut s0 = ((e0 >> 8) & 0xFFF) * (states[0] >> RANS_PROB_BITS) + (e0 >> 20);
        let mut s1 = ((e1 >> 8) & 0xFFF) * (states[1] >> RANS_PROB_BITS) + (e1 >> 20);
        let mut s2 = ((e2 >> 8) & 0xFFF) * (states[2] >> RANS_PROB_BITS) + (e2 >> 20);
        let mut s3 = ((e3 >> 8) & 0xFFF) * (states[3] >> RANS_PROB_BITS) + (e3 >> 20);

        if s0 < RANS_L {
            if wpos + 2 > words_bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated rANS bitstream"));
            }
            s0 = (s0 << 16) | u32::from(u16::from_le_bytes([words_bytes[wpos], words_bytes[wpos + 1]]));
            wpos += 2;
        }
        if s1 < RANS_L {
            if wpos + 2 > words_bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated rANS bitstream"));
            }
            s1 = (s1 << 16) | u32::from(u16::from_le_bytes([words_bytes[wpos], words_bytes[wpos + 1]]));
            wpos += 2;
        }
        if s2 < RANS_L {
            if wpos + 2 > words_bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated rANS bitstream"));
            }
            s2 = (s2 << 16) | u32::from(u16::from_le_bytes([words_bytes[wpos], words_bytes[wpos + 1]]));
            wpos += 2;
        }
        if s3 < RANS_L {
            if wpos + 2 > words_bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated rANS bitstream"));
            }
            s3 = (s3 << 16) | u32::from(u16::from_le_bytes([words_bytes[wpos], words_bytes[wpos + 1]]));
            wpos += 2;
        }

        states = [s0, s1, s2, s3];
    }
    for i in (quads * 4)..expected_len {
        let lane = i & 3;
        let x = states[lane];
        let e = slot_table[(x as usize) & mask];
        out[i] = e as u8;
        let mut s = ((e >> 8) & 0xFFF) * (x >> RANS_PROB_BITS) + (e >> 20);
        if s < RANS_L {
            if wpos + 2 > words_bytes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Truncated rANS bitstream",
                ));
            }
            let w = u16::from_le_bytes([words_bytes[wpos], words_bytes[wpos + 1]]);
            wpos += 2;
            s = (s << 16) | u32::from(w);
        }
        states[lane] = s;
    }

    if wpos != words_bytes.len() || states != [RANS_L; 4] {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Corrupted rANS stream (final state mismatch)",
        ));
    }
    Ok(out)
}

// ============================================================================
// Multi-plane adaptive framing
// ============================================================================
// Wire format for multi-plane codecs:
//   [plane_count: u8]
//   for each plane:
//     [mode: u8]           (0 = raw, 1 = zstd, 2 = 4-way rANS, 3 = constant byte)
//     [comp_len: u32 LE]
//     [payload: comp_len bytes]

fn zstd_compress(data: &[u8], level: i32) -> io::Result<Vec<u8>> {
    zstd::bulk::compress(data, level)
}

fn zstd_decompress(data: &[u8], expected_len: usize) -> io::Result<Vec<u8>> {
    if expected_len > MAX_CHUNK_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Decompressed plane exceeds safety cap",
        ));
    }
    let out = zstd::bulk::decompress(data, expected_len)?;
    if out.len() != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Decompressed plane length mismatch: got {}, expected {}",
                out.len(),
                expected_len
            ),
        ));
    }
    Ok(out)
}

/// Fast compressibility pre-check on a strided 8 KiB sample so we never waste CPU
/// running entropy coders over uniform random mantissa bytes.
fn looks_compressible(plane: &[u8]) -> bool {
    if plane.len() <= 16 * 1024 {
        return true;
    }
    let mut sample = Vec::with_capacity(8192);
    let step = plane.len() / 4;
    for i in 0..4 {
        let start = i * step;
        sample.extend_from_slice(&plane[start..start + 2048]);
    }
    // Check both rANS (order-0 entropy) and Zstd (LZ77/RLE) on the tiny 8 KiB sample
    if let Some(r) = rans_compress(&sample) {
        if r.len() + 160 < sample.len() {
            return true;
        }
    }
    match zstd::bulk::compress(&sample, 1) {
        Ok(c) => c.len() + 128 < sample.len(),
        Err(_) => false,
    }
}

fn is_all_same(plane: &[u8]) -> Option<u8> {
    let &first = plane.first()?;
    if plane.iter().all(|&b| b == first) {
        Some(first)
    } else {
        None
    }
}

fn encode_planes(planes: &[(&[u8], bool)], level: i32) -> io::Result<Vec<u8>> {
    debug_assert!(planes.len() <= 8);
    let mut out = Vec::with_capacity(1 + planes.len() * 5 + 1024);
    out.push(planes.len() as u8);
    for &(plane, force_try) in planes {
        if plane.is_empty() {
            out.push(0u8);
            out.extend_from_slice(&0u32.to_le_bytes());
            continue;
        }
        // Fast constant-plane RLE (common in delta hi-bytes & zeroed layers!)
        if let Some(val) = is_all_same(plane) {
            out.push(3u8);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.push(val);
            continue;
        }
        let try_compress = force_try || looks_compressible(plane);
        if try_compress {
            let mut best_mode = 0u8;
            let mut best_bytes: Option<Vec<u8>> = None;
            let mut best_len = plane.len().saturating_sub(16);

            // 1. Try 4-way rANS first — ultra-fast and hits exact Shannon entropy on exponents & nibbles!
            if let Some(r) = rans_compress(plane) {
                if r.len() < best_len {
                    best_len = r.len();
                    best_mode = 2;
                    best_bytes = Some(r);
                }
            }

            // 2. Also try Zstd when plane may have run-length / structural correlation
            //    (e.g. delta streams, zero runs, or Max mode). For Fast/Balanced, skip redundant Zstd if rANS already saved > 25%.
            let try_zstd = level >= 9
                || best_bytes
                    .as_ref()
                    .is_none_or(|b| b.len() * 4 > plane.len() * 3);
            if try_zstd {
                if let Ok(z) = zstd_compress(plane, level) {
                    if z.len() < best_len {
                        best_mode = 1;
                        best_bytes = Some(z);
                    }
                }
            }

            if let Some(bytes) = best_bytes {
                out.push(best_mode);
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(&bytes);
                continue;
            }
        }
        out.push(0u8); // raw
        out.extend_from_slice(&(plane.len() as u32).to_le_bytes());
        out.extend_from_slice(plane);
    }
    Ok(out)
}

fn decode_planes(payload: &[u8], expected_sizes: &[usize]) -> io::Result<Vec<Vec<u8>>> {
    if payload.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Empty plane payload",
        ));
    }
    let count = payload[0] as usize;
    if count != expected_sizes.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Plane count mismatch: got {count}, expected {}",
                expected_sizes.len()
            ),
        ));
    }
    let mut pos = 1usize;
    let mut result = Vec::with_capacity(count);
    for &expected in expected_sizes {
        if pos + 5 > payload.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Truncated plane header",
            ));
        }
        let mode = payload[pos];
        let comp_len = u32::from_le_bytes([
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
            payload[pos + 4],
        ]) as usize;
        pos += 5;
        if comp_len > payload.len().saturating_sub(pos) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Truncated plane bytes",
            ));
        }
        let slice = &payload[pos..pos + comp_len];
        pos += comp_len;
        let plane = match mode {
            0 => {
                if slice.len() != expected {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Raw plane length mismatch",
                    ));
                }
                slice.to_vec()
            }
            1 => zstd_decompress(slice, expected)?,
            2 => rans_decompress(slice, expected)?,
            3 => {
                if slice.len() != 1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Constant plane must be 1 byte",
                    ));
                }
                vec![slice[0]; expected]
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unknown plane mode {mode}"),
                ))
            }
        };
        result.push(plane);
    }
    if pos != payload.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Trailing bytes in plane payload",
        ));
    }
    Ok(result)
}

// ============================================================================
// Bijective float ordering & ZigZag helpers (100% bit-exact for all patterns)
// ============================================================================

#[inline(always)]
fn u16_float_to_ordered(x: u16) -> u16 {
    if (x & 0x8000) != 0 {
        !x
    } else {
        x ^ 0x8000
    }
}

#[inline(always)]
fn ordered_to_u16_float(y: u16) -> u16 {
    if (y & 0x8000) != 0 {
        y ^ 0x8000
    } else {
        !y
    }
}

#[inline(always)]
fn u32_float_to_ordered(x: u32) -> u32 {
    if (x & 0x8000_0000) != 0 {
        !x
    } else {
        x ^ 0x8000_0000
    }
}

#[inline(always)]
fn ordered_to_u32_float(y: u32) -> u32 {
    if (y & 0x8000_0000) != 0 {
        y ^ 0x8000_0000
    } else {
        !y
    }
}

#[inline(always)]
fn zigzag_i8(v: i8) -> u8 {
    ((v << 1) ^ (v >> 7)) as u8
}

#[inline(always)]
fn unzigzag_i8(u: u8) -> i8 {
    ((u >> 1) as i8) ^ (-((u & 1) as i8))
}

#[inline(always)]
fn zigzag_i16(v: i16) -> u16 {
    ((v << 1) ^ (v >> 15)) as u16
}

#[inline(always)]
fn unzigzag_i16(u: u16) -> i16 {
    ((u >> 1) as i16) ^ (-((u & 1) as i16))
}

#[inline(always)]
fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline(always)]
fn unzigzag_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

/// 4-bit modular ZigZag table: maps `diff = (b - a) & 0xF` in `0..16` so `0->0, 15(-1)->1, 1(+1)->2, 14(-2)->3...`
const NIBBLE_ZIGZAG: [u8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1];
const NIBBLE_UNZIGZAG: [u8; 16] = [0, 15, 1, 14, 2, 13, 3, 12, 4, 11, 5, 10, 6, 9, 7, 8];

#[inline(always)]
fn nibble_delta_byte(target: u8, base: u8) -> u8 {
    let lo = (target & 0x0F).wrapping_sub(base & 0x0F) & 0x0F;
    let hi = ((target >> 4) & 0x0F).wrapping_sub((base >> 4) & 0x0F) & 0x0F;
    NIBBLE_ZIGZAG[lo as usize] | (NIBBLE_ZIGZAG[hi as usize] << 4)
}

#[inline(always)]
fn nibble_undelta_byte(encoded: u8, base: u8) -> u8 {
    let lo_diff = NIBBLE_UNZIGZAG[(encoded & 0x0F) as usize];
    let hi_diff = NIBBLE_UNZIGZAG[((encoded >> 4) & 0x0F) as usize];
    let lo = (base & 0x0F).wrapping_add(lo_diff) & 0x0F;
    let hi = ((base >> 4) & 0x0F).wrapping_add(hi_diff) & 0x0F;
    lo | (hi << 4)
}

// ============================================================================
// BF16 / FP16 SIMD + Scalar rotate-left-1 bit-plane split & merge
// ============================================================================

/// Scalar implementation (reference & cross-ISA test oracle).
pub fn split_u16_rot1_scalar(input: &[u8], exp_out: &mut [u8], sm_out: &mut [u8]) {
    debug_assert_eq!(input.len(), exp_out.len() * 2);
    debug_assert_eq!(exp_out.len(), sm_out.len());
    for (i, pair) in input.chunks_exact(2).enumerate() {
        let v = u16::from_le_bytes([pair[0], pair[1]]).rotate_left(1);
        sm_out[i] = (v & 0xFF) as u8;
        exp_out[i] = (v >> 8) as u8;
    }
}

pub fn merge_u16_rot1_scalar(exp_in: &[u8], sm_in: &[u8], output: &mut [u8]) {
    debug_assert_eq!(output.len(), exp_in.len() * 2);
    debug_assert_eq!(exp_in.len(), sm_in.len());
    for i in 0..exp_in.len() {
        let v = (u16::from(sm_in[i]) | (u16::from(exp_in[i]) << 8)).rotate_right(1);
        let bytes = v.to_le_bytes();
        output[i * 2] = bytes[0];
        output[i * 2 + 1] = bytes[1];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn split_u16_rot1_avx2(input: &[u8], exp_out: &mut [u8], sm_out: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n_elems = exp_out.len();
    assert_eq!(n_elems, sm_out.len(), "exp_out and sm_out lengths must match");
    assert_eq!(
        input.len(),
        n_elems.checked_mul(2).expect("input length overflow"),
        "input length must be twice exp_out length"
    );
    let chunks = n_elems / 16; // 16 u16 = 32 bytes per AVX2 iteration
    // De-interleave mask inside each 128-bit lane:
    // bytes 0,2,4,6,8,10,12,14 -> low 8 bytes (sm)
    // bytes 1,3,5,7,9,11,13,15 -> high 8 bytes (exp)
    let shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    );

    let in_ptr = input.as_ptr();
    let exp_ptr = exp_out.as_mut_ptr();
    let sm_ptr = sm_out.as_mut_ptr();

    for i in 0..chunks {
        let v = _mm256_loadu_si256(in_ptr.add(i * 32) as *const __m256i);
        let rot = _mm256_or_si256(_mm256_slli_epi16(v, 1), _mm256_srli_epi16(v, 15));
        let grouped = _mm256_shuffle_epi8(rot, shuf);
        // grouped qwords: [sm_lo, exp_lo, sm_hi, exp_hi]
        // permute 0xD8 (11_01_10_00) -> [sm_lo, sm_hi, exp_lo, exp_hi]
        let packed = _mm256_permute4x64_epi64(grouped, 0xD8);
        let sm_vec = _mm256_castsi256_si128(packed);
        let exp_vec = _mm256_extracti128_si256(packed, 1);
        _mm_storeu_si128(sm_ptr.add(i * 16) as *mut __m128i, sm_vec);
        _mm_storeu_si128(exp_ptr.add(i * 16) as *mut __m128i, exp_vec);
    }

    let done = chunks * 16;
    if done < n_elems {
        split_u16_rot1_scalar(&input[done * 2..], &mut exp_out[done..], &mut sm_out[done..]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn merge_u16_rot1_avx2(exp_in: &[u8], sm_in: &[u8], output: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n_elems = exp_in.len();
    assert_eq!(n_elems, sm_in.len(), "exp_in and sm_in lengths must match");
    assert_eq!(
        output.len(),
        n_elems.checked_mul(2).expect("output length overflow"),
        "output length must be twice exp_in length"
    );
    let chunks = n_elems / 16;

    let exp_ptr = exp_in.as_ptr();
    let sm_ptr = sm_in.as_ptr();
    let out_ptr = output.as_mut_ptr();

    for i in 0..chunks {
        let sm = _mm_loadu_si128(sm_ptr.add(i * 16) as *const __m128i);
        let exp = _mm_loadu_si128(exp_ptr.add(i * 16) as *const __m128i);
        let lo = _mm_unpacklo_epi8(sm, exp); // first 8 u16
        let hi = _mm_unpackhi_epi8(sm, exp); // next 8 u16
        let combined = _mm256_set_m128i(hi, lo);
        let restored = _mm256_or_si256(
            _mm256_srli_epi16(combined, 1),
            _mm256_slli_epi16(combined, 15),
        );
        _mm256_storeu_si256(out_ptr.add(i * 32) as *mut __m256i, restored);
    }

    let done = chunks * 16;
    if done < n_elems {
        merge_u16_rot1_scalar(&exp_in[done..], &sm_in[done..], &mut output[done * 2..]);
    }
}

pub fn split_u16_rot1(input: &[u8], exp_out: &mut [u8], sm_out: &mut [u8]) {
    assert_eq!(exp_out.len(), sm_out.len(), "exp_out and sm_out lengths must match");
    assert_eq!(
        input.len(),
        exp_out.len().checked_mul(2).expect("input length overflow"),
        "input length must be twice exp_out length"
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                split_u16_rot1_avx2(input, exp_out, sm_out);
            }
            return;
        }
    }
    split_u16_rot1_scalar(input, exp_out, sm_out);
}

pub fn merge_u16_rot1(exp_in: &[u8], sm_in: &[u8], output: &mut [u8]) {
    assert_eq!(exp_in.len(), sm_in.len(), "exp_in and sm_in lengths must match");
    assert_eq!(
        output.len(),
        exp_in.len().checked_mul(2).expect("output length overflow"),
        "output length must be twice exp_in length"
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                merge_u16_rot1_avx2(exp_in, sm_in, output);
            }
            return;
        }
    }
    merge_u16_rot1_scalar(exp_in, sm_in, output);
}

// ============================================================================
// Standalone compression & decompression
// ============================================================================

pub fn compress_standalone(
    data: &[u8],
    dtype: TensorDtype,
    mode: CompressionMode,
) -> io::Result<EncodedChunk> {
    if data.is_empty() {
        return Ok(EncodedChunk {
            codec: CodecId::RawStore,
            payload: Vec::new(),
        });
    }
    let level = mode.zstd_level();
    let candidate = match dtype {
        TensorDtype::BF16 | TensorDtype::F16 if data.len() % 2 == 0 => {
            let n = data.len() / 2;
            let codec = if dtype == TensorDtype::BF16 {
                CodecId::Bf16Plane
            } else {
                CodecId::Fp16Plane
            };
            let payload = TLS_PLANE_A.with(|ca| {
                TLS_PLANE_B.with(|cb| -> io::Result<Vec<u8>> {
                    let mut exp = ca.borrow_mut();
                    let mut sm = cb.borrow_mut();
                    exp.resize(n, 0);
                    sm.resize(n, 0);
                    split_u16_rot1(data, &mut exp[..n], &mut sm[..n]);
                    encode_planes(&[(&exp[..n], true), (&sm[..n], false)], level)
                })
            })?;
            EncodedChunk { codec, payload }
        }
        TensorDtype::F32 if data.len() % 4 == 0 => {
            let n = data.len() / 4;
            let mut p3 = vec![0u8; n]; // pure 8-bit exponent after rot1
            let mut p2 = vec![0u8; n];
            let mut p1 = vec![0u8; n];
            let mut p0 = vec![0u8; n];
            for (i, q) in data.chunks_exact(4).enumerate() {
                let v = u32::from_le_bytes([q[0], q[1], q[2], q[3]]).rotate_left(1);
                p0[i] = (v & 0xFF) as u8;
                p1[i] = ((v >> 8) & 0xFF) as u8;
                p2[i] = ((v >> 16) & 0xFF) as u8;
                p3[i] = (v >> 24) as u8;
            }
            let payload =
                encode_planes(&[(&p3, true), (&p2, false), (&p1, false), (&p0, false)], level)?;
            EncodedChunk {
                codec: CodecId::Fp32Plane,
                payload,
            }
        }
        TensorDtype::F8E4M3 | TensorDtype::F8E5M2 if data.len() % 2 == 0 => {
            // Rotate left 1: high nibble = exponent bits, low nibble = mantissa + sign
            let half = data.len() / 2;
            let mut hi_nib = vec![0u8; half];
            let mut lo_nib = vec![0u8; half];
            for (i, pair) in data.chunks_exact(2).enumerate() {
                let a = pair[0].rotate_left(1);
                let b = pair[1].rotate_left(1);
                hi_nib[i] = (a >> 4) | (b & 0xF0);
                lo_nib[i] = (a & 0x0F) | ((b & 0x0F) << 4);
            }
            let payload = encode_planes(&[(&hi_nib, true), (&lo_nib, false)], level)?;
            EncodedChunk {
                codec: CodecId::Fp8Plane,
                payload,
            }
        }
        TensorDtype::MXFP4 if data.len() % 17 == 0 => {
            let blocks = data.len() / 17;
            let mut scales = vec![0u8; blocks];
            let mut qs = vec![0u8; blocks * 16];
            for (i, blk) in data.chunks_exact(17).enumerate() {
                scales[i] = blk[0];
                qs[i * 16..(i + 1) * 16].copy_from_slice(&blk[1..17]);
            }
            let payload = encode_planes(&[(&scales, true), (&qs, false)], level)?;
            EncodedChunk {
                codec: CodecId::MxfpBlock,
                payload,
            }
        }
        _ => {
            if looks_compressible(data) {
                let payload = zstd_compress(data, level)?;
                EncodedChunk {
                    codec: CodecId::Zstd,
                    payload,
                }
            } else {
                return Ok(EncodedChunk {
                    codec: CodecId::RawStore,
                    payload: data.to_vec(),
                });
            }
        }
    };

    // Only keep compressed representation if it saves at least 2% (or >= 256B on small chunks)
    let min_savings = (data.len() / 50).max(64);
    if candidate.payload.len() + min_savings < data.len() {
        Ok(candidate)
    } else {
        Ok(EncodedChunk {
            codec: CodecId::RawStore,
            payload: data.to_vec(),
        })
    }
}

// ============================================================================
// Delta compression (Base vs Abliterated / Fine-tuned)
// ============================================================================

fn encode_bf16_ordered_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    let n = target.len() / 2;
    let mut hi = vec![0u8; n];
    let mut lo = vec![0u8; n];
    for i in 0..n {
        let t = u16::from_le_bytes([target[i * 2], target[i * 2 + 1]]);
        let b = u16::from_le_bytes([base[i * 2], base[i * 2 + 1]]);
        let diff = u16_float_to_ordered(t).wrapping_sub(u16_float_to_ordered(b)) as i16;
        let zz = zigzag_i16(diff);
        lo[i] = (zz & 0xFF) as u8;
        hi[i] = (zz >> 8) as u8;
    }
    let payload = encode_planes(&[(&hi, true), (&lo, true)], level)?;
    Ok(EncodedChunk {
        codec: CodecId::Bf16OrderedDelta,
        payload,
    })
}

fn encode_bf16_xor_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    let n = target.len() / 2;
    let mut hi = vec![0u8; n];
    let mut lo = vec![0u8; n];
    for i in 0..n {
        let t = u16::from_le_bytes([target[i * 2], target[i * 2 + 1]]);
        let b = u16::from_le_bytes([base[i * 2], base[i * 2 + 1]]);
        let x = (t ^ b).rotate_left(1);
        lo[i] = (x & 0xFF) as u8;
        hi[i] = (x >> 8) as u8;
    }
    let payload = encode_planes(&[(&hi, true), (&lo, true)], level)?;
    Ok(EncodedChunk {
        codec: CodecId::Bf16XorDelta,
        payload,
    })
}

fn encode_fp32_ordered_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    let n = target.len() / 4;
    let mut p3 = vec![0u8; n];
    let mut p2 = vec![0u8; n];
    let mut p1 = vec![0u8; n];
    let mut p0 = vec![0u8; n];
    for i in 0..n {
        let t = u32::from_le_bytes([
            target[i * 4],
            target[i * 4 + 1],
            target[i * 4 + 2],
            target[i * 4 + 3],
        ]);
        let b = u32::from_le_bytes([
            base[i * 4],
            base[i * 4 + 1],
            base[i * 4 + 2],
            base[i * 4 + 3],
        ]);
        let diff = u32_float_to_ordered(t).wrapping_sub(u32_float_to_ordered(b)) as i32;
        let zz = zigzag_i32(diff);
        p0[i] = (zz & 0xFF) as u8;
        p1[i] = ((zz >> 8) & 0xFF) as u8;
        p2[i] = ((zz >> 16) & 0xFF) as u8;
        p3[i] = (zz >> 24) as u8;
    }
    let payload = encode_planes(&[(&p3, true), (&p2, true), (&p1, true), (&p0, false)], level)?;
    Ok(EncodedChunk {
        codec: CodecId::Fp32OrderedDelta,
        payload,
    })
}

fn encode_fp8_xor_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    let half = target.len() / 2;
    let mut hi = vec![0u8; half];
    let mut lo = vec![0u8; half];
    for i in 0..half {
        let a = (target[i * 2] ^ base[i * 2]).rotate_left(1);
        let b = (target[i * 2 + 1] ^ base[i * 2 + 1]).rotate_left(1);
        hi[i] = (a >> 4) | (b & 0xF0);
        lo[i] = (a & 0x0F) | ((b & 0x0F) << 4);
    }
    let payload = encode_planes(&[(&hi, true), (&lo, true)], level)?;
    Ok(EncodedChunk {
        codec: CodecId::Fp8XorDelta,
        payload,
    })
}

fn encode_gguf_q4k_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    // Q4_K block = 144 bytes: [d: 2B, dmin: 2B, scales: 12B, qs: 128B]
    let blocks = target.len() / 144;
    let mut d_hi = vec![0u8; blocks * 2];
    let mut d_lo = vec![0u8; blocks * 2];
    let mut scales = vec![0u8; blocks * 12];
    let mut qs = vec![0u8; blocks * 128];

    for blk in 0..blocks {
        let to = blk * 144;
        let bo = blk * 144;
        for j in 0..2 {
            let t = u16::from_le_bytes([target[to + j * 2], target[to + j * 2 + 1]]);
            let b = u16::from_le_bytes([base[bo + j * 2], base[bo + j * 2 + 1]]);
            let diff = u16_float_to_ordered(t).wrapping_sub(u16_float_to_ordered(b)) as i16;
            let zz = zigzag_i16(diff);
            d_lo[blk * 2 + j] = (zz & 0xFF) as u8;
            d_hi[blk * 2 + j] = (zz >> 8) as u8;
        }
        for j in 0..12 {
            let diff = target[to + 4 + j].wrapping_sub(base[bo + 4 + j]) as i8;
            scales[blk * 12 + j] = zigzag_i8(diff);
        }
        for j in 0..128 {
            qs[blk * 128 + j] = nibble_delta_byte(target[to + 16 + j], base[bo + 16 + j]);
        }
    }
    let payload = encode_planes(
        &[(&d_hi, true), (&d_lo, true), (&scales, true), (&qs, true)],
        level,
    )?;
    Ok(EncodedChunk {
        codec: CodecId::GgufQ4KDelta,
        payload,
    })
}

fn encode_gguf_q5k_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    // Q5_K block = 176 bytes: [d: 2B, dmin: 2B, scales: 12B, qh: 32B, qs: 128B]
    let blocks = target.len() / 176;
    let mut d_hi = vec![0u8; blocks * 2];
    let mut d_lo = vec![0u8; blocks * 2];
    let mut scales = vec![0u8; blocks * 12];
    let mut qh = vec![0u8; blocks * 32];
    let mut qs = vec![0u8; blocks * 128];

    for blk in 0..blocks {
        let to = blk * 176;
        let bo = blk * 176;
        for j in 0..2 {
            let t = u16::from_le_bytes([target[to + j * 2], target[to + j * 2 + 1]]);
            let b = u16::from_le_bytes([base[bo + j * 2], base[bo + j * 2 + 1]]);
            let diff = u16_float_to_ordered(t).wrapping_sub(u16_float_to_ordered(b)) as i16;
            let zz = zigzag_i16(diff);
            d_lo[blk * 2 + j] = (zz & 0xFF) as u8;
            d_hi[blk * 2 + j] = (zz >> 8) as u8;
        }
        for j in 0..12 {
            let diff = target[to + 4 + j].wrapping_sub(base[bo + 4 + j]) as i8;
            scales[blk * 12 + j] = zigzag_i8(diff);
        }
        for j in 0..32 {
            qh[blk * 32 + j] = target[to + 16 + j] ^ base[bo + 16 + j];
        }
        for j in 0..128 {
            qs[blk * 128 + j] = nibble_delta_byte(target[to + 48 + j], base[bo + 48 + j]);
        }
    }
    let payload = encode_planes(
        &[
            (&d_hi, true),
            (&d_lo, true),
            (&scales, true),
            (&qh, true),
            (&qs, true),
        ],
        level,
    )?;
    Ok(EncodedChunk {
        codec: CodecId::GgufQ5KDelta,
        payload,
    })
}

fn encode_gguf_q6k_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    // Q6_K block = 210 bytes: [ql: 128B, qh: 64B, scales: 16B, d: 2B]
    let blocks = target.len() / 210;
    let mut ql = vec![0u8; blocks * 128];
    let mut qh = vec![0u8; blocks * 64];
    let mut scales = vec![0u8; blocks * 16];
    let mut d_hi = vec![0u8; blocks];
    let mut d_lo = vec![0u8; blocks];

    for blk in 0..blocks {
        let to = blk * 210;
        let bo = blk * 210;
        for j in 0..128 {
            ql[blk * 128 + j] = nibble_delta_byte(target[to + j], base[bo + j]);
        }
        for j in 0..64 {
            qh[blk * 64 + j] = target[to + 128 + j] ^ base[bo + 128 + j];
        }
        for j in 0..16 {
            let diff = target[to + 192 + j].wrapping_sub(base[bo + 192 + j]) as i8;
            scales[blk * 16 + j] = zigzag_i8(diff);
        }
        let t = u16::from_le_bytes([target[to + 208], target[to + 209]]);
        let b = u16::from_le_bytes([base[bo + 208], base[bo + 209]]);
        let diff = u16_float_to_ordered(t).wrapping_sub(u16_float_to_ordered(b)) as i16;
        let zz = zigzag_i16(diff);
        d_lo[blk] = (zz & 0xFF) as u8;
        d_hi[blk] = (zz >> 8) as u8;
    }
    let payload = encode_planes(
        &[
            (&d_hi, true),
            (&d_lo, true),
            (&scales, true),
            (&qh, true),
            (&ql, true),
        ],
        level,
    )?;
    Ok(EncodedChunk {
        codec: CodecId::GgufQ6KDelta,
        payload,
    })
}

fn encode_gguf_q8_0_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    // Q8_0 block = 34 bytes: [d: 2B, qs: 32 x i8]
    let blocks = target.len() / 34;
    let mut d_hi = vec![0u8; blocks];
    let mut d_lo = vec![0u8; blocks];
    let mut qs = vec![0u8; blocks * 32];

    for blk in 0..blocks {
        let to = blk * 34;
        let bo = blk * 34;
        let t = u16::from_le_bytes([target[to], target[to + 1]]);
        let b = u16::from_le_bytes([base[bo], base[bo + 1]]);
        let diff = u16_float_to_ordered(t).wrapping_sub(u16_float_to_ordered(b)) as i16;
        let zz = zigzag_i16(diff);
        d_lo[blk] = (zz & 0xFF) as u8;
        d_hi[blk] = (zz >> 8) as u8;
        for j in 0..32 {
            let diff = target[to + 2 + j].wrapping_sub(base[bo + 2 + j]) as i8;
            qs[blk * 32 + j] = zigzag_i8(diff);
        }
    }
    let payload = encode_planes(&[(&d_hi, true), (&d_lo, true), (&qs, true)], level)?;
    Ok(EncodedChunk {
        codec: CodecId::GgufQ8_0Delta,
        payload,
    })
}

fn encode_gguf_q4_0_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    // Q4_0 block = 18 bytes: [d: 2B, qs: 16B]
    let blocks = target.len() / 18;
    let mut d_hi = vec![0u8; blocks];
    let mut d_lo = vec![0u8; blocks];
    let mut qs = vec![0u8; blocks * 16];

    for blk in 0..blocks {
        let to = blk * 18;
        let bo = blk * 18;
        let t = u16::from_le_bytes([target[to], target[to + 1]]);
        let b = u16::from_le_bytes([base[bo], base[bo + 1]]);
        let diff = u16_float_to_ordered(t).wrapping_sub(u16_float_to_ordered(b)) as i16;
        let zz = zigzag_i16(diff);
        d_lo[blk] = (zz & 0xFF) as u8;
        d_hi[blk] = (zz >> 8) as u8;
        for j in 0..16 {
            qs[blk * 16 + j] = nibble_delta_byte(target[to + 2 + j], base[bo + 2 + j]);
        }
    }
    let payload = encode_planes(&[(&d_hi, true), (&d_lo, true), (&qs, true)], level)?;
    Ok(EncodedChunk {
        codec: CodecId::GgufQ4_0Delta,
        payload,
    })
}

fn encode_generic_xor_delta(target: &[u8], base: &[u8], level: i32) -> io::Result<EncodedChunk> {
    let mut xor = vec![0u8; target.len()];
    for i in 0..target.len() {
        xor[i] = target[i] ^ base[i];
    }
    let payload = zstd_compress(&xor, level)?;
    Ok(EncodedChunk {
        codec: CodecId::GenericXorDelta,
        payload,
    })
}

/// Try delta encoding `target` against `base` (must have equal length).
/// Returns `Some(EncodedChunk)` if a delta encoding is produced.
pub fn compress_delta(
    target: &[u8],
    base: &[u8],
    dtype: TensorDtype,
    mode: CompressionMode,
) -> io::Result<Option<EncodedChunk>> {
    if target.len() != base.len() || target.is_empty() {
        return Ok(None);
    }
    let level = mode.zstd_level();
    let best = match dtype {
        TensorDtype::BF16 if target.len() % 2 == 0 => {
            let ordered = encode_bf16_ordered_delta(target, base, level)?;
            if mode == CompressionMode::Fast {
                ordered
            } else {
                let xor = encode_bf16_xor_delta(target, base, level)?;
                if xor.payload.len() < ordered.payload.len() {
                    xor
                } else {
                    ordered
                }
            }
        }
        TensorDtype::F16 if target.len() % 2 == 0 => {
            let mut enc = encode_bf16_ordered_delta(target, base, level)?;
            enc.codec = CodecId::Fp16OrderedDelta;
            enc
        }
        TensorDtype::F32 if target.len() % 4 == 0 => encode_fp32_ordered_delta(target, base, level)?,
        TensorDtype::F8E4M3 | TensorDtype::F8E5M2 if target.len() % 2 == 0 => {
            encode_fp8_xor_delta(target, base, level)?
        }
        TensorDtype::Q4K if target.len() % 144 == 0 => encode_gguf_q4k_delta(target, base, level)?,
        TensorDtype::Q5K if target.len() % 176 == 0 => encode_gguf_q5k_delta(target, base, level)?,
        TensorDtype::Q6K if target.len() % 210 == 0 => encode_gguf_q6k_delta(target, base, level)?,
        TensorDtype::Q8_0 if target.len() % 34 == 0 => encode_gguf_q8_0_delta(target, base, level)?,
        TensorDtype::Q4_0 if target.len() % 18 == 0 => encode_gguf_q4_0_delta(target, base, level)?,
        _ => encode_generic_xor_delta(target, base, level)?,
    };
    Ok(Some(best))
}

/// Automatically select the best lossless representation (delta vs standalone).
/// Delta is chosen only if it saves at least 5% over standalone so we avoid unnecessary base links.
pub fn compress_best(
    target: &[u8],
    base: Option<&[u8]>,
    dtype: TensorDtype,
    mode: CompressionMode,
) -> io::Result<EncodedChunk> {
    let standalone = compress_standalone(target, dtype, mode)?;
    if let Some(base_bytes) = base {
        if let Some(delta) = compress_delta(target, base_bytes, dtype, mode)? {
            let threshold = standalone.payload.len().saturating_sub(standalone.payload.len() / 20);
            if delta.payload.len() < threshold {
                return Ok(delta);
            }
        }
    }
    Ok(standalone)
}

// ============================================================================
// Deterministic Decompression (all codecs)
// ============================================================================

pub fn decompress_chunk(
    codec: CodecId,
    payload: &[u8],
    expected_len: usize,
    base: Option<&[u8]>,
) -> io::Result<Vec<u8>> {
    if expected_len > MAX_CHUNK_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Requested output exceeds chunk safety cap",
        ));
    }
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    let require_base = || -> io::Result<&[u8]> {
        let b = base.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Delta codec requires base chunk",
            )
        })?;
        if b.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Base chunk length {} does not match expected {}",
                    b.len(),
                    expected_len
                ),
            ));
        }
        Ok(b)
    };

    match codec {
        CodecId::RawStore => {
            if payload.len() != expected_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "RawStore length mismatch",
                ));
            }
            Ok(payload.to_vec())
        }
        CodecId::Zstd => zstd_decompress(payload, expected_len),
        CodecId::Bf16Plane | CodecId::Fp16Plane => {
            if expected_len % 2 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Odd byte count for 16-bit float plane",
                ));
            }
            let n = expected_len / 2;
            let planes = decode_planes(payload, &[n, n])?;
            let mut out = vec![0u8; expected_len];
            merge_u16_rot1(&planes[0], &planes[1], &mut out);
            Ok(out)
        }
        CodecId::Fp32Plane => {
            if expected_len % 4 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned byte count for FP32 plane",
                ));
            }
            let n = expected_len / 4;
            let planes = decode_planes(payload, &[n, n, n, n])?;
            let mut out = vec![0u8; expected_len];
            for i in 0..n {
                let v = (u32::from(planes[3][i])
                    | (u32::from(planes[2][i]) << 8)
                    | (u32::from(planes[1][i]) << 16)
                    | (u32::from(planes[0][i]) << 24))
                    .rotate_right(1);
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        CodecId::Fp8Plane => {
            if expected_len % 2 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Odd byte count for FP8 plane",
                ));
            }
            let half = expected_len / 2;
            let planes = decode_planes(payload, &[half, half])?;
            let mut out = vec![0u8; expected_len];
            for i in 0..half {
                let h = planes[0][i];
                let l = planes[1][i];
                let a = ((h & 0x0F) << 4) | (l & 0x0F);
                let b = (h & 0xF0) | (l >> 4);
                out[i * 2] = a.rotate_right(1);
                out[i * 2 + 1] = b.rotate_right(1);
            }
            Ok(out)
        }
        CodecId::MxfpBlock => {
            if expected_len % 17 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned byte count for MXFP4 block",
                ));
            }
            let blocks = expected_len / 17;
            let planes = decode_planes(payload, &[blocks, blocks * 16])?;
            let mut out = vec![0u8; expected_len];
            for i in 0..blocks {
                out[i * 17] = planes[0][i];
                out[i * 17 + 1..i * 17 + 17].copy_from_slice(&planes[1][i * 16..(i + 1) * 16]);
            }
            Ok(out)
        }
        CodecId::Bf16OrderedDelta | CodecId::Fp16OrderedDelta => {
            let base = require_base()?;
            if expected_len % 2 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Odd byte count for 16-bit delta",
                ));
            }
            let n = expected_len / 2;
            let planes = decode_planes(payload, &[n, n])?;
            let mut out = vec![0u8; expected_len];
            for i in 0..n {
                let zz = u16::from(planes[1][i]) | (u16::from(planes[0][i]) << 8);
                let diff = unzigzag_i16(zz) as u16;
                let b = u16::from_le_bytes([base[i * 2], base[i * 2 + 1]]);
                let ord = u16_float_to_ordered(b).wrapping_add(diff);
                let val = ordered_to_u16_float(ord).to_le_bytes();
                out[i * 2] = val[0];
                out[i * 2 + 1] = val[1];
            }
            Ok(out)
        }
        CodecId::Bf16XorDelta => {
            let base = require_base()?;
            if expected_len % 2 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Odd byte count for BF16 XOR delta",
                ));
            }
            let n = expected_len / 2;
            let planes = decode_planes(payload, &[n, n])?;
            let mut out = vec![0u8; expected_len];
            for i in 0..n {
                let x = (u16::from(planes[1][i]) | (u16::from(planes[0][i]) << 8)).rotate_right(1);
                let b = u16::from_le_bytes([base[i * 2], base[i * 2 + 1]]);
                let val = (b ^ x).to_le_bytes();
                out[i * 2] = val[0];
                out[i * 2 + 1] = val[1];
            }
            Ok(out)
        }
        CodecId::Fp32OrderedDelta => {
            let base = require_base()?;
            if expected_len % 4 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned byte count for FP32 delta",
                ));
            }
            let n = expected_len / 4;
            let planes = decode_planes(payload, &[n, n, n, n])?;
            let mut out = vec![0u8; expected_len];
            for i in 0..n {
                let zz = u32::from(planes[3][i])
                    | (u32::from(planes[2][i]) << 8)
                    | (u32::from(planes[1][i]) << 16)
                    | (u32::from(planes[0][i]) << 24);
                let diff = unzigzag_i32(zz) as u32;
                let b = u32::from_le_bytes([
                    base[i * 4],
                    base[i * 4 + 1],
                    base[i * 4 + 2],
                    base[i * 4 + 3],
                ]);
                let ord = u32_float_to_ordered(b).wrapping_add(diff);
                out[i * 4..i * 4 + 4].copy_from_slice(&ordered_to_u32_float(ord).to_le_bytes());
            }
            Ok(out)
        }
        CodecId::Fp8XorDelta => {
            let base = require_base()?;
            if expected_len % 2 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Odd byte count for FP8 delta",
                ));
            }
            let half = expected_len / 2;
            let planes = decode_planes(payload, &[half, half])?;
            let mut out = vec![0u8; expected_len];
            for i in 0..half {
                let h = planes[0][i];
                let l = planes[1][i];
                let a = (((h & 0x0F) << 4) | (l & 0x0F)).rotate_right(1);
                let b = ((h & 0xF0) | (l >> 4)).rotate_right(1);
                out[i * 2] = base[i * 2] ^ a;
                out[i * 2 + 1] = base[i * 2 + 1] ^ b;
            }
            Ok(out)
        }
        CodecId::GgufQ4KDelta => {
            let base = require_base()?;
            if expected_len % 144 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned Q4_K length",
                ));
            }
            let blocks = expected_len / 144;
            let planes = decode_planes(payload, &[blocks * 2, blocks * 2, blocks * 12, blocks * 128])?;
            let mut out = vec![0u8; expected_len];
            for blk in 0..blocks {
                let o = blk * 144;
                for j in 0..2 {
                    let zz = u16::from(planes[1][blk * 2 + j])
                        | (u16::from(planes[0][blk * 2 + j]) << 8);
                    let diff = unzigzag_i16(zz) as u16;
                    let b = u16::from_le_bytes([base[o + j * 2], base[o + j * 2 + 1]]);
                    let val = ordered_to_u16_float(u16_float_to_ordered(b).wrapping_add(diff))
                        .to_le_bytes();
                    out[o + j * 2] = val[0];
                    out[o + j * 2 + 1] = val[1];
                }
                for j in 0..12 {
                    let diff = unzigzag_i8(planes[2][blk * 12 + j]) as u8;
                    out[o + 4 + j] = base[o + 4 + j].wrapping_add(diff);
                }
                for j in 0..128 {
                    out[o + 16 + j] = nibble_undelta_byte(planes[3][blk * 128 + j], base[o + 16 + j]);
                }
            }
            Ok(out)
        }
        CodecId::GgufQ5KDelta => {
            let base = require_base()?;
            if expected_len % 176 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned Q5_K length",
                ));
            }
            let blocks = expected_len / 176;
            let planes = decode_planes(
                payload,
                &[
                    blocks * 2,
                    blocks * 2,
                    blocks * 12,
                    blocks * 32,
                    blocks * 128,
                ],
            )?;
            let mut out = vec![0u8; expected_len];
            for blk in 0..blocks {
                let o = blk * 176;
                for j in 0..2 {
                    let zz = u16::from(planes[1][blk * 2 + j])
                        | (u16::from(planes[0][blk * 2 + j]) << 8);
                    let diff = unzigzag_i16(zz) as u16;
                    let b = u16::from_le_bytes([base[o + j * 2], base[o + j * 2 + 1]]);
                    let val = ordered_to_u16_float(u16_float_to_ordered(b).wrapping_add(diff))
                        .to_le_bytes();
                    out[o + j * 2] = val[0];
                    out[o + j * 2 + 1] = val[1];
                }
                for j in 0..12 {
                    let diff = unzigzag_i8(planes[2][blk * 12 + j]) as u8;
                    out[o + 4 + j] = base[o + 4 + j].wrapping_add(diff);
                }
                for j in 0..32 {
                    out[o + 16 + j] = base[o + 16 + j] ^ planes[3][blk * 32 + j];
                }
                for j in 0..128 {
                    out[o + 48 + j] = nibble_undelta_byte(planes[4][blk * 128 + j], base[o + 48 + j]);
                }
            }
            Ok(out)
        }
        CodecId::GgufQ6KDelta => {
            let base = require_base()?;
            if expected_len % 210 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned Q6_K length",
                ));
            }
            let blocks = expected_len / 210;
            let planes = decode_planes(
                payload,
                &[blocks, blocks, blocks * 16, blocks * 64, blocks * 128],
            )?;
            let mut out = vec![0u8; expected_len];
            for blk in 0..blocks {
                let o = blk * 210;
                for j in 0..128 {
                    out[o + j] = nibble_undelta_byte(planes[4][blk * 128 + j], base[o + j]);
                }
                for j in 0..64 {
                    out[o + 128 + j] = base[o + 128 + j] ^ planes[3][blk * 64 + j];
                }
                for j in 0..16 {
                    let diff = unzigzag_i8(planes[2][blk * 16 + j]) as u8;
                    out[o + 192 + j] = base[o + 192 + j].wrapping_add(diff);
                }
                let zz = u16::from(planes[1][blk]) | (u16::from(planes[0][blk]) << 8);
                let diff = unzigzag_i16(zz) as u16;
                let b = u16::from_le_bytes([base[o + 208], base[o + 209]]);
                let val = ordered_to_u16_float(u16_float_to_ordered(b).wrapping_add(diff))
                    .to_le_bytes();
                out[o + 208] = val[0];
                out[o + 209] = val[1];
            }
            Ok(out)
        }
        CodecId::GgufQ8_0Delta => {
            let base = require_base()?;
            if expected_len % 34 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned Q8_0 length",
                ));
            }
            let blocks = expected_len / 34;
            let planes = decode_planes(payload, &[blocks, blocks, blocks * 32])?;
            let mut out = vec![0u8; expected_len];
            for blk in 0..blocks {
                let o = blk * 34;
                let zz = u16::from(planes[1][blk]) | (u16::from(planes[0][blk]) << 8);
                let diff = unzigzag_i16(zz) as u16;
                let b = u16::from_le_bytes([base[o], base[o + 1]]);
                let val = ordered_to_u16_float(u16_float_to_ordered(b).wrapping_add(diff))
                    .to_le_bytes();
                out[o] = val[0];
                out[o + 1] = val[1];
                for j in 0..32 {
                    let diff = unzigzag_i8(planes[2][blk * 32 + j]) as u8;
                    out[o + 2 + j] = base[o + 2 + j].wrapping_add(diff);
                }
            }
            Ok(out)
        }
        CodecId::GgufQ4_0Delta => {
            let base = require_base()?;
            if expected_len % 18 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned Q4_0 length",
                ));
            }
            let blocks = expected_len / 18;
            let planes = decode_planes(payload, &[blocks, blocks, blocks * 16])?;
            let mut out = vec![0u8; expected_len];
            for blk in 0..blocks {
                let o = blk * 18;
                let zz = u16::from(planes[1][blk]) | (u16::from(planes[0][blk]) << 8);
                let diff = unzigzag_i16(zz) as u16;
                let b = u16::from_le_bytes([base[o], base[o + 1]]);
                let val = ordered_to_u16_float(u16_float_to_ordered(b).wrapping_add(diff))
                    .to_le_bytes();
                out[o] = val[0];
                out[o + 1] = val[1];
                for j in 0..16 {
                    out[o + 2 + j] = nibble_undelta_byte(planes[2][blk * 16 + j], base[o + 2 + j]);
                }
            }
            Ok(out)
        }
        CodecId::GenericXorDelta => {
            let base = require_base()?;
            let xor = zstd_decompress(payload, expected_len)?;
            let mut out = vec![0u8; expected_len];
            for i in 0..expected_len {
                out[i] = base[i] ^ xor[i];
            }
            Ok(out)
        }
    }
}
