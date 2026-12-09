//! CPU experts of the MoE layers kept in system RAM (`--offload`, offload.rs).
//!
//! An offloaded layer's routed experts live in pinned host memory in the GPU's layout (the same bytes stream to the
//! GPU for long prefill chunks). For a decode step (or a chunk of a few tokens) the GPU computes the router and the
//! shared expert as usual and exports x (q8: int8 values with an f32 scale per 32) and the chosen experts of each row
//! to a host-mapped exchange block; a host function node then runs the routed experts here and writes each slot's
//! output (unweighted, as the GPU's `ed` rows), which the GPU copies back and sums as usual.
//!
//! The arithmetic follows the GPU's: int8 dot products of the decoded weights with the q8 activations, silu(gate) *
//! up, the hidden vector quantized per 32 values (scale amax / 127, roundf), then the down projection. Work runs on a
//! persistent thread pool in two phases (gate | up and the hidden vector, then down), AVX2 when available with a
//! scalar fallback. The sums run in another order than the GPU's, so results differ in the last bits.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use flashqwen_core::codecs;

/// Most rows (tokens) one call takes (the exchange block's size).
pub const CPU_ROWS: usize = 64;

/// Prefill chunks up to this many tokens run their offloaded layers here; longer ones copy the experts to the GPU
/// (FLASHQWEN_CPU_ROWS; at most CPU_ROWS). The copy of a layer's experts takes ~17 ms over PCIe 4.0, as long as
/// ~56 tokens of a layer on the CPU (measured on a Ryzen 9 5950X with dual-channel DDR4-3200).
pub fn cpu_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("FLASHQWEN_CPU_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(56).min(CPU_ROWS))
}

/// One expert tensor in host memory: `rows` rows of `k` values per expert, experts one after the other.
#[derive(Clone, Copy)]
pub struct CpuExp {
    pub ptr: *const u8,
    pub fmt: u32,
    pub rows: usize,
    pub k: usize,
}

unsafe impl Send for CpuExp {}
unsafe impl Sync for CpuExp {}

impl CpuExp {
    fn row_bytes(&self) -> usize {
        codecs::row_bytes(self.fmt, self.k)
    }

    /// row r of expert e
    #[inline]
    fn row(&self, e: usize, r: usize) -> *const u8 {
        unsafe { self.ptr.add((e * self.rows + r) * self.row_bytes()) }
    }
}

/// An offloaded layer: gate and up rows (of one stacked tensor, [gate | up] per expert, or of two) and down.
pub struct CpuLayer {
    pub gate: CpuExp,
    pub gate_r0: usize,
    pub up: CpuExp,
    pub up_r0: usize,
    pub down: CpuExp,
}

/// Offsets in the exchange block for `CPU_ROWS` rows: x [rows][d] int8 and [rows][d / 32] f32 scales, the experts
/// [rows][eu] i32, the output [rows][eu][d] f32.
#[derive(Clone, Copy)]
pub struct IoLayout {
    pub xq: usize,
    pub xd: usize,
    pub ids: usize,
    pub out: usize,
    pub bytes: usize,
}

impl IoLayout {
    pub fn new(d: usize, eu: usize) -> Self {
        let r = CPU_ROWS;
        let xd = (r * d).next_multiple_of(256);
        let ids = (xd + r * d / 32 * 4).next_multiple_of(256);
        let out = (ids + r * eu * 4).next_multiple_of(256);
        IoLayout { xq: 0, xd, ids, out, bytes: out + r * eu * d * 4 }
    }
}

/// Activations prepared for the native formats: the int8 values, and per 16 their scale and sum.
struct Acts {
    q: Vec<i8>,
    s16: Vec<f32>,
    sum16: Vec<i32>,
}

/// `x` (int8, quantized in groups of 32 with scales `xs`) for rows of k values.
fn acts(x: &[i8], xs: &[f32], k: usize) -> Acts {
    let mut a = Acts { q: x[..k].to_vec(), s16: Vec::with_capacity(k / 16), sum16: Vec::with_capacity(k / 16) };
    for i in 0..k / 16 {
        a.s16.push(xs[i / 2]);
        a.sum16.push(x[16 * i..16 * i + 16].iter().map(|&v| v as i32).sum());
    }
    a
}

/// Decode each group of 32 (codecs) and dot it with the activations.
fn dot_scalar(w: CpuExp, row: *const u8, a: &Acts) -> f32 {
    let row = unsafe { std::slice::from_raw_parts(row, w.row_bytes()) };
    let mut acc = 0f32;
    for g in 0..w.k / 32 {
        let q = codecs::g32(w.fmt, row, g);
        let x = &a.q[32 * g..32 * g + 32];
        let (mut lo, mut hi) = (0i32, 0i32);
        for i in 0..16 {
            lo += q.q[i] as i32 * x[i] as i32;
            hi += q.q[16 + i] as i32 * x[16 + i] as i32;
        }
        acc += a.s16[2 * g] * (q.s0 * lo as f32 - q.m * a.sum16[2 * g] as f32) + a.s16[2 * g + 1] * (q.s1 * hi as f32 - q.m * a.sum16[2 * g + 1] as f32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod avx2 {
    use super::{Acts, CpuExp};
    use flashqwen_core::codec_tables::*;
    use flashqwen_core::codecs::{self, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0R};
    use std::arch::x86_64::*;

    /// (tests) the generic per-group path for every format
    pub static GENERIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn f16(p: *const u8) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)))
    }

    /// Group g of a row as 32 int8 values + (s0, s1, m): the common formats vectorized, the others through the scalar
    /// decoder.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn g32(id: u32, row: *const u8, g: usize, k: usize) -> (__m256i, f32, f32, f32) {
        let m4 = _mm256_set1_epi8(0x0F);
        let j = g % 8;
        match id {
            Q4_K | Q5_K => {
                let bs = if id == Q4_K { 144 } else { 176 };
                let b = row.add(g / 8 * bs);
                let qs = _mm256_loadu_si256(b.add(if id == Q4_K { 16 } else { 48 } + 32 * (j / 2)) as *const __m256i);
                let mut q = if j & 1 == 1 { _mm256_and_si256(_mm256_srli_epi16(qs, 4), m4) } else { _mm256_and_si256(qs, m4) };
                if id == Q5_K {
                    let qh = _mm256_loadu_si256(b.add(16) as *const __m256i);
                    let bit = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(j as i32)), _mm256_set1_epi8(1));
                    q = _mm256_or_si256(q, _mm256_slli_epi16(bit, 4));
                }
                let sc = std::slice::from_raw_parts(b.add(4), 12);
                let (d, mn) = if j < 4 { (sc[j] & 63, sc[j + 4] & 63) } else { ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) };
                let s = f16(b) * d as f32;
                (q, s, s, f16(b.add(2)) * mn as f32)
            }
            Q6_K => {
                let b = row.add(g / 8 * 210);
                let (h, jj) = (j / 4, j % 4);
                let ql = _mm256_loadu_si256(b.add(64 * h + 32 * (jj & 1)) as *const __m256i);
                let ql = _mm256_and_si256(_mm256_srl_epi16(ql, _mm_cvtsi32_si128(4 * (jj as i32 >> 1))), m4);
                let qh = _mm256_loadu_si256(b.add(128 + 32 * h) as *const __m256i);
                let qh = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * jj as i32)), _mm256_set1_epi8(3));
                let q = _mm256_sub_epi8(_mm256_or_si256(ql, _mm256_slli_epi16(qh, 4)), _mm256_set1_epi8(32));
                let d = f16(b.add(208));
                let sc = b.add(192 + 8 * h + 2 * jj) as *const i8;
                (q, d * *sc as f32, d * *sc.add(1) as f32, 0.0)
            }
            Q3_K => {
                let b = row.add(g / 8 * 110);
                let (n, jj) = (j / 4, j % 4);
                let qs = _mm256_loadu_si256(b.add(32 + 32 * n) as *const __m256i);
                let hm = _mm256_loadu_si256(b as *const __m256i);
                let v = _mm256_and_si256(_mm256_srl_epi16(qs, _mm_cvtsi32_si128(2 * jj as i32)), _mm256_set1_epi8(3));
                let h = _mm256_and_si256(_mm256_srl_epi16(hm, _mm_cvtsi32_si128((4 * n + jj) as i32)), _mm256_set1_epi8(1));
                let q = _mm256_sub_epi8(v, _mm256_slli_epi16(_mm256_xor_si256(h, _mm256_set1_epi8(1)), 2));
                let rd = |o: usize| (b.add(o) as *const u32).read_unaligned();
                let (a0, a1, tmp) = (rd(96), rd(100), rd(104));
                let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
                let aux = [(a0 & k2) | ((tmp & k1) << 4), (a1 & k2) | (((tmp >> 2) & k1) << 4), ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4), ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4)];
                let sc = |i: usize| ((aux[i / 4] >> (8 * (i % 4))) & 0xff) as i32 - 32;
                let d = f16(b.add(108));
                (q, d * sc(8 * n + 2 * jj) as f32, d * sc(8 * n + 2 * jj + 1) as f32, 0.0)
            }
            IQ2_XXS => {
                let b = row.add(g / 8 * 66);
                let a0 = (b.add(2 + 8 * j) as *const u32).read_unaligned();
                let a1 = (b.add(6 + 8 * j) as *const u32).read_unaligned();
                let gr = |l: u32| IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize];
                let sg = |l: u32| KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                let s = f16(b) * (0.5 + (a1 >> 28) as f32) * 0.25;
                (signed32([gr(0), gr(1), gr(2), gr(3)], [sg(0), sg(1), sg(2), sg(3)]), s, s, 0.0)
            }
            IQ2_XS => {
                let b = row.add(g / 8 * 74);
                let v = |l: usize| (b.add(2 + 8 * j + 2 * l) as *const u16).read_unaligned();
                let gr = |l: usize| IQ2XS_GRID[(v(l) & 511) as usize];
                let sg = |l: usize| KSIGNS_IQ2XS[(v(l) >> 9) as usize];
                let (d, sc) = (f16(b), *b.add(66 + j));
                (signed32([gr(0), gr(1), gr(2), gr(3)], [sg(0), sg(1), sg(2), sg(3)]), d * (0.5 + (sc & 15) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25, 0.0)
            }
            IQ2_S => {
                let b = row.add(g / 8 * 82);
                let qh = *b.add(66 + j) as usize;
                let gr = |l: usize| IQ2S_GRID[*b.add(2 + 4 * j + l) as usize | ((qh << (8 - 2 * l)) & 0x300)];
                let sg = |l: usize| *b.add(34 + 4 * j + l);
                let (d, sc) = (f16(b), *b.add(74 + j));
                (signed32([gr(0), gr(1), gr(2), gr(3)], [sg(0), sg(1), sg(2), sg(3)]), d * (0.5 + (sc & 15) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25, 0.0)
            }
            IQ3_XXS => {
                let b = row.add(g / 8 * 98);
                let aux = (b.add(66 + 4 * j) as *const u32).read_unaligned();
                let gr = |l: usize| IQ3XXS_GRID[*b.add(2 + 8 * j + 2 * l) as usize] as u64 | ((IQ3XXS_GRID[*b.add(3 + 8 * j + 2 * l) as usize] as u64) << 32);
                let sg = |l: u32| KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let s = f16(b) * (0.5 + (aux >> 28) as f32) * 0.5;
                (signed32([gr(0), gr(1), gr(2), gr(3)], [sg(0), sg(1), sg(2), sg(3)]), s, s, 0.0)
            }
            IQ3_S => {
                let b = row.add(g / 8 * 110);
                let qh = *b.add(66 + j) as usize;
                let gr = |l: usize| {
                    let i1 = *b.add(2 + 8 * j + 2 * l) as usize | ((qh << (8 - 2 * l)) & 256);
                    let i2 = *b.add(3 + 8 * j + 2 * l) as usize | ((qh << (7 - 2 * l)) & 256);
                    IQ3S_GRID[i1] as u64 | ((IQ3S_GRID[i2] as u64) << 32)
                };
                let sg = |l: usize| *b.add(74 + 4 * j + l);
                let sc = (*b.add(106 + j / 2) >> (4 * (j & 1))) & 15;
                let s = f16(b) * (1 + 2 * sc as i32) as f32;
                (signed32([gr(0), gr(1), gr(2), gr(3)], [sg(0), sg(1), sg(2), sg(3)]), s, s, 0.0)
            }
            IQ1_S => {
                let b = row.add(g / 8 * 50);
                let qh = (b.add(34 + 2 * j) as *const u16).read_unaligned() as usize;
                let gr = |l: usize| IQ1S_GRID[*b.add(2 + 4 * j + l) as usize | (((qh >> (3 * l)) & 7) << 8)] as i64;
                let q = _mm256_set_epi64x(gr(3), gr(2), gr(1), gr(0));
                let dl = f16(b) * (2 * ((qh >> 12) & 7) + 1) as f32;
                (q, dl, dl, -dl * if qh & 0x8000 != 0 { -0.125 } else { 0.125 })
            }
            IQ4_NL | MXFP4 | IQ4_XS => {
                let (qs, s) = match id {
                    IQ4_NL => {
                        let b = row.add(g * 18);
                        (b.add(2), f16(b))
                    }
                    MXFP4 => {
                        let b = row.add(g * 17);
                        let e = *b as u32;
                        (b.add(1), f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { (e - 1) << 23 }))
                    }
                    _ => {
                        let b = row.add(g / 8 * 136);
                        let sh = (b.add(2) as *const u16).read_unaligned() as u32;
                        let ls = ((*b.add(4 + j / 2) as u32 >> (4 * (j % 2))) & 15) | (((sh >> (2 * j)) & 3) << 4);
                        (b.add(8 + 16 * j), f16(b) * (ls as i32 - 32) as f32)
                    }
                };
                let t = if id == MXFP4 { &KVALUES_FP4 } else { &KVALUES_IQ4NL };
                let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr() as *const __m128i));
                let v = _mm_loadu_si128(qs as *const __m128i);
                let m4 = _mm_set1_epi8(0x0F);
                let idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(v, m4));
                (_mm256_shuffle_epi8(lut, idx), s, s, 0.0)
            }
            Q8_0R => {
                let b = row.add(g / 8 * 272);
                let s = f16(b.add(2 * j));
                (_mm256_loadu_si256(b.add(16 + 32 * j) as *const __m256i), s, s, 0.0)
            }
            _ => {
                let r = codecs::g32(id, std::slice::from_raw_parts(row, codecs::row_bytes(id, k)), g);
                (_mm256_loadu_si256(r.q.as_ptr() as *const __m256i), r.s0, r.s1, r.m)
            }
        }
    }

    /// 4 x 8 grid bytes, negated where the matching sign byte has a bit set (bit i -> value i of the 8)
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn signed32(grid: [u64; 4], signs: [u8; 4]) -> __m256i {
        let gv = _mm256_set_epi64x(grid[3] as i64, grid[2] as i64, grid[1] as i64, grid[0] as i64);
        let mk = |s: u8| SIGN_MASK64[s as usize] as i64;
        let m = _mm256_set_epi64x(mk(signs[3]), mk(signs[2]), mk(signs[1]), mk(signs[0]));
        _mm256_sub_epi8(_mm256_xor_si256(gv, m), m)
    }

    /// sign byte -> 8 byte masks (0xFF where the bit is set)
    static SIGN_MASK64: [u64; 256] = {
        let mut t = [0u64; 256];
        let mut i = 0;
        while i < 256 {
            let mut k = 0;
            while k < 8 {
                if i & (1 << k) != 0 {
                    t[i] |= 0xFFu64 << (8 * k);
                }
                k += 1;
            }
            i += 1;
        }
        t
    };

    /// IQ4_XS a super-block (256 values) at a time: its scales decoded once, two accumulators. The activations'
    /// scale is per 32 (both halves of a group share it).
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_iq4xs(row: *const u8, k: usize, a: &Acts) -> f32 {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
        let m4 = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 2];
        for sb in 0..k / 256 {
            let b = row.add(sb * 136);
            let d = f16(b);
            let sh = (b.add(2) as *const u16).read_unaligned() as u32;
            let sl = (b.add(4) as *const u32).read_unaligned();
            for j in 0..8 {
                let g = 8 * sb + j;
                let ls = ((sl >> (4 * j)) & 15) | (((sh >> (2 * j)) & 3) << 4);
                let v = _mm_loadu_si128(b.add(8 + 16 * j) as *const __m128i);
                let q = _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(v, m4)));
                let x = _mm256_loadu_si256(a.q.as_ptr().add(32 * g) as *const __m256i);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(x, q)), ones);
                let sc = _mm256_set1_ps(d * (ls as i32 - 32) as f32 * a.s16[2 * g]);
                acc[j & 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), sc, acc[j & 1]);
            }
        }
        hsum(_mm256_add_ps(acc[0], acc[1]))
    }

    /// Q4_K a super-block at a time: the 4-bit values are unsigned (no sign juggling), one 32-byte load gives two
    /// groups (low and high nibbles), the minimums through the activations' sums.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4k(row: *const u8, k: usize, a: &Acts) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 2];
        let mut moff = 0f32;
        for sb in 0..k / 256 {
            let b = row.add(sb * 144);
            let (d, dmin) = (f16(b), f16(b.add(2)));
            let sc = std::slice::from_raw_parts(b.add(4), 12);
            for jp in 0..4 {
                let qs = _mm256_loadu_si256(b.add(16 + 32 * jp) as *const __m256i);
                for h in 0..2 {
                    let j = 2 * jp + h;
                    let g = 8 * sb + j;
                    let (s6, m6) = if j < 4 { (sc[j] & 63, sc[j + 4] & 63) } else { ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) };
                    let q = if h == 0 { _mm256_and_si256(qs, m4) } else { _mm256_and_si256(_mm256_srli_epi16(qs, 4), m4) };
                    let x = _mm256_loadu_si256(a.q.as_ptr().add(32 * g) as *const __m256i);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                    let xs = a.s16[2 * g];
                    acc[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * s6 as f32 * xs), acc[h]);
                    moff += dmin * m6 as f32 * xs * (a.sum16[2 * g] + a.sum16[2 * g + 1]) as f32;
                }
            }
        }
        hsum(_mm256_add_ps(acc[0], acc[1])) - moff
    }

    /// Q5_K a super-block at a time: Q4_K's layout plus a 5th bit per value from the 32 qh bytes (bit j for group j),
    /// loaded once per super-block; the values stay unsigned (0..31).
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q5k(row: *const u8, k: usize, a: &Acts) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let one8 = _mm256_set1_epi8(1);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 2];
        let mut moff = 0f32;
        for sb in 0..k / 256 {
            let b = row.add(sb * 176);
            let (d, dmin) = (f16(b), f16(b.add(2)));
            let sc = std::slice::from_raw_parts(b.add(4), 12);
            let qh = _mm256_loadu_si256(b.add(16) as *const __m256i);
            for jp in 0..4 {
                let qs = _mm256_loadu_si256(b.add(48 + 32 * jp) as *const __m256i);
                for h in 0..2 {
                    let j = 2 * jp + h;
                    let g = 8 * sb + j;
                    let (s6, m6) = if j < 4 { (sc[j] & 63, sc[j + 4] & 63) } else { ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) };
                    let lo = if h == 0 { _mm256_and_si256(qs, m4) } else { _mm256_and_si256(_mm256_srli_epi16(qs, 4), m4) };
                    let hi = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(j as i32)), one8);
                    let q = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
                    let x = _mm256_loadu_si256(a.q.as_ptr().add(32 * g) as *const __m256i);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                    let xs = a.s16[2 * g];
                    acc[h] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * s6 as f32 * xs), acc[h]);
                    moff += dmin * m6 as f32 * xs * (a.sum16[2 * g] + a.sum16[2 * g + 1]) as f32;
                }
            }
        }
        hsum(_mm256_add_ps(acc[0], acc[1])) - moff
    }

    /// Q6_K a half super-block (128 values) at a time: three 32-byte loads (two of ql, one of qh) give its 4 groups.
    /// The values stay unsigned (0..63, no sign juggling); the -32 goes through the activations' per-16 sums. A scale
    /// per 16: the low 128-bit lane of a group's products holds its first 16 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q6k(row: *const u8, k: usize, a: &Acts) -> f32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let m2 = _mm256_set1_epi8(3);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 2];
        let mut off = 0f32;
        for sb in 0..k / 256 {
            let b = row.add(sb * 210);
            let d = f16(b.add(208));
            let scs = b.add(192) as *const i8;
            for h in 0..2 {
                let ql0 = _mm256_loadu_si256(b.add(64 * h) as *const __m256i);
                let ql1 = _mm256_loadu_si256(b.add(64 * h + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(b.add(128 + 32 * h) as *const __m256i);
                for jj in 0..4 {
                    let g = 8 * sb + 4 * h + jj;
                    let ql = if jj & 1 == 0 { ql0 } else { ql1 };
                    let lo = if jj < 2 { _mm256_and_si256(ql, m4) } else { _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4) };
                    let hi = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * jj as i32)), m2);
                    let q = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
                    let x = _mm256_loadu_si256(a.q.as_ptr().add(32 * g) as *const __m256i);
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                    let (s0, s1) = (d * *scs.add(8 * h + 2 * jj) as f32 * a.s16[2 * g], d * *scs.add(8 * h + 2 * jj + 1) as f32 * a.s16[2 * g + 1]);
                    acc[jj & 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0)), acc[jj & 1]);
                    off += 32.0 * (s0 * a.sum16[2 * g] as f32 + s1 * a.sum16[2 * g + 1] as f32);
                }
            }
        }
        hsum(_mm256_add_ps(acc[0], acc[1])) - off
    }

    /// Per group, the int8 dot of the decoded values with the activations (|q| x sign-adjusted x), scales per 16,
    /// offsets through the per-16 activation sums.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot(w: CpuExp, row: *const u8, a: &Acts) -> f32 {
        if w.k % 256 == 0 && !GENERIC.load(std::sync::atomic::Ordering::Relaxed) {
            match w.fmt {
                IQ4_XS => return dot_iq4xs(row, w.k, a),
                Q4_K => return dot_q4k(row, w.k, a),
                Q5_K => return dot_q5k(row, w.k, a),
                Q6_K => return dot_q6k(row, w.k, a),
                _ => {}
            }
        }
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut moff = 0f32;
        for g in 0..w.k / 32 {
            let (q, s0, s1, m) = g32(w.fmt, row, g, w.k);
            let x = _mm256_loadu_si256(a.q.as_ptr().add(32 * g) as *const __m256i);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(x, q)), ones);
            let (xa, xb) = (a.s16[2 * g], a.s16[2 * g + 1]);
            let sc = _mm256_set_m128(_mm_set1_ps(s1 * xb), _mm_set1_ps(s0 * xa));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), sc, acc);
            moff += m * (xa * a.sum16[2 * g] as f32 + xb * a.sum16[2 * g + 1] as f32);
        }
        hsum(acc) - moff
    }
}

/// A persistent pool: `run(f)` calls f(i) for every worker i in 0..n (the caller is worker 0) and returns when all
/// are done. Idle workers spin briefly (offloaded layers of a step come ~100 us apart), then sleep.
pub struct Pool {
    n: usize,
    shared: Arc<PoolShared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

struct PoolShared {
    epoch: AtomicUsize,
    pending: AtomicUsize,
    job: Mutex<Option<JobPtr>>,
    wake: Condvar,
    stop: AtomicBool,
}

#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(usize) + Sync));
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

impl Pool {
    pub fn new(n: usize) -> Self {
        let n = n.max(1);
        let shared = Arc::new(PoolShared { epoch: AtomicUsize::new(0), pending: AtomicUsize::new(0), job: Mutex::new(None), wake: Condvar::new(), stop: AtomicBool::new(false) });
        let threads = (1..n)
            .map(|i| {
                let sh = shared.clone();
                std::thread::Builder::new().name(format!("flashqwen-cpu-{i}")).spawn(move || worker(sh, i)).expect("spawn CPU worker")
            })
            .collect();
        Self { n, shared, threads }
    }

    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.n == 1 {
            f(0);
            return;
        }
        // SAFETY: the job pointer is only used until `pending` reaches 0, which happens before this returns
        let ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
        // publish, bump and notify under the job mutex: a sleeping worker checks `epoch` and enters its wait under it,
        // so the bump cannot land between its check and its wait (a lost wakeup would hang the CUDA stream)
        {
            let mut job = self.shared.job.lock().unwrap();
            *job = Some(JobPtr(ptr));
            self.shared.pending.store(self.n - 1, Ordering::Release);
            self.shared.epoch.fetch_add(1, Ordering::AcqRel);
            self.shared.wake.notify_all();
        }
        f(0);
        while self.shared.pending.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

fn worker(sh: Arc<PoolShared>, i: usize) {
    let mut seen = 0usize;
    loop {
        // spin, then sleep until the epoch changes
        let t0 = Instant::now();
        let mut g = sh.epoch.load(Ordering::Acquire);
        while g == seen && t0.elapsed() < Duration::from_micros(400) {
            std::hint::spin_loop();
            g = sh.epoch.load(Ordering::Acquire);
        }
        if g == seen {
            let mut lock = sh.job.lock().unwrap();
            while sh.epoch.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
                lock = sh.wake.wait(lock).unwrap();
            }
            drop(lock);
            g = sh.epoch.load(Ordering::Acquire);
        }
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        seen = g;
        let job = sh.job.lock().unwrap().expect("job");
        unsafe { (*job.0)(i) };
        sh.pending.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _l = self.shared.job.lock().unwrap();
            self.shared.wake.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Default worker count: the physical cores (half the logical CPUs on SMT machines), at most 16. On a 16-core Ryzen
/// with dual-channel DDR4, 16 threads beat 8 by 4-7% per offloaded layer (IQ4_XS, Q4_K, Q5_K, Q6_K experts).
/// FLASHQWEN_CPU_THREADS sets it.
pub fn threads() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    std::env::var("FLASHQWEN_CPU_THREADS").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or((logical / 2).clamp(1, 16))
}

/// The CPU expert executor: the offloaded layers (None for the others), the pool and the exchange block.
pub struct CpuMoe {
    pub layers: Vec<Option<CpuLayer>>,
    pool: Pool,
    avx2: bool,
    d: usize,
    ff: usize,
    eu: usize,
    io: *mut u8,
    pub lay: IoLayout,
    /// set when a call panicked (its output was zeroed)
    pub failed: AtomicBool,
    /// layer visits and their total time (ns)
    pub calls: AtomicU64,
    pub nanos: AtomicU64,
}

unsafe impl Send for CpuMoe {}
unsafe impl Sync for CpuMoe {}

/// User data of a host function node: run `rows` rows of layer `layer`.
pub struct HostCb {
    pub moe: *const CpuMoe,
    pub layer: usize,
    pub rows: usize,
}

/// CUDA host function: the routed experts of `HostCb::layer` on the exchange block. Never unwinds into the driver.
///
/// # Safety
/// `p` must point to a live HostCb whose CpuMoe is alive, and nothing else may touch the exchange block meanwhile.
pub unsafe extern "C" fn host_cb(p: *mut std::ffi::c_void) {
    let cb = unsafe { &*(p as *const HostCb) };
    let moe = unsafe { &*cb.moe };
    let t0 = Instant::now();
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| moe.run(cb.layer, cb.rows))).is_err() {
        unsafe { std::ptr::write_bytes(moe.io.add(moe.lay.out), 0, cb.rows * moe.eu * moe.d * 4) };
        moe.failed.store(true, Ordering::Release);
    }
    moe.nanos.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    moe.calls.fetch_add(1, Ordering::Relaxed);
}

/// (diagnostics) print the time of each phase
static PHASES: AtomicBool = AtomicBool::new(false);

/// Shared mutable pointer for disjoint parallel writes.
#[derive(Clone, Copy)]
struct SPtr<T>(*mut T);
unsafe impl<T> Send for SPtr<T> {}
unsafe impl<T> Sync for SPtr<T> {}

impl CpuMoe {
    /// `io`: the exchange block (host address, `IoLayout::new(d, eu).bytes` bytes).
    pub fn new(layers: Vec<Option<CpuLayer>>, d: usize, ff: usize, eu: usize, io: *mut u8, threads: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        let avx2 = avx2 && std::env::var_os("FLASHQWEN_CPU_SCALAR").is_none();
        Self { layers, pool: Pool::new(threads), avx2, d, ff, eu, io, lay: IoLayout::new(d, eu), failed: AtomicBool::new(false), calls: AtomicU64::new(0), nanos: AtomicU64::new(0) }
    }

    pub fn threads(&self) -> usize {
        self.pool.n
    }

    pub fn simd(&self) -> &'static str {
        if self.avx2 { "AVX2" } else { "scalar" }
    }

    #[inline]
    fn dot(&self, w: CpuExp, row: *const u8, a: &Acts) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            return unsafe { avx2::dot(w, row, a) };
        }
        dot_scalar(w, row, a)
    }

    /// The routed experts of offloaded layer `li` for `rows` rows of the exchange block: each row's eu slots' outputs.
    pub fn run(&self, li: usize, rows: usize) {
        let layer = self.layers[li].as_ref().expect("layer not offloaded");
        let (d, ff, eu) = (self.d, self.ff, self.eu);
        assert!(rows <= CPU_ROWS);
        let io = self.io;
        let (xq, xd, ids) = unsafe {
            (
                std::slice::from_raw_parts(io.add(self.lay.xq) as *const i8, rows * d),
                std::slice::from_raw_parts(io.add(self.lay.xd) as *const f32, rows * d / 32),
                std::slice::from_raw_parts(io.add(self.lay.ids) as *const i32, rows * eu),
            )
        };
        let sel: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        let ax: Vec<Acts> = (0..rows).map(|r| acts(&xq[r * d..(r + 1) * d], &xd[r * d / 32..(r + 1) * d / 32], d)).collect();
        let (mut hq, mut hd) = (vec![0i8; rows * eu * ff], vec![0f32; rows * eu * ff / 32]);
        let (hqp, hdp) = (SPtr(hq.as_mut_ptr()), SPtr(hd.as_mut_ptr()));
        let nt = self.pool.n;
        // phase 1: units of (row, slot, 32 features): 32 gate and 32 up rows -> 32 quantized hidden values
        let units = rows * eu * (ff / 32);
        let tp = Instant::now();
        self.pool.run(&|ti| {
            let (hqp, hdp) = (hqp, hdp);
            for u in (ti * units / nt)..((ti + 1) * units / nt) {
                let (rs, fg) = (u / (ff / 32), u % (ff / 32));
                let (e, a) = (sel[rs], &ax[rs / eu]);
                let mut h = [0f32; 32];
                for (i, hv) in h.iter_mut().enumerate() {
                    let fi = 32 * fg + i;
                    let g = self.dot(layer.gate, layer.gate.row(e, layer.gate_r0 + fi), a);
                    let up = self.dot(layer.up, layer.up.row(e, layer.up_r0 + fi), a);
                    *hv = g / (1.0 + (-g).exp()) * up;
                }
                // as fq_swiglu_q8: d = amax / 127, q = roundf(v / d)
                let amax = h.iter().fold(0f32, |m, v| m.max(v.abs()));
                let sd = amax / 127.0;
                unsafe {
                    for (i, &v) in h.iter().enumerate() {
                        *hqp.0.add(rs * ff + 32 * fg + i) = if amax == 0.0 { 0 } else { (v / sd).round() as i8 };
                    }
                    *hdp.0.add(rs * (ff / 32) + fg) = sd;
                }
            }
        });
        // phase 2: output n of slot rs = W_down[e][n] . h[rs]; each thread a range of n for every slot (a contiguous
        // run of one expert's rows at a time)
        let t_p1 = tp.elapsed();
        let hacts: Vec<Acts> = (0..rows * eu).map(|rs| acts(&hq[rs * ff..(rs + 1) * ff], &hd[rs * (ff / 32)..(rs + 1) * (ff / 32)], ff)).collect();
        let out = SPtr(unsafe { io.add(self.lay.out) } as *mut f32);
        self.pool.run(&|ti| {
            let out = out;
            let (n0, n1) = (ti * d / nt, (ti + 1) * d / nt);
            for (rs, a) in hacts.iter().enumerate() {
                let e = sel[rs];
                for n in n0..n1 {
                    let v = self.dot(layer.down, layer.down.row(e, n), a);
                    unsafe { *out.0.add(rs * d + n) = v };
                }
            }
        });
        if PHASES.load(Ordering::Relaxed) {
            eprintln!("  layer {li}: phase 1 {:.0} us, phase 2 {:.0} us", t_p1.as_secs_f64() * 1e6, (tp.elapsed() - t_p1).as_secs_f64() * 1e6);
        }
    }

    /// (bench) Microseconds per call of layer `li` for `rows` rows with random routing and activations.
    pub fn bench(&self, li: usize, rows: usize, n_exp: usize, iters: usize) -> f64 {
        let (d, eu) = (self.d, self.eu);
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        unsafe {
            for i in 0..rows * d {
                *(self.io.add(self.lay.xq + i) as *mut i8) = (rnd() % 255) as i8;
            }
            for i in 0..rows * d / 32 {
                *(self.io.add(self.lay.xd) as *mut f32).add(i) = 0.01;
            }
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            for i in 0..rows * eu {
                unsafe { *(self.io.add(self.lay.ids) as *mut i32).add(i) = (rnd() % n_exp) as i32 };
            }
            self.run(li, rows);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        if std::env::var_os("FLASHQWEN_CPU_DIAG").is_some() {
            // the same experts every time (from the caches), and a plain parallel read of as many bytes
            for i in 0..rows * eu {
                unsafe { *(self.io.add(self.lay.ids) as *mut i32).add(i) = i as i32 };
            }
            self.run(li, rows);
            let t1 = Instant::now();
            for _ in 0..iters {
                self.run(li, rows);
            }
            let hot = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            PHASES.store(true, Ordering::Relaxed);
            eprintln!(" hot:");
            self.run(li, rows);
            self.run(li, rows);
            PHASES.store(false, Ordering::Relaxed);
            let l = self.layers[li].as_ref().unwrap();
            let per_e = l.gate.rows * l.gate.row_bytes() + if l.up.ptr == l.gate.ptr { 0 } else { l.up.rows * l.up.row_bytes() } + l.down.rows * l.down.row_bytes();
            let bytes = per_e * eu;
            let nt = self.pool.n;
            let sink = AtomicU64::new(0);
            let base = SPtr(l.gate.ptr as *mut u8);
            let t2 = Instant::now();
            for it in 0..iters {
                let off = (it % 16) * bytes;
                self.pool.run(&|ti| {
                    let base = base;
                    let (lo, hi) = (ti * bytes / nt / 64 * 64, (ti + 1) * bytes / nt / 64 * 64);
                    let mut acc = 0u64;
                    let mut p = lo;
                    while p < hi {
                        acc = acc.wrapping_add(unsafe { (base.0.add(off + p) as *const u64).read_volatile() });
                        p += 64;
                    }
                    sink.fetch_add(acc, Ordering::Relaxed);
                });
            }
            let raw = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
            PHASES.store(true, Ordering::Relaxed);
            eprintln!(" cold:");
            for i in 0..rows * eu {
                unsafe { *(self.io.add(self.lay.ids) as *mut i32).add(i) = (rnd() % n_exp) as i32 };
            }
            self.run(li, rows);
            self.run(li, rows);
            PHASES.store(false, Ordering::Relaxed);
            eprintln!(
                "cpu experts: {us:.0} us ({:.1} GB/s), hot {hot:.0} us, plain read of the same {:.1} MB {raw:.0} us ({:.1} GB/s)",
                bytes as f64 * rows as f64 / us / 1e3,
                bytes as f64 / 1e6,
                bytes as f64 / raw / 1e3
            );
        }
        us
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The AVX2 dot product equals the scalar one for the formats the experts come in.
    #[test]
    fn avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")) {
                return;
            }
            let k = 512;
            let mut seed = 7u64;
            let mut rnd = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as u8
            };
            // q8 activations are in -127..=127 (never -128)
            let x: Vec<i8> = (0..k).map(|_| (rnd() as i8).max(-127)).collect();
            let xs: Vec<f32> = (0..k / 32).map(|i| 0.01 + i as f32 * 1e-3).collect();
            let a = acts(&x, &xs, k);
            for fmt in [codecs::Q4_K, codecs::Q5_K, codecs::Q6_K, codecs::IQ4_XS, codecs::Q8_0R, codecs::Q3_K, codecs::IQ3_S, codecs::IQ2_XXS] {
                let mut row: Vec<u8> = (0..codecs::row_bytes(fmt, k)).map(|_| rnd()).collect();
                // sane f16 scales (bytes 0..1 of a super-block, or the 8 scales of a Q8_0R block)
                let bs = codecs::row_bytes(fmt, 256);
                for b in row.chunks_mut(bs) {
                    let n = if fmt == codecs::Q8_0R { 8 } else if fmt == codecs::Q6_K { 0 } else { 2 };
                    for i in 0..n {
                        b[2 * i..2 * i + 2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
                    }
                    if fmt == codecs::Q6_K {
                        let o = bs - 2;
                        b[o..o + 2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
                    }
                    if fmt == codecs::Q3_K {
                        let o = bs - 2;
                        b[o..o + 2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
                    }
                }
                let w = CpuExp { ptr: row.as_ptr(), fmt, rows: 1, k };
                let s = dot_scalar(w, row.as_ptr(), &a);
                let v = unsafe { avx2::dot(w, row.as_ptr(), &a) };
                assert!((s - v).abs() <= 1e-3 * s.abs().max(1.0), "format {fmt}: scalar {s} vs avx2 {v}");
                avx2::GENERIC.store(true, std::sync::atomic::Ordering::Relaxed);
                let v = unsafe { avx2::dot(w, row.as_ptr(), &a) };
                avx2::GENERIC.store(false, std::sync::atomic::Ordering::Relaxed);
                assert!((s - v).abs() <= 1e-3 * s.abs().max(1.0), "format {fmt}: scalar {s} vs generic avx2 {v}");
            }
        }
    }
}

#[cfg(test)]
mod bench_dot {
    use super::*;

    /// (timing) cargo test --release -p flashqwen-engine bench_dot -- --ignored --nocapture
    #[test]
    #[ignore]
    fn dot_speed() {
        #[cfg(target_arch = "x86_64")]
        for fmt in [codecs::IQ4_XS, codecs::Q4_K, codecs::Q5_K, codecs::Q6_K, codecs::Q8_0R] {
            let k = 2048;
            let x: Vec<i8> = (0..k).map(|i| ((i * 37) % 255) as i8).map(|v| v.max(-127)).collect();
            let xs = vec![0.01f32; k / 32];
            let a = acts(&x, &xs, k);
            let rows = 64;
            let data: Vec<u8> = (0..codecs::row_bytes(fmt, k) * rows).map(|i| (i * 131 % 251) as u8).collect();
            let w = CpuExp { ptr: data.as_ptr(), fmt, rows, k };
            for generic in [false, true] {
                avx2::GENERIC.store(generic, Ordering::Relaxed);
                let t0 = Instant::now();
                let mut s = 0f32;
                let n = 200_000;
                for i in 0..n {
                    s += unsafe { avx2::dot(w, w.row(0, i % rows), &a) };
                }
                let ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
                eprintln!("format {fmt} generic {generic}: {ns:.1} ns per {k}-value dot ({:.2} ns per group) [{s}]", ns / (k / 32) as f64);
            }
            avx2::GENERIC.store(false, Ordering::Relaxed);
        }
    }
}
