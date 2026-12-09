#pragma once
// Native GGUF block formats decoded 32 values ("one group") at a time (ported from InklingEngine). A group decodes to
//     w_i = s_i * q_i - m,   q_i int8,   s_i = s0 for i < 16, s1 for i >= 16,
// so a dot product with int8 activations x (scale xa for the first 16, xb for the last 16) is
//     xa * (s0 * sum_lo(q x) - m * sum_lo(x)) + xb * (s1 * sum_hi(q x) - m * sum_hi(x)).
// Formats are identified by their ggml type id. Weights stay in the file's block layout (no repack); buffers holding
// them are padded so the unaligned 32-bit loads below may read up to 4 bytes past the last block. Expert tensors of
// the low-bit formats are instead repacked at load ("split" layout, code = ggml id + SPLIT, see RowP).
#include "common.cuh"
#include "codec_tables.cuh"

namespace cdc {

enum : int { Q4_0 = 2, Q8_0 = 8, Q5_0 = 6, Q5_1 = 7, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20,
             IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, MXFP4 = 39, Q2_0 = 42, Q8_0R = 108 };

struct G32 {
    int q[8];  // 32 int8, little-endian in 8 words
    float s0, s1, m;
};

__host__ __device__ constexpr int blk_elems(int f) { return f == 2 || f == 8 || f == 20 || f == 39 || f == 6 || f == 7 ? 32 : f == 42 ? 64 : 256; }
__host__ __device__ constexpr int blk_bytes(int f) {
    return f == 108 ? 272 : f == 2 ? 18 : f == 8 ? 34 : f == 6 ? 22 : f == 7 ? 24 : f == 29 ? 56 : f == Q3_K ? 110 : f == Q4_K ? 144 : f == Q5_K ? 176 : f == Q6_K ? 210 : f == 16 ? 66 : f == 17 ? 74 : f == 18 ? 98
         : f == 19 ? 50 : f == 20 ? 18 : f == 21 ? 110 : f == 22 ? 82 : f == 23 ? 136 : f == 39 ? 17 : f == 42 ? 18 : 0;
}
__host__ __device__ inline size_t row_bytes(int f, int k) { return (size_t)(k / blk_elems(f)) * blk_bytes(f); }

__device__ __forceinline__ float h2f(uint16_t x) { return __half2float(__ushort_as_half(x)); }
// Plain loads, not __ldg (measured ~1% faster in the generic decode kernels).
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return *reinterpret_cast<const unsigned short*>(p); }
// 32-bit load from any byte address (two aligned loads + funnel shift)
__device__ __forceinline__ uint32_t ldu32(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const unsigned int* w = reinterpret_cast<const unsigned int*>(a & ~uintptr_t(3));
    const unsigned int sh = (unsigned int)(a & 3) * 8;
    const unsigned int lo = w[0];
    return sh ? __funnelshift_r(lo, w[1], sh) : lo;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const unsigned int*>(p); }

__device__ __forceinline__ uint32_t ld8(const uint8_t* p) { return *p; }

// 4 bytes of v negated where the low 4 bits of s are set (bit i -> byte i). Grid bytes are never 0 (the IQ2 / IQ3
// codebooks), so ~v + 1 cannot carry into the next byte and replaces __vsub4 (several instructions before sm_90).
__device__ __forceinline__ int signw(uint32_t v, uint32_t s) {
    const uint32_t b = ((s & 0xF) * 0x00204081u) & 0x01010101u;
    return (int)((v ^ (b * 0xFFu)) + b);
}
// 8 grid bytes (u64 table entry) with 8 sign bits -> two words
__device__ __forceinline__ void grid8(const uint64_t gv, uint32_t s, int& w0, int& w1) {
    w0 = signw((uint32_t)gv, s);
    w1 = signw((uint32_t)(gv >> 32), s >> 4);
}
// 4 nibbles (low or high halves of 4 bytes) through a 16-entry int8 table -> one word
__device__ __forceinline__ int lut4(const int8_t* t, uint32_t v, int sh) {
    return (int)((uint32_t)(uint8_t)t[(v >> sh) & 15] | ((uint32_t)(uint8_t)t[(v >> (sh + 8)) & 15] << 8) |
                 ((uint32_t)(uint8_t)t[(v >> (sh + 16)) & 15] << 16) | ((uint32_t)(uint8_t)t[(v >> (sh + 24)) & 15] << 24));
}

// 8 nibbles of q4 through the IQ4_NL value table held in registers (4 x __byte_perm per 4 values instead of 8
// table loads): x = the values of the low nibbles of its 4 bytes, y = of the high nibbles (as lut4 with sh 0 / 4).
__device__ __forceinline__ int2 lut16_iq4nl(uint32_t q4) {
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;  // kvalues_iq4nl
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t0, t1, q4 >> sh), hi = __byte_perm(t2, t3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}

// Codebooks of the table formats. Read through pointers so a kernel could pass copies in shared memory; staging
// them (IQ1_S: 16 KB per block) measured no faster than the L1-cached global tables.
struct Tabs {
    const uint64_t* g8;  // IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M grid
    const uint32_t* g4;  // IQ3_XXS / IQ3_S grid
    const int8_t* kv;    // IQ4_NL / IQ4_XS / MXFP4 values
};
__device__ __forceinline__ Tabs global_tabs(int f) {
    Tabs t;
    t.g8 = f == IQ2_XXS ? iq2xxs_grid : f == IQ2_XS ? iq2xs_grid : f == IQ2_S ? iq2s_grid : iq1s_grid;
    t.g4 = f == IQ3_XXS ? iq3xxs_grid : iq3s_grid;
    t.kv = f == MXFP4 ? kvalues_fp4 : kvalues_iq4nl;
    return t;
}
// ksigns_iq2xs[i]: the 7 sign bits i, and their parity as the 8th
__device__ __forceinline__ uint32_t ksign(uint32_t i) { return i | ((__popc(i) & 1) << 7); }

// 6-bit scale and min j of a Q4_K / Q5_K super-block (scales[12] in words w0..w2). Selects instead of an indexed
// array: a word array indexed by a runtime value is placed in local memory (stack stores and loads per group).
__device__ __forceinline__ void scale_min_k4(uint32_t w0, uint32_t w1, uint32_t w2, int j, int& d, int& m) {
    const int s = 8 * (j & 3);
    const int b0 = (w0 >> s) & 0xff, b1 = (w1 >> s) & 0xff, b2 = (w2 >> s) & 0xff;
    if (j < 4) {
        d = b0 & 63;
        m = b1 & 63;
    } else {
        d = (b2 & 0xF) | ((b0 >> 6) << 4);
        m = (b2 >> 4) | ((b1 >> 6) << 4);
    }
}

// Q4_K: 256 values = 8 groups; group j: 64-value pair p = j/2, low nibbles (j even) or high nibbles of qs[32p..]
__device__ __forceinline__ G32 g32_q4_k(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)(g >> 3) * 144;
    const int j = g & 7, p = j >> 1, sh = 4 * (j & 1);
    const uint32_t dm = ld32(b);
    int sc, mn;
    scale_min_k4(ld32(b + 4), ld32(b + 8), ld32(b + 12), j, sc, mn);
    G32 r;
    const uint8_t* qs = b + 16 + 32 * p;
#pragma unroll
    for (int w = 0; w < 8; ++w) r.q[w] = (ld32(qs + 4 * w) >> sh) & 0x0F0F0F0F;
    r.s0 = r.s1 = h2f(dm & 0xffff) * sc;
    r.m = h2f(dm >> 16) * mn;
    return r;
}

// Q5_K: as Q4_K plus a 5th bit: qh[l] bit (2p + j%2) for value l of the group
__device__ __forceinline__ G32 g32_q5_k(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)(g >> 3) * 176;
    const int j = g & 7, p = j >> 1, sh = 4 * (j & 1), hb = j;
    const uint32_t dm = ld32(b);
    int sc, mn;
    scale_min_k4(ld32(b + 4), ld32(b + 8), ld32(b + 12), j, sc, mn);
    G32 r;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48 + 32 * p;
#pragma unroll
    for (int w = 0; w < 8; ++w) r.q[w] = ((ld32(qs + 4 * w) >> sh) & 0x0F0F0F0F) | (((ld32(qh + 4 * w) >> hb) & 0x01010101) << 4);
    r.s0 = r.s1 = h2f(dm & 0xffff) * sc;
    r.m = h2f(dm >> 16) * mn;
    return r;
}

// Q6_K (210-byte blocks, 2-byte aligned): group j: half h = j/4 (128 values), jj = j%4 selects the ql bytes
// (+32 for odd jj), the nibble (high for jj >= 2) and the 2 qh bits (2 jj); values q - 32; a scale per 16
__device__ __forceinline__ G32 g32_q6_k(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)(g >> 3) * 210;
    const int j = g & 7, h = j >> 2, jj = j & 3;
    const uint8_t* ql = b + 64 * h + 32 * (jj & 1);
    const uint8_t* qh = b + 128 + 32 * h;
    const int nsh = 4 * (jj >> 1), hsh = 2 * jj;
    G32 r;
    // ql and qh share the block's alignment (0 or 2 mod 4): 9 aligned words each, funnel-shifted into place
    const unsigned int ash = (unsigned int)(reinterpret_cast<uintptr_t>(b) & 3) * 8;
    const unsigned int* wl = reinterpret_cast<const unsigned int*>(reinterpret_cast<uintptr_t>(ql) & ~uintptr_t(3));
    const unsigned int* wh = reinterpret_cast<const unsigned int*>(reinterpret_cast<uintptr_t>(qh) & ~uintptr_t(3));
    uint32_t L[9], H[9];
#pragma unroll
    for (int w = 0; w < 9; ++w) {
        L[w] = wl[w];
        H[w] = wh[w];
    }
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t lw = __funnelshift_r(L[w], L[w + 1], ash), hw = __funnelshift_r(H[w], H[w + 1], ash);
        const uint32_t v = ((lw >> nsh) & 0x0F0F0F0F) | (((hw >> hsh) & 0x03030303) << 4);
        r.q[w] = (int)__vsub4(v, 0x20202020u);
    }
    const float d = h2f(ld16(b + 208));
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192 + 8 * h + 2 * jj);
    r.s0 = d * (float)sc[0];
    r.s1 = d * (float)sc[1];
    r.m = 0.0f;
    return r;
}

// Q3_K: hmask 32 | qs 64 | scales 12 | d (110-byte blocks); group G = 4n + j: (qs[32n + l] >> 2j) & 3, minus 4
// unless hmask[l] bit 4n + j; 16 six-bit scales (minus 32), one per 16 values
__device__ __forceinline__ G32 g32_q3_k(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)(g >> 3) * 110;
    const int j = g & 7, n = j >> 2, jj = j & 3;
    G32 r;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = (ldu32(b + 32 + 32 * n + 4 * w) >> (2 * jj)) & 0x03030303u;
        const uint32_t h = (ldu32(b + 4 * w) >> (4 * n + jj)) & 0x01010101u;
        r.q[w] = (int)__vsub4(v, (~h & 0x01010101u) << 2);
    }
    const uint32_t a0 = ldu32(b + 96), a1 = ldu32(b + 100), tmp = ldu32(b + 104);
    const uint32_t k1 = 0x03030303u, k2 = 0x0f0f0f0fu;
    // scale bytes i0, i0 + 1 (i0 = 8n + 2jj) of the 16 unpacked ones: word 2n + jj/2, bytes 2 (jj & 1) and +1
    const int wi = 2 * n + (jj >> 1), sh = 16 * (jj & 1);
    const uint32_t lo = wi & 1 ? a1 : a0, s2 = wi < 2 ? 0 : 4;
    const uint32_t aw = (wi < 2 ? lo & k2 : (lo >> 4) & k2) | (((tmp >> (2 * (wi & 1) + s2)) & k1) << 4);
    const float d = h2f(ld16(b + 108));
    r.s0 = d * (float)((int)((aw >> sh) & 0xff) - 32);
    r.s1 = d * (float)((int)((aw >> (sh + 8)) & 0xff) - 32);
    r.m = 0.0f;
    return r;
}

// IQ2_XXS (66 B): d | per group 8 bytes: 4 grid indices, then 4 x 7 sign bits + a 4-bit scale
__device__ __forceinline__ G32 g32_iq2_xxs(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 66;
    const int j = g & 7;
    const uint32_t a0 = ldu32(b + 2 + 8 * j), a1 = ldu32(b + 6 + 8 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) grid8(T.g8[(a0 >> (8 * l)) & 255], ksign((a1 >> (7 * l)) & 127), r.q[2 * l], r.q[2 * l + 1]);
    r.s0 = r.s1 = h2f(ld16(b)) * (0.5f + (float)(a1 >> 28)) * 0.25f;
    r.m = 0.0f;
    return r;
}

// IQ2_XS (74 B): d | 32 x u16 (9-bit grid index, 7 sign bits) | 8 scale bytes (two 4-bit scales per group)
__device__ __forceinline__ G32 g32_iq2_xs(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 74;
    const int j = g & 7;
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t v = ld16(b + 2 + 8 * j + 2 * l);
        grid8(T.g8[v & 511], ksign(v >> 9), r.q[2 * l], r.q[2 * l + 1]);
    }
    const float d = h2f(ld16(b));
    const uint32_t sc = ld8(b + 66 + j);
    r.s0 = d * (0.5f + (float)(sc & 15)) * 0.25f;
    r.s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    r.m = 0.0f;
    return r;
}

// IQ2_S (82 B): d | 32 grid index bytes | 32 sign bytes | 8 qh (2 high index bits per 8 values) | 8 scale bytes
__device__ __forceinline__ G32 g32_iq2_s(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 82;
    const int j = g & 7;
    const uint32_t qh = ld8(b + 66 + j);
    const uint32_t qs = ldu32(b + 2 + 4 * j), sg = ldu32(b + 34 + 4 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qs >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300);
        grid8(T.g8[idx], sg >> (8 * l), r.q[2 * l], r.q[2 * l + 1]);
    }
    const float d = h2f(ld16(b));
    const uint32_t sc = ld8(b + 74 + j);
    r.s0 = d * (0.5f + (float)(sc & 15)) * 0.25f;
    r.s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    r.m = 0.0f;
    return r;
}

// IQ3_XXS (98 B): d | 64 grid index bytes (8 per group, 4 values each) | per group 4 x 7 sign bits + 4-bit scale
__device__ __forceinline__ G32 g32_iq3_xxs(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 98;
    const int j = g & 7;
    const uint32_t aux = ldu32(b + 66 + 4 * j);
    const uint32_t q0 = ldu32(b + 2 + 8 * j), q1 = ldu32(b + 6 + 8 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t s = ksign((aux >> (7 * l)) & 127);
        const uint32_t qw = l < 2 ? q0 : q1, sh = 16 * (l & 1);
        r.q[2 * l] = signw(T.g4[(qw >> sh) & 255], s);
        r.q[2 * l + 1] = signw(T.g4[(qw >> (sh + 8)) & 255], s >> 4);
    }
    r.s0 = r.s1 = h2f(ld16(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
    r.m = 0.0f;
    return r;
}

// IQ3_S (110 B): d | 64 index bytes | 8 qh (9th index bit) | 32 sign bytes | 4 scale bytes (4 bits per group)
__device__ __forceinline__ G32 g32_iq3_s(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 110;
    const int j = g & 7;
    const uint32_t qh = ld8(b + 66 + j);
    const uint32_t q0 = ldu32(b + 2 + 8 * j), q1 = ldu32(b + 6 + 8 * j), sg = ldu32(b + 74 + 4 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = l < 2 ? q0 : q1, sh = 16 * (l & 1);
        const uint32_t i1 = ((qw >> sh) & 255) | ((qh << (8 - 2 * l)) & 256);
        const uint32_t i2 = ((qw >> (sh + 8)) & 255) | ((qh << (7 - 2 * l)) & 256);
        const uint32_t s = (sg >> (8 * l)) & 255;
        r.q[2 * l] = signw(T.g4[i1], s);
        r.q[2 * l + 1] = signw(T.g4[i2], s >> 4);
    }
    const uint32_t sc = (ld8(b + 106 + (j >> 1)) >> (4 * (j & 1))) & 15;
    r.s0 = r.s1 = h2f(ld16(b)) * (float)(1 + 2 * (int)sc);
    r.m = 0.0f;
    return r;
}

// IQ1_S (50 B): d | 32 index bytes | 8 x u16 qh (3 high index bits per 8 values, 3-bit scale, delta sign);
// values (grid + delta) with grid in {-1, 0, 1}, delta = +-1/8 -> offset m = -scale * delta
__device__ __forceinline__ G32 g32_iq1_s(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 50;
    const int j = g & 7;
    const uint32_t qh = ld16(b + 34 + 2 * j), qs = ldu32(b + 2 + 4 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t gv = T.g8[((qs >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8)];
        r.q[2 * l] = (int)(uint32_t)gv;
        r.q[2 * l + 1] = (int)(uint32_t)(gv >> 32);
    }
    const float dl = h2f(ld16(b)) * (float)(2 * ((qh >> 12) & 7) + 1);
    r.s0 = r.s1 = dl;
    r.m = -dl * ((qh & 0x8000) ? -0.125f : 0.125f);
    return r;
}

// IQ4_NL (18 B per 32): d | 16 bytes, low nibbles -> values 0..15, high -> 16..31 (non-linear int8 table);
// MXFP4 (17 B per 32): E8M0 scale | 16 bytes, same nibble order, doubled E2M1 values
__device__ __forceinline__ G32 g32_nl(const uint8_t* row, int g, bool mx, const Tabs& T) {
    const uint8_t* b = row + (size_t)g * (mx ? 17 : 18);
    const uint8_t* qs = b + (mx ? 1 : 2);
    const int8_t* t = T.kv;
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ldu32(qs + 4 * w);
        r.q[w] = lut4(t, v, 0);
        r.q[w + 4] = lut4(t, v, 4);
    }
    if (mx) {
        const uint32_t e = ld8(b);
        r.s0 = r.s1 = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    } else {
        r.s0 = r.s1 = h2f(ld16(b));
    }
    r.m = 0.0f;
    return r;
}

// IQ4_XS (136 B): d | scales_h u16 | scales_l 4 | 128 nibble bytes (16 per group); 6-bit scales minus 32
__device__ __forceinline__ G32 g32_iq4_xs(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 136;
    const int j = g & 7;
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int2 q = lut16_iq4nl(ld32(b + 8 + 16 * j + 4 * w));
        r.q[w] = q.x;
        r.q[w + 4] = q.y;
    }
    const uint32_t sh = ld16(b + 2);
    const int ls = (int)(((ld8(b + 4 + (j >> 1)) >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4));
    r.s0 = r.s1 = h2f(ld16(b)) * (float)(ls - 32);
    r.m = 0.0f;
    return r;
}

// Q5_0 (22 B per 32): d | qh u32 | 16 bytes; value l = (low nibble l | qh bit l << 4) - 16, value 16 + l from the
// high nibble and qh bit 16 + l
__device__ __forceinline__ G32 g32_q5_0(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)g * 22;
    const uint32_t qh = ldu32(b + 2);
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ldu32(b + 6 + 4 * w);
        const uint32_t hl = qh >> (4 * w), hh = qh >> (16 + 4 * w);
        const uint32_t bl = (hl & 1) | ((hl & 2) << 7) | ((hl & 4) << 14) | ((hl & 8) << 21);
        const uint32_t bh = (hh & 1) | ((hh & 2) << 7) | ((hh & 4) << 14) | ((hh & 8) << 21);
        r.q[w] = (int)__vsub4((v & 0x0F0F0F0Fu) | (bl << 4), 0x10101010u);
        r.q[w + 4] = (int)__vsub4(((v >> 4) & 0x0F0F0F0Fu) | (bh << 4), 0x10101010u);
    }
    r.s0 = r.s1 = h2f(ld16(b));
    r.m = 0.0f;
    return r;
}

// Q5_1 (24 B per 32): d | m | qh u32 | 16 bytes; Q5_0's bit layout without the -16, value = d q + m
__device__ __forceinline__ G32 g32_q5_1(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)g * 24;
    const uint32_t qh = ldu32(b + 4);
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ldu32(b + 8 + 4 * w);
        const uint32_t hl = qh >> (4 * w), hh = qh >> (16 + 4 * w);
        const uint32_t bl = (hl & 1) | ((hl & 2) << 7) | ((hl & 4) << 14) | ((hl & 8) << 21);
        const uint32_t bh = (hh & 1) | ((hh & 2) << 7) | ((hh & 4) << 14) | ((hh & 8) << 21);
        r.q[w] = (int)((v & 0x0F0F0F0Fu) | (bl << 4));
        r.q[w + 4] = (int)(((v >> 4) & 0x0F0F0F0Fu) | (bh << 4));
    }
    r.s0 = r.s1 = h2f(ld16(b));
    r.m = -h2f(ld16(b + 2));
    return r;
}

// IQ1_M (56 B): qs 32 | qh 16 | scales 8 (f16 super-scale in the top nibbles of the 4 scale words). Group j: 4 grid
// indices (qs byte | 3 bits of a qh nibble), a +-1/8 delta per 8 values (bit 3 of the nibble), a 3-bit scale per
// half. q = 8 (grid + delta) in [-9, 9] and the scales carry the 1/8 (exact).
__device__ __forceinline__ G32 g32_iq1_m(const uint8_t* row, int g, const Tabs& T) {
    const uint8_t* b = row + (size_t)(g >> 3) * 56;
    const int j = g & 7;
    const uint32_t s0 = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
    const float d = h2f((uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000)));
    const uint32_t qh = ld16(b + 32 + 2 * j), qs = ldu32(b + 4 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t h = qh >> (4 * l);
        const uint64_t gv = T.g8[((qs >> (8 * l)) & 255) | ((h & 7) << 8)];
        const uint32_t dl = (h & 8) ? 0xFFFFFFFFu : 0x01010101u;
        r.q[2 * l] = (int)__vadd4(((uint32_t)gv << 3) & 0xF8F8F8F8u, dl);
        r.q[2 * l + 1] = (int)__vadd4(((uint32_t)(gv >> 32) << 3) & 0xF8F8F8F8u, dl);
    }
    const uint32_t sc = (j < 2 ? s0 : j < 4 ? s1 : j < 6 ? s2 : s3) >> (6 * (j & 1));
    r.s0 = d * (float)(2 * (int)(sc & 7) + 1) * 0.125f;
    r.s1 = d * (float)(2 * (int)((sc >> 3) & 7) + 1) * 0.125f;
    r.m = 0.0f;
    return r;
}

// Q2_0 (Unsloth, 18 B per 64): d | 16 bytes of 2-bit values q, value = q - 1
__device__ __forceinline__ G32 g32_q2_0(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)(g >> 1) * 18;
    const uint32_t lo = ldu32(b + 2 + 8 * (g & 1)), hi = ldu32(b + 6 + 8 * (g & 1));
    G32 r;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = ((w < 4 ? lo : hi) >> (8 * (w & 3))) & 0xff;
        const uint32_t x = (v & 3) | ((v >> 2) & 3) << 8 | ((v >> 4) & 3) << 16 | ((v >> 6) & 3) << 24;
        r.q[w] = (int)__vsub4(x, 0x01010101u);
    }
    r.s0 = r.s1 = h2f(ld16(b));
    r.m = 0.0f;
    return r;
}

// Q4_0 (18 B per 32): d | 16 bytes, value l = low nibble l - 8, value 16 + l = high nibble l - 8
__device__ __forceinline__ G32 g32_q4_0(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)g * 18;
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ldu32(b + 2 + 4 * w);
        r.q[w] = (int)__vsub4(v & 0x0F0F0F0Fu, 0x08080808u);
        r.q[w + 4] = (int)__vsub4((v >> 4) & 0x0F0F0F0Fu, 0x08080808u);
    }
    r.s0 = r.s1 = h2f(ld16(b));
    r.m = 0.0f;
    return r;
}

// Q8_0 (34 B per 32, 2-byte aligned): d | 32 int8
__device__ __forceinline__ G32 g32_q8_0(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)g * 34;
    G32 r;
#pragma unroll
    for (int w = 0; w < 8; ++w) r.q[w] = (int)ldu32(b + 2 + 4 * w);
    r.s0 = r.s1 = h2f(ld16(b));
    r.m = 0.0f;
    return r;
}

// Q8_0R, Q8_0 repacked at load (codecs::Q8_0R): per 256 values 8 f16 scales (16 B), then 256 int8 values; every
// group is 16-byte aligned
__device__ __forceinline__ G32 g32_q8_0r(const uint8_t* row, int g) {
    const uint8_t* b = row + (size_t)(g >> 3) * 272;
    const int4 a = *reinterpret_cast<const int4*>(b + 16 + 32 * (g & 7)), c = *reinterpret_cast<const int4*>(b + 32 + 32 * (g & 7));
    G32 r;
    r.q[0] = a.x; r.q[1] = a.y; r.q[2] = a.z; r.q[3] = a.w;
    r.q[4] = c.x; r.q[5] = c.y; r.q[6] = c.z; r.q[7] = c.w;
    r.s0 = r.s1 = h2f(ld16(b + 2 * (g & 7)));
    r.m = 0.0f;
    return r;
}

// one group, codebooks through T (global_tabs(f))
__device__ __forceinline__ G32 g32t(int f, const uint8_t* row, int g, const Tabs& T) {
    switch (f) {
        case Q4_0: return g32_q4_0(row, g);
        case Q8_0: return g32_q8_0(row, g);
        case Q5_0: return g32_q5_0(row, g);
        case Q5_1: return g32_q5_1(row, g);
        case Q3_K: return g32_q3_k(row, g);
        case Q4_K: return g32_q4_k(row, g);
        case Q5_K: return g32_q5_k(row, g);
        case Q6_K: return g32_q6_k(row, g);
        case IQ2_XXS: return g32_iq2_xxs(row, g, T);
        case IQ2_XS: return g32_iq2_xs(row, g, T);
        case IQ2_S: return g32_iq2_s(row, g, T);
        case IQ3_XXS: return g32_iq3_xxs(row, g, T);
        case IQ3_S: return g32_iq3_s(row, g, T);
        case IQ1_S: return g32_iq1_s(row, g, T);
        case IQ1_M: return g32_iq1_m(row, g, T);
        case IQ4_NL: return g32_nl(row, g, false, T);
        case MXFP4: return g32_nl(row, g, true, T);
        case IQ4_XS: return g32_iq4_xs(row, g, T);
        case Q2_0: return g32_q2_0(row, g);
        case Q8_0R: return g32_q8_0r(row, g);
        default: {
            G32 r = {};
            return r;
        }
    }
}

__device__ __forceinline__ G32 g32(int f, const uint8_t* row, int g) { return g32t(f, row, g, global_tabs(f)); }

// ---------------------------------------------------------------------------------------------------------------
// Split layout (expert tensors of IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, Q5_0, Q5_1, Q2_0; code = ggml id + SPLIT): the 2-byte block
// scale d of every block moves to a second plane sc (f16 [rows][K / blk]); qs keeps the rest of each block in order,
// [rows][nb * (blk_bytes - 2)]. Group data is then 4- or 8-byte aligned (IQ2_XXS / Q2_0: group g at 8 g).
constexpr int SPLIT = 64;
__host__ __device__ constexpr bool is_split(int f) { return f >= SPLIT; }
// split layout per block: sc bytes (the moved header, padded) and qs bytes (the rest); repack::split_d moves
// IQ4_XS: d | scales_h | scales_l (8); IQ3_S: d | qh | scales (14, padded to 16); IQ1_M: the 4 scale words (8);
// MXFP4: the E8M0 scale (1); Q5_1: d | m (4); every other format: d (2)
__host__ __device__ constexpr int split_sc(int b) {
    return b == IQ4_XS || b == IQ1_M ? 8 : b == IQ3_S ? 16 : b == MXFP4 ? 1 : b == Q5_1 ? 4 : 2;
}
__host__ __device__ constexpr int split_qb(int b) {
    return blk_bytes(b) - (b == IQ4_XS || b == IQ1_M ? 8 : b == IQ3_S ? 14 : b == MXFP4 ? 1 : b == Q5_1 ? 4 : 2);
}
struct RowP {
    const uint8_t* q;  // the row's qs bytes (native: the row's blocks)
    const uint8_t* d;  // split: the row's block scales
};
__device__ __forceinline__ RowP rowp(int f, const uint8_t* qs, const uint8_t* sc, size_t row, int k) {
    if (is_split(f)) {
        const int b = f - SPLIT, nb = k / blk_elems(b);
        return {qs + row * (size_t)(nb * split_qb(b)), sc + row * (size_t)(nb * split_sc(b))};
    }
    const uint8_t* p = qs + row * row_bytes(f, k);
    return {p, p};
}
__device__ __forceinline__ uint2 ld64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// IQ2_XXS split: 64 B per block, group g at 8 g: 4 grid indices, then 4 x 7 sign bits + 4-bit scale
__device__ __forceinline__ G32 g32s_iq2_xxs(RowP p, int g, const Tabs& T) {
    const uint2 a = ld64(p.q + 8 * g);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) grid8(T.g8[(a.x >> (8 * l)) & 255], ksign((a.y >> (7 * l)) & 127), r.q[2 * l], r.q[2 * l + 1]);
    r.s0 = r.s1 = h2f(ld16(p.d + 2 * (g >> 3))) * (0.5f + (float)(a.y >> 28)) * 0.25f;
    r.m = 0.0f;
    return r;
}
// IQ2_XS split: 72 B per block: 32 x u16 (9-bit index, 7 sign bits) | 8 scale bytes
__device__ __forceinline__ G32 g32s_iq2_xs(RowP p, int g, const Tabs& T) {
    const uint8_t* b = p.q + (size_t)(g >> 3) * 72;
    const int j = g & 7;
    const uint2 a = ld64(b + 8 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t v = ((l < 2 ? a.x : a.y) >> (16 * (l & 1))) & 0xffff;
        grid8(T.g8[v & 511], ksign(v >> 9), r.q[2 * l], r.q[2 * l + 1]);
    }
    const float d = h2f(ld16(p.d + 2 * (g >> 3)));
    const uint32_t sc = ld8(b + 64 + j);
    r.s0 = d * (0.5f + (float)(sc & 15)) * 0.25f;
    r.s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    r.m = 0.0f;
    return r;
}
// IQ2_S split: 80 B per block: 32 index bytes | 32 sign bytes | 8 qh | 8 scale bytes
__device__ __forceinline__ G32 g32s_iq2_s(RowP p, int g, const Tabs& T) {
    const uint8_t* b = p.q + (size_t)(g >> 3) * 80;
    const int j = g & 7;
    const uint32_t qs = ld32(b + 4 * j), sg = ld32(b + 32 + 4 * j), qh = ld8(b + 64 + j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qs >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300);
        grid8(T.g8[idx], (sg >> (8 * l)) & 255, r.q[2 * l], r.q[2 * l + 1]);
    }
    const float d = h2f(ld16(p.d + 2 * (g >> 3)));
    const uint32_t sc = ld8(b + 72 + j);
    r.s0 = d * (0.5f + (float)(sc & 15)) * 0.25f;
    r.s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    r.m = 0.0f;
    return r;
}
// IQ1_S split: 48 B per block: 32 index bytes | 8 x u16 qh
__device__ __forceinline__ G32 g32s_iq1_s(RowP p, int g, const Tabs& T) {
    const uint8_t* b = p.q + (size_t)(g >> 3) * 48;
    const int j = g & 7;
    const uint32_t qs = ld32(b + 4 * j), qh = ld16(b + 32 + 2 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t gv = T.g8[((qs >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8)];
        r.q[2 * l] = (int)(uint32_t)gv;
        r.q[2 * l + 1] = (int)(uint32_t)(gv >> 32);
    }
    const float dl = h2f(ld16(p.d + 2 * (g >> 3))) * (float)(2 * ((qh >> 12) & 7) + 1);
    r.s0 = r.s1 = dl;
    r.m = -dl * ((qh & 0x8000) ? -0.125f : 0.125f);
    return r;
}
// IQ3_XXS split: 96 B per block: 64 grid index bytes (group g at 8 (g % 8)) | per group 4 x 7 sign bits + 4-bit scale
__device__ __forceinline__ G32 g32s_iq3_xxs(RowP p, int g, const Tabs& T) {
    const uint8_t* b = p.q + (size_t)(g >> 3) * 96;
    const int j = g & 7;
    const uint2 a = ld64(b + 8 * j);
    const uint32_t aux = ld32(b + 64 + 4 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t s = ksign((aux >> (7 * l)) & 127), w = l < 2 ? a.x : a.y;
        r.q[2 * l] = signw(T.g4[(w >> (16 * (l & 1))) & 255], s);
        r.q[2 * l + 1] = signw(T.g4[(w >> (16 * (l & 1) + 8)) & 255], s >> 4);
    }
    r.s0 = r.s1 = h2f(ld16(p.d + 2 * (g >> 3))) * (0.5f + (float)(aux >> 28)) * 0.5f;
    r.m = 0.0f;
    return r;
}
// Q5_0 split: 80 B per 4 blocks: their 16 nibble bytes each, then their qh words (repack::split_d)
__device__ __forceinline__ G32 g32s_q5_0(RowP p, int g) {
    const uint8_t* b = p.q + (size_t)(g >> 2) * 80;
    const uint32_t qh = ld32(b + 64 + 4 * (g & 3));
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ld32(b + 16 * (g & 3) + 4 * w);
        const uint32_t hl = qh >> (4 * w), hh = qh >> (16 + 4 * w);
        const uint32_t bl = (hl & 1) | ((hl & 2) << 7) | ((hl & 4) << 14) | ((hl & 8) << 21);
        const uint32_t bh = (hh & 1) | ((hh & 2) << 7) | ((hh & 4) << 14) | ((hh & 8) << 21);
        r.q[w] = (int)__vsub4((v & 0x0F0F0F0Fu) | (bl << 4), 0x10101010u);
        r.q[w + 4] = (int)__vsub4(((v >> 4) & 0x0F0F0F0Fu) | (bh << 4), 0x10101010u);
    }
    r.s0 = r.s1 = h2f(ld16(p.d + 2 * g));
    r.m = 0.0f;
    return r;
}
// Q5_1 split: as Q5_0 (80 B per 4 blocks: nibbles, then qh words); sc: d | m
__device__ __forceinline__ G32 g32s_q5_1(RowP p, int g) {
    const uint8_t* b = p.q + (size_t)(g >> 2) * 80;
    const uint32_t qh = ld32(b + 64 + 4 * (g & 3));
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ld32(b + 16 * (g & 3) + 4 * w);
        const uint32_t hl = qh >> (4 * w), hh = qh >> (16 + 4 * w);
        const uint32_t bl = (hl & 1) | ((hl & 2) << 7) | ((hl & 4) << 14) | ((hl & 8) << 21);
        const uint32_t bh = (hh & 1) | ((hh & 2) << 7) | ((hh & 4) << 14) | ((hh & 8) << 21);
        r.q[w] = (int)((v & 0x0F0F0F0Fu) | (bl << 4));
        r.q[w + 4] = (int)(((v >> 4) & 0x0F0F0F0Fu) | (bh << 4));
    }
    r.s0 = r.s1 = h2f(ld16(p.d + 4 * g));
    r.m = -h2f(ld16(p.d + 4 * g + 2));
    return r;
}
// IQ4_NL split: 16 B per 32 values
__device__ __forceinline__ G32 g32s_iq4_nl(RowP p, int g, const Tabs& T) {
    const uint8_t* qs = p.q + (size_t)g * 16;
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ld32(qs + 4 * w);
        r.q[w] = lut4(T.kv, v, 0);
        r.q[w + 4] = lut4(T.kv, v, 4);
    }
    r.s0 = r.s1 = h2f(ld16(p.d + 2 * g));
    r.m = 0.0f;
    return r;
}
// IQ4_XS split: 128 nibble bytes per block (group g at 16 (g % 8)); sc: d | scales_h u16 | scales_l 4 B
__device__ __forceinline__ G32 g32s_iq4_xs(RowP p, int g, const Tabs& T) {
    const int j = g & 7;
    const uint8_t* b = p.q + (size_t)(g >> 3) * 128 + 16 * j;
    const uint8_t* h = p.d + (size_t)(g >> 3) * 8;
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ld32(b + 4 * w);
        r.q[w] = lut4(T.kv, v, 0);
        r.q[w + 4] = lut4(T.kv, v, 4);
    }
    const uint32_t sh = ld16(h + 2);
    const int ls = (int)(((ld8(h + 4 + (j >> 1)) >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4));
    r.s0 = r.s1 = h2f(ld16(h)) * (float)(ls - 32);
    r.m = 0.0f;
    return r;
}
// IQ3_S split: 96 B per block: 64 index bytes | 32 sign bytes; sc (16 B): d | 8 qh | 4 scale bytes | pad
__device__ __forceinline__ G32 g32s_iq3_s(RowP p, int g, const Tabs& T) {
    const int j = g & 7;
    const uint8_t* b = p.q + (size_t)(g >> 3) * 96;
    const uint8_t* h = p.d + (size_t)(g >> 3) * 16;
    const uint32_t qh = ld8(h + 2 + j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t i1 = ld8(b + 8 * j + 2 * l) | ((qh << (8 - 2 * l)) & 256);
        const uint32_t i2 = ld8(b + 8 * j + 2 * l + 1) | ((qh << (7 - 2 * l)) & 256);
        const uint32_t s = ld8(b + 64 + 4 * j + l);
        r.q[2 * l] = signw(T.g4[i1], s);
        r.q[2 * l + 1] = signw(T.g4[i2], s >> 4);
    }
    const uint32_t sc = (ld8(h + 10 + (j >> 1)) >> (4 * (j & 1))) & 15;
    r.s0 = r.s1 = h2f(ld16(h)) * (float)(1 + 2 * (int)sc);
    r.m = 0.0f;
    return r;
}
// IQ1_M split: 48 B per block: qs 32 | qh 16; sc: the 4 scale words (f16 super-scale in their top nibbles)
__device__ __forceinline__ G32 g32s_iq1_m(RowP p, int g, const Tabs& T) {
    const int j = g & 7;
    const uint8_t* b = p.q + (size_t)(g >> 3) * 48;
    const uint8_t* h = p.d + (size_t)(g >> 3) * 8;
    const uint32_t s0 = ld16(h), s1 = ld16(h + 2), s2 = ld16(h + 4), s3 = ld16(h + 6);
    const float d = h2f((uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000)));
    const uint32_t qh = ld16(b + 32 + 2 * j);
    G32 r;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t hh = qh >> (4 * l);
        const uint64_t gv = T.g8[ld8(b + 4 * j + l) | ((hh & 7) << 8)];
        const uint32_t dl = (hh & 8) ? 0xFFFFFFFFu : 0x01010101u;
        r.q[2 * l] = (int)__vadd4(((uint32_t)gv << 3) & 0xF8F8F8F8u, dl);
        r.q[2 * l + 1] = (int)__vadd4(((uint32_t)(gv >> 32) << 3) & 0xF8F8F8F8u, dl);
    }
    const uint32_t sc = (j < 2 ? s0 : j < 4 ? s1 : j < 6 ? s2 : s3) >> (6 * (j & 1));
    r.s0 = d * (float)(2 * (int)(sc & 7) + 1) * 0.125f;
    r.s1 = d * (float)(2 * (int)((sc >> 3) & 7) + 1) * 0.125f;
    r.m = 0.0f;
    return r;
}
// MXFP4 split: 16 nibble bytes per 32 values; sc: one E8M0 byte per block
__device__ __forceinline__ G32 g32s_mxfp4(RowP p, int g, const Tabs& T) {
    const uint8_t* qs = p.q + (size_t)g * 16;
    G32 r;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ld32(qs + 4 * w);
        r.q[w] = lut4(T.kv, v, 0);
        r.q[w + 4] = lut4(T.kv, v, 4);
    }
    const uint32_t e = ld8(p.d + g);
    r.s0 = r.s1 = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    r.m = 0.0f;
    return r;
}
// Q2_0 split: 16 B per 64 values, group g at 8 g
__device__ __forceinline__ G32 g32s_q2_0(RowP p, int g) {
    const uint2 a = ld64(p.q + 8 * g);
    G32 r;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = ((w < 4 ? a.x : a.y) >> (8 * (w & 3))) & 0xff;
        const uint32_t x = (v & 3) | ((v >> 2) & 3) << 8 | ((v >> 4) & 3) << 16 | ((v >> 6) & 3) << 24;
        r.q[w] = (int)__vsub4(x, 0x01010101u);
    }
    r.s0 = r.s1 = h2f(ld16(p.d + 2 * (g >> 1)));
    r.m = 0.0f;
    return r;
}

// one group of a native or split row
__device__ __forceinline__ G32 g32x(int f, RowP p, int g, const Tabs& T) {
    switch (f) {
        case SPLIT + IQ2_XXS: return g32s_iq2_xxs(p, g, T);
        case SPLIT + IQ2_XS: return g32s_iq2_xs(p, g, T);
        case SPLIT + IQ2_S: return g32s_iq2_s(p, g, T);
        case SPLIT + IQ1_S: return g32s_iq1_s(p, g, T);
        case SPLIT + IQ3_XXS: return g32s_iq3_xxs(p, g, T);
        case SPLIT + Q5_0: return g32s_q5_0(p, g);
        case SPLIT + Q5_1: return g32s_q5_1(p, g);
        case SPLIT + IQ4_NL: return g32s_iq4_nl(p, g, T);
        case SPLIT + IQ4_XS: return g32s_iq4_xs(p, g, T);
        case SPLIT + IQ3_S: return g32s_iq3_s(p, g, T);
        case SPLIT + IQ1_M: return g32s_iq1_m(p, g, T);
        case SPLIT + MXFP4: return g32s_mxfp4(p, g, T);
        case SPLIT + Q2_0: return g32s_q2_0(p, g);
        default: return g32t(f, p.q, g, T);
    }
}
__device__ __forceinline__ Tabs global_tabs_x(int f) { return global_tabs(is_split(f) ? f - SPLIT : f); }
__device__ __forceinline__ G32 g32x(int f, RowP p, int g) { return g32x(f, p, g, global_tabs_x(f)); }

// CALL(F) with the format as a compile-time constant: kernels switch once on the format and run a loop specialized
// for it. With the switch inside the loop (one per group) the compiler cannot overlap a group's loads with the
// previous group's decode, and the decode loops ran latency bound at a third of the memory bandwidth.
#define CDC_DISPATCH(f, CALL)                                                                                       \
    switch (f) {                                                                                                    \
        case 2: CALL(2); break;   case 8: CALL(8); break;                                                           \
        case 6: CALL(6); break;   case 7: CALL(7); break;   case 11: CALL(11); break; case 12: CALL(12); break;     \
        case 13: CALL(13); break; case 14: CALL(14); break; case 16: CALL(16); break; case 17: CALL(17); break;     \
        case 18: CALL(18); break; case 19: CALL(19); break; case 20: CALL(20); break; case 21: CALL(21); break;     \
        case 22: CALL(22); break; case 23: CALL(23); break; case 29: CALL(29); break; case 39: CALL(39); break;     \
        case 42: CALL(42); break; case 108: CALL(108); break; default: break;                                                                   \
    }
// CDC_DISPATCH plus the split codes (expert kernels)
#define CDC_DISPATCH_X(f, CALL)                                                                                     \
    switch (f) {                                                                                                    \
        case cdc::SPLIT + 6: CALL(cdc::SPLIT + 6); break;                                                           \
        case cdc::SPLIT + 7: CALL(cdc::SPLIT + 7); break;                                                           \
        case cdc::SPLIT + 16: CALL(cdc::SPLIT + 16); break;                                                         \
        case cdc::SPLIT + 17: CALL(cdc::SPLIT + 17); break;                                                         \
        case cdc::SPLIT + 18: CALL(cdc::SPLIT + 18); break;                                                         \
        case cdc::SPLIT + 19: CALL(cdc::SPLIT + 19); break;                                                         \
        case cdc::SPLIT + 20: CALL(cdc::SPLIT + 20); break;                                                         \
        case cdc::SPLIT + 21: CALL(cdc::SPLIT + 21); break;                                                         \
        case cdc::SPLIT + 23: CALL(cdc::SPLIT + 23); break;                                                         \
        case cdc::SPLIT + 29: CALL(cdc::SPLIT + 29); break;                                                         \
        case cdc::SPLIT + 39: CALL(cdc::SPLIT + 39); break;                                                         \
        case cdc::SPLIT + 22: CALL(cdc::SPLIT + 22); break;                                                         \
        case cdc::SPLIT + 42: CALL(cdc::SPLIT + 42); break;                                                         \
        default: CDC_DISPATCH(f, CALL)                                                                              \
    }

// Float tail of a group dot from its integer sums: lo / hi = sum(q x) over the first / last 16 values, slo / shi =
// sum(x) (only needed when m != 0). Explicit roundings: kernels that decode a format their own way (the tuned
// kernels of experts_sp.cu, the generic ones) get bit-identical results from the same integer sums.
__device__ __forceinline__ float g32_fin(int lo, int hi, int slo, int shi, float s0, float s1, float m, float xa, float xb) {
    const float t0 = __fmaf_rn(-m, (float)slo, __fmul_rn(s0, (float)lo));
    const float t1 = __fmaf_rn(-m, (float)shi, __fmul_rn(s1, (float)hi));
    return __fmaf_rn(xa, t0, __fmul_rn(xb, t1));
}

// dot of a decoded group with 32 int8 activations x (8 words), activation scales xa (first 16) / xb (last 16)
__device__ __forceinline__ float g32_dot(const G32& g, const int (&x)[8], float xa, float xb) {
    int lo = 0, hi = 0, slo = 0, shi = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        lo = __dp4a(g.q[w], x[w], lo);
        hi = __dp4a(g.q[w + 4], x[w + 4], hi);
    }
    if (g.m != 0.0f) {  // folded away for the formats whose codec sets m = 0
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            slo = __dp4a(0x01010101, x[w], slo);
            shi = __dp4a(0x01010101, x[w + 4], shi);
        }
    }
    return g32_fin(lo, hi, slo, shi, g.s0, g.s1, g.m, xa, xb);
}

}  // namespace cdc
