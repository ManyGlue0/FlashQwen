// Batched matrix products for prefill: Y[T][N] = X[T][K] W^T for many tokens at once, so each weight is read once
// per tile of tokens instead of once per token.
//
// fq_mm_q_F_BN: W [N][K] in GGUF format F (any codec of codecs.cuh) against q8_1 activations. A block takes 128
// rows and BN tokens; per stage of 4 groups (128 values) it decodes its 128 x 4 weight groups into shared memory as
// int8 plus scales, loads the tokens' activation groups beside them, and each warp multiplies its 16 rows by the BN
// tokens with int8 tensor-core MMAs (m16n8k32, or two m16n8k16 for the formats with a scale per 16 values). The
// integer sum of every group is scaled exactly as the decode matvec does it (g32_fin), so per group the results are
// bit-identical to the matvec; only the order of the sum over groups differs.
//
// The tokens of a block are either consecutive (dense: tile blockIdx.y of T tokens) or, for the MoE, a tile of a
// list grouped by expert (fq_moe_group): entry c of the list names token c / adiv's activations and output row c,
// and the tile's expert selects rows [e N, e N + N) of a stacked expert tensor.
#include "mvq.cuh"

namespace mmq {

constexpr int BM = 128, GK = 4;

// formats whose two halves of a group have their own scale (s0 != s1)
__host__ __device__ constexpr bool two_sc(int f) { return f == 11 || f == 14 || f == 17 || f == 22 || f == 29; }
// formats with an offset (m != 0)
__host__ __device__ constexpr bool has_min(int f) { return f == 7 || f == 12 || f == 13 || f == 19; }

__device__ __forceinline__ void mma_k32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_k16(int (&c)[4], int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// A group of 32 int8 in shared memory is stored with its words permuted: position 2t holds word t (values 4t..4t+3)
// and 2t + 1 word t + 4 (values 16 + 4t..), so lane t of an MMA quad loads its two fragment words with one 8-byte load.
__device__ __forceinline__ void st_group(int* dst, const int (&q)[8]) {
    reinterpret_cast<int4*>(dst)[0] = make_int4(q[0], q[4], q[1], q[5]);
    reinterpret_cast<int4*>(dst)[1] = make_int4(q[2], q[6], q[3], q[7]);
}

// The tokens of this block: count, and per column its activation row and output row.
struct Cols {
    int n, e;
};

template <int FM, int BN>
__device__ __forceinline__ void mm_q(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                     float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                     const int* __restrict__ n_tiles, int kslice, size_t pstride) {
    constexpr bool TWO = two_sc(FM), MIN = has_min(FM);
    // warp layout: up to 64 tokens, warp w takes rows 16 w and all the tokens; 128 tokens, rows 32 (w % 4) (two
    // row tiles) and tokens 64 (w / 4) (eight token tiles), so each weight fragment meets twice the tokens
    constexpr int WR = BN == 128 ? 2 : 1, WN = BN == 128 ? 8 : BN / 8, XP = (BN * GK + 255) / 256;
    __shared__ __align__(16) int sW[GK][BM][8];
    __shared__ __align__(16) int sX[GK][BN][8];
    __shared__ float sS0[GK][BM], sS1[GK][TWO ? BM : 1], sM[GK][MIN ? BM : 1];
    __shared__ __align__(8) float sXd[GK][BN];
    __shared__ __align__(8) float sXs[GK][MIN ? BN : 2];  // xd times the sum of the group's int8 values
    __shared__ int sArow[BN], sOrow[BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * BM;
    // this block's columns
    int ncol, expert = 0;
    if (tiles) {
        if ((int)blockIdx.y >= *n_tiles) return;
        const int4 tl = tiles[blockIdx.y];
        expert = tl.x;
        ncol = tl.z - tl.y;
        if (tid < BN) {
            const int c = tl.y + min(tid, ncol - 1);
            sArow[tid] = ent[c] / adiv;
            sOrow[tid] = ent[c];
        }
    } else {
        const int c0 = blockIdx.y * BN;
        ncol = min(BN, T - c0);
        if (tid < BN) sArow[tid] = sOrow[tid] = c0 + min(tid, ncol - 1);
    }
    if (row0 >= N) return;
    __syncthreads();
    const size_t rb = cdc::row_bytes(FM, K);
    const uint8_t* Wb = W + ((size_t)expert * N) * rb;
    const cdc::Tabs TB = cdc::global_tabs(FM);
    const int wr0 = BN == 128 ? 32 * (warp & 3) : 16 * warp, wc0 = BN == 128 ? 64 * (warp >> 2) : 0;

    float acc[WR][WN][4];
#pragma unroll
    for (int i = 0; i < WR; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    // split K (grid z > 1): this block's slice of the groups, its sums to the z-th partial output
    const int kgb = blockIdx.z * (kslice / 32), kge = min(K, (int)(blockIdx.z + 1) * kslice) / 32;
    y += blockIdx.z * pstride;
    // Per stage each thread decodes two weight groups (4 consecutive threads take one row's 4 groups; rows past N
    // repeat the last row, their sums are never stored) and loads XP activation groups (BN tokens x 4 groups); the
    // next stage's loads are issued once the current stage is in shared memory.
    const int gk_l = tid & 3;
    const uint8_t* wr[2] = {Wb + (size_t)min(row0 + (tid >> 2), N - 1) * rb, Wb + (size_t)min(row0 + (tid >> 2) + 64, N - 1) * rb};
    int jx[XP];
    size_t xa[XP];
#pragma unroll
    for (int p = 0; p < XP; ++p) {
        jx[p] = min((tid >> 2) + 64 * p, BN - 1);
        xa[p] = (size_t)sArow[jx[p]] * K + 32 * gk_l;
    }
    cdc::G32 q[2];
    int4 xu[XP], xv[XP];
    float xdv[XP];
    auto load = [&](int kg) {
        q[0] = cdc::g32t(FM, wr[0], kg + gk_l, TB);
        q[1] = cdc::g32t(FM, wr[1], kg + gk_l, TB);
#pragma unroll
        for (int p = 0; p < XP; ++p) {
            xu[p] = *reinterpret_cast<const int4*>(xq + xa[p] + 32 * kg);
            xv[p] = *reinterpret_cast<const int4*>(xq + xa[p] + 32 * kg + 16);
            xdv[p] = xd[(xa[p] >> 5) + kg];
        }
    };
    load(kgb);
    for (int kg0 = kgb; kg0 < kge; kg0 += GK) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = (tid >> 2) + 64 * p;
            st_group(sW[gk_l][r], q[p].q);
            sS0[gk_l][r] = q[p].s0;
            if (TWO) sS1[gk_l][r] = q[p].s1;
            if (MIN) sM[gk_l][r] = q[p].m;
        }
#pragma unroll
        for (int p = 0; p < XP; ++p) {
            if (tid + 256 * p < BN * GK) {
                const int x8[8] = {xu[p].x, xu[p].y, xu[p].z, xu[p].w, xv[p].x, xv[p].y, xv[p].z, xv[p].w};
                st_group(sX[gk_l][jx[p]], x8);
                sXd[gk_l][jx[p]] = xdv[p];
                if (MIN) {
                    int s = 0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) s = __dp4a(0x01010101, x8[w], s);
                    sXs[gk_l][jx[p]] = xdv[p] * (float)s;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int gk = 0; gk < GK; ++gk) {
            int2 alo[WR], ahi[WR];
            float s0a[WR], s0b[WR], s1a[WR], s1b[WR], ma[WR], mb[WR];
#pragma unroll
            for (int i = 0; i < WR; ++i) {
                const int ra = wr0 + 16 * i + g;
                alo[i] = *reinterpret_cast<const int2*>(&sW[gk][ra][2 * t]);
                ahi[i] = *reinterpret_cast<const int2*>(&sW[gk][ra + 8][2 * t]);
                s0a[i] = sS0[gk][ra], s0b[i] = sS0[gk][ra + 8];
                s1a[i] = TWO ? sS1[gk][ra] : s0a[i], s1b[i] = TWO ? sS1[gk][ra + 8] : s0b[i];
                ma[i] = MIN ? sM[gk][ra] : 0.0f, mb[i] = MIN ? sM[gk][ra + 8] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < WN; ++j) {
                const int cb = wc0 + 8 * j;
                const int2 b = *reinterpret_cast<const int2*>(&sX[gk][cb + g][2 * t]);
                const float2 xs = *reinterpret_cast<const float2*>(&sXd[gk][cb + 2 * t]);
                const float2 xm = MIN ? *reinterpret_cast<const float2*>(&sXs[gk][cb + 2 * t]) : make_float2(0.0f, 0.0f);
#pragma unroll
                for (int i = 0; i < WR; ++i) {
                    float* a = acc[i][j];
#if __CUDA_ARCH__ >= 800
                    // w = s q - m: acc += xd (s sum(q x)) - m xd sum(x)
                    if (TWO) {
                        int lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
                        mma_k16(lo, alo[i].x, ahi[i].x, b.x);
                        mma_k16(hi, alo[i].y, ahi[i].y, b.y);
                        a[0] = fmaf(xs.x, fmaf(s1a[i], (float)hi[0], s0a[i] * (float)lo[0]), a[0]);
                        a[1] = fmaf(xs.y, fmaf(s1a[i], (float)hi[1], s0a[i] * (float)lo[1]), a[1]);
                        a[2] = fmaf(xs.x, fmaf(s1b[i], (float)hi[2], s0b[i] * (float)lo[2]), a[2]);
                        a[3] = fmaf(xs.y, fmaf(s1b[i], (float)hi[3], s0b[i] * (float)lo[3]), a[3]);
                    } else {
                        int c[4] = {0, 0, 0, 0};
                        mma_k32(c, alo[i].x, ahi[i].x, alo[i].y, ahi[i].y, b.x, b.y);
                        a[0] = fmaf((float)c[0], s0a[i] * xs.x, a[0]);
                        a[1] = fmaf((float)c[1], s0a[i] * xs.y, a[1]);
                        a[2] = fmaf((float)c[2], s0b[i] * xs.x, a[2]);
                        a[3] = fmaf((float)c[3], s0b[i] * xs.y, a[3]);
                    }
                    if (MIN) {
                        a[0] = fmaf(-ma[i], xm.x, a[0]);
                        a[1] = fmaf(-ma[i], xm.y, a[1]);
                        a[2] = fmaf(-mb[i], xm.x, a[2]);
                        a[3] = fmaf(-mb[i], xm.y, a[3]);
                    }
#else
                    // no int8 MMA (before sm_80): the same four sums with dp4a straight from shared memory
                    const int ra = wr0 + 16 * i + g;
                    const int* wa = sW[gk][ra];
                    const int* wb = sW[gk][ra + 8];
                    const int* x0 = sX[gk][cb + 2 * t];
                    const int* x1 = sX[gk][cb + 2 * t + 1];
                    int l[4] = {0, 0, 0, 0}, h[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        l[0] = __dp4a(wa[2 * w], x0[2 * w], l[0]), h[0] = __dp4a(wa[2 * w + 1], x0[2 * w + 1], h[0]);
                        l[1] = __dp4a(wa[2 * w], x1[2 * w], l[1]), h[1] = __dp4a(wa[2 * w + 1], x1[2 * w + 1], h[1]);
                        l[2] = __dp4a(wb[2 * w], x0[2 * w], l[2]), h[2] = __dp4a(wb[2 * w + 1], x0[2 * w + 1], h[2]);
                        l[3] = __dp4a(wb[2 * w], x1[2 * w], l[3]), h[3] = __dp4a(wb[2 * w + 1], x1[2 * w + 1], h[3]);
                    }
                    a[0] += xs.x * (s0a[i] * (float)l[0] + s1a[i] * (float)h[0]) - ma[i] * xm.x;
                    a[1] += xs.y * (s0a[i] * (float)l[1] + s1a[i] * (float)h[1]) - ma[i] * xm.y;
                    a[2] += xs.x * (s0b[i] * (float)l[2] + s1b[i] * (float)h[2]) - mb[i] * xm.x;
                    a[3] += xs.y * (s0b[i] * (float)l[3] + s1b[i] * (float)h[3]) - mb[i] * xm.y;
#endif
                }
            }
        }
        __syncthreads();
        if (kg0 + GK < kge) load(kg0 + GK);
    }
    // C fragment: (row g, tokens 2t, 2t + 1), (row g + 8, same tokens)
#pragma unroll
    for (int i = 0; i < WR; ++i) {
        const int ra = row0 + wr0 + 16 * i + g, rb2 = ra + 8;
#pragma unroll
        for (int j = 0; j < WN; ++j) {
            const int c0 = wc0 + 8 * j + 2 * t, c1 = c0 + 1;
            if (c0 < ncol) {
                float* yo = y + (size_t)sOrow[c0] * ldy;
                if (ra < N) yo[ra] = acc[i][j][0];
                if (rb2 < N) yo[rb2] = acc[i][j][2];
            }
            if (c1 < ncol) {
                float* yo = y + (size_t)sOrow[c1] * ldy;
                if (ra < N) yo[ra] = acc[i][j][1];
                if (rb2 < N) yo[rb2] = acc[i][j][3];
            }
        }
    }
}

}  // namespace mmq

// fq_mm_q_F_BN: grid (ceil(N / 128), token tiles, K slices), 256 threads; K and kslice multiples of 128. With
// more than one K slice, slice z writes its partial sums to y + z pstride (summed by fq_sum_parts). Dense (tiles null): tile y
// takes tokens y BN .. of T, activation row = output row = token. MoE (tiles set): tile y < *n_tiles is (expert,
// begin, end) into the grouped list ent; column c reads activation row ent[c] / adiv and writes output row ent[c].
// Output row r is y + r ldy.
#define FQ_MM_Q(FM, BN)                                                                                                \
    FQ_EXTERN void __launch_bounds__(256)                                                                              \
        fq_mm_q_##FM##_##BN(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq,                \
                            const float* __restrict__ xd, float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, \
                            int adiv, const int4* __restrict__ tiles, const int* __restrict__ n_tiles, int kslice,      \
                            long long pstride) {                                                                       \
        mmq::mm_q<FM, BN>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles, kslice, (size_t)pstride);             \
    }
#define FQ_MM_Q_ALL(FM) FQ_MM_Q(FM, 8) FQ_MM_Q(FM, 16) FQ_MM_Q(FM, 32) FQ_MM_Q(FM, 64) FQ_MM_Q(FM, 128)
FQ_MM_Q_ALL(2)
FQ_MM_Q_ALL(6)
FQ_MM_Q_ALL(7)
FQ_MM_Q_ALL(8)
FQ_MM_Q_ALL(11)
FQ_MM_Q_ALL(12)
FQ_MM_Q_ALL(13)
FQ_MM_Q_ALL(14)
FQ_MM_Q_ALL(16)
FQ_MM_Q_ALL(17)
FQ_MM_Q_ALL(18)
FQ_MM_Q_ALL(19)
FQ_MM_Q_ALL(20)
FQ_MM_Q_ALL(21)
FQ_MM_Q_ALL(22)
FQ_MM_Q_ALL(23)
FQ_MM_Q_ALL(29)
FQ_MM_Q_ALL(39)
FQ_MM_Q_ALL(42)
FQ_MM_Q_ALL(108)

// Float weights (ggml F32 = 0, F16 = 1, BF16 = 30) against f32 activations: Y[T][N] = X W^T, a classic tiled
// SGEMM. Block 256 threads takes 64 rows x 64 tokens, 16 values of K per stage; thread (ty, tx) computes rows
// ty + 16 i and tokens tx + 16 j (i, j < 4). Any N, T; K a multiple of 16. x rows are ldx floats apart.
template <int FT>
__device__ __forceinline__ float ld_w(const uint8_t* w, size_t i) {
    if (FT == 0) return reinterpret_cast<const float*>(w)[i];
    const uint16_t v = reinterpret_cast<const uint16_t*>(w)[i];
    return FT == 1 ? cdc::h2f(v) : bf2f(v);
}

template <int FT>
__device__ __forceinline__ void mm_f(const uint8_t* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                     int T, int kslice, size_t pstride) {
    __shared__ float sw[16][65], sx[16][65];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.x * 64, col0 = blockIdx.y * 64;
    float acc[4][4] = {};
    const int kb = blockIdx.z * kslice, ke = min(K, kb + kslice);
    y += blockIdx.z * pstride;
    for (int k0 = kb; k0 < ke; k0 += 16) {
        // 64 x 16 of each: 4 values per thread, k fastest (coalesced along K)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + 256 * p, kk = i & 15, r = i >> 4;
            sw[kk][r] = row0 + r < N ? ld_w<FT>(W, (size_t)(row0 + r) * K + k0 + kk) : 0.0f;
            sx[kk][r] = col0 + r < T ? x[(size_t)(col0 + r) * ldx + k0 + kk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sw[kk][ty + 16 * i], b[i] = sx[kk][tx + 16 * i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row0 + ty + 16 * i, c = col0 + tx + 16 * j;
            if (r < N && c < T) y[(size_t)c * ldy + r] = acc[i][j];
        }
}

// fq_mm_f: grid (ceil(N / 64), ceil(T / 64), K slices), 256 threads; fmt the ggml type of W; kslice a multiple of
// 16 (partial sums of slice z at y + z pstride, as fq_mm_q).
FQ_EXTERN void __launch_bounds__(256) fq_mm_f(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                              float* __restrict__ y, int ldy, int T, int kslice, long long pstride) {
    if (fmt == 0) mm_f<0>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
    else if (fmt == 1) mm_f<1>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
    else mm_f<30>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
}

// Float weights on the BF16 tensor cores (sm_80 on): x split as hi + lo (both bf16, ~16 mantissa bits together), F32
// weights too (W = hi + lo; BF16 weights are exact): Y = Wh Xh + Wh Xl (+ Wl Xh), f32 accumulation. Block 256
// threads: 128 rows x 64 tokens, 32 values of K per stage; warp w rows 32 (w % 4), tokens 32 (w / 4). Any N, T;
// K and kslice multiples of 32.
namespace mmf {
// [rows][32] bf16 tiles: chunk c (8 values) of row r at chunk c ^ ((r >> 1) & 3), conflict-free ldmatrix
__device__ __forceinline__ int sw(int row, int col) { return row * 32 + ((((col >> 3) ^ ((row >> 1) & 3))) << 3) + (col & 7); }
__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r = 0;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#endif
    return r;
}
__device__ __forceinline__ float bf_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float bf_hi(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }
// 4 floats to hi (and lo) bf16 at a tile position (col % 4 == 0)
__device__ __forceinline__ void st4(uint16_t* th, uint16_t* tl, int row, int col, float4 v) {
    uint2 h;
    h.x = bf2(v.x, v.y), h.y = bf2(v.z, v.w);
    *reinterpret_cast<uint2*>(th + sw(row, col)) = h;
    if (tl) {
        uint2 l;
        l.x = bf2(v.x - bf_lo(h.x), v.y - bf_hi(h.x)), l.y = bf2(v.z - bf_lo(h.y), v.w - bf_hi(h.y));
        *reinterpret_cast<uint2*>(tl + sw(row, col)) = l;
    }
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const uint16_t* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <int FT>
__device__ __forceinline__ void mm_fm(const uint8_t* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                      int T, int kslice, size_t pstride) {
    constexpr bool WL = FT == 0;  // weights need a lo part
    __shared__ __align__(16) uint16_t sWh[128 * 32], sWl[WL ? 128 * 32 : 8], sXh[64 * 32], sXl[64 * 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 128, col0 = blockIdx.y * 64, wm = 32 * (warp & 3), wn = 32 * (warp >> 2);
    const int kb = blockIdx.z * kslice, ke = min(K, kb + kslice);
    y += blockIdx.z * pstride;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    // this thread's global loads per stage: W (F32: 4 float4, rows i >> 3; BF16: 2 x 8 values, rows i >> 2) and
    // x (2 float4, tokens i >> 3), with i = tid + 256 p; rows past N read row N - 1, tokens past T token T - 1
    float4 wf[WL ? 4 : 1];
    uint4 wb[WL ? 1 : 2];
    float4 xf[2];
    auto load = [&](int k0) {
        if (WL) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = tid + 256 * p;
                wf[p] = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + (size_t)min(row0 + (i >> 3), N - 1) * K + k0 + (i & 7) * 4);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = tid + 256 * p;
                wb[p] = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(W) + (size_t)min(row0 + (i >> 2), N - 1) * K + k0 + (i & 3) * 8);
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + 256 * p;
            xf[p] = *reinterpret_cast<const float4*>(x + (size_t)min(col0 + (i >> 3), T - 1) * ldx + k0 + (i & 7) * 4);
        }
    };
    load(kb);
    for (int k0 = kb; k0 < ke; k0 += 32) {
        if (WL) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = tid + 256 * p;
                st4(sWh, sWl, i >> 3, (i & 7) * 4, wf[p]);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = tid + 256 * p;
                *reinterpret_cast<uint4*>(sWh + sw(i >> 2, (i & 3) * 8)) = wb[p];
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + 256 * p;
            st4(sXh, sXl, i >> 3, (i & 7) * 4, xf[p]);
        }
        __syncthreads();
        if (k0 + 32 < ke) load(k0 + 32);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t ah[2][4], al[2][4], bh[2][4], bl[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int o = sw(wm + 16 * i + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4));
                ldsm4(ah[i], sWh + o);
                if (WL) ldsm4(al[i], sWl + o);
            }
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int o = sw(wn + 16 * jj + (lane & 7) + 8 * (lane >> 4), 16 * kk + 8 * ((lane >> 3) & 1));
                ldsm4(bh[jj], sXh + o);
                ldsm4(bl[jj], sXl + o);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* h = &bh[j >> 1][2 * (j & 1)];
                    const uint32_t* l = &bl[j >> 1][2 * (j & 1)];
                    mma(acc[i][j], ah[i], l[0], l[1]);
                    if (WL) mma(acc[i][j], al[i], h[0], h[1]);
                    mma(acc[i][j], ah[i], h[0], h[1]);
                }
        }
        __syncthreads();
    }
    // C fragment: (row g, tokens 2 t4, 2 t4 + 1), (row g + 8, same tokens)
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row0 + wm + 16 * i + g + 8 * (e >> 1), c = col0 + wn + 8 * j + 2 * t4 + (e & 1);
                if (r < N && c < T) y[(size_t)c * ldy + r] = acc[i][j][e];
            }
}
}  // namespace mmf

// fq_mm_fm: grid (ceil(N / 128), ceil(T / 64), K slices), 256 threads; fmt 0 (F32) or 30 (BF16).
FQ_EXTERN void __launch_bounds__(256) fq_mm_fm(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                               float* __restrict__ y, int ldy, int T, int kslice, long long pstride) {
    if (fmt == 0) mmf::mm_fm<0>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
    else mmf::mm_fm<30>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
}

// y[t][n] = sum_z parts[z pstride + t ldy + n] for n < N, t < T (the split-K partials, in slice order)
FQ_EXTERN void fq_sum_parts(const float* __restrict__ parts, int S, long long pstride, float* __restrict__ y, int ldy, int N, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * T) return;
    const size_t o = (size_t)(i / N) * ldy + i % N;
    float s = 0.0f;
    for (int z = 0; z < S; ++z) s += parts[z * pstride + o];
    y[o] = s;
}

// The expert lists of a batch: ids [n] (n = tokens x n_used, entry i = token i / n_used's slot i % n_used) grouped
// by expert into ent (entry indices, expert-major), and the tiles of at most BN entries of one expert: tiles[k] =
// (expert, begin, end, 0), *n_tiles of them. One block of 1024 threads; n_expert <= 1024.
FQ_EXTERN void __launch_bounds__(1024) fq_moe_group(const int* __restrict__ ids, int n, int n_expert, int BN, int* __restrict__ ent, int4* __restrict__ tiles,
                                                    int* __restrict__ n_tiles) {
    __shared__ int cnt[1024], off[1024], wc[32], wt[32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    // exclusive scans of the entry counts and of the tile counts over the experts (thread e: expert e)
    const int c = tid < n_expert ? cnt[tid] : 0, nt = (c + BN - 1) / BN;
    int sc = c, st = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, sc, o), b = __shfl_up_sync(0xffffffffu, st, o);
        if (lane >= o) {
            sc += a;
            st += b;
        }
    }
    if (lane == 31) {
        wc[w] = sc;
        wt[w] = st;
    }
    __syncthreads();
    if (w == 0) {
        int a = wc[lane], b = wt[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, a, o), y = __shfl_up_sync(0xffffffffu, b, o);
            if (lane >= o) {
                a += x;
                b += y;
            }
        }
        wc[lane] = a;
        wt[lane] = b;
    }
    __syncthreads();
    const int eo = sc - c + (w > 0 ? wc[w - 1] : 0), to = st - nt + (w > 0 ? wt[w - 1] : 0);
    off[tid] = eo;
    for (int b = 0; b < nt; ++b) tiles[to + b] = make_int4(tid, eo + b * BN, eo + min((b + 1) * BN, c), 0);
    if (tid == 1023) *n_tiles = to + nt;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) ent[atomicAdd(&off[ids[i]], 1)] = i;
}
