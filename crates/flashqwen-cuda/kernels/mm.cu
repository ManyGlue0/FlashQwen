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
                                     const int* __restrict__ n_tiles) {
    constexpr bool TWO = two_sc(FM), MIN = has_min(FM);
    constexpr int NT = BN / 8;
    __shared__ __align__(16) int sW[GK][BM][8];
    __shared__ __align__(16) int sX[GK][BN][8];
    __shared__ float sS0[GK][BM], sS1[GK][TWO ? BM : 1], sM[GK][MIN ? BM : 1];
    __shared__ __align__(8) float sXd[GK][BN];
    __shared__ __align__(8) float sXs[GK][MIN ? BN : 2];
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

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int KG = K / 32;
    for (int kg0 = 0; kg0 < KG; kg0 += GK) {
        // weights: 128 rows x 4 groups, two per thread (4 consecutive threads take one row's 4 groups)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int gk = tid & 3, r = (tid >> 2) + 64 * p, row = row0 + r;
            cdc::G32 q;
            if (row < N) {
                q = cdc::g32t(FM, Wb + (size_t)row * rb, kg0 + gk, TB);
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) q.q[w] = 0;
                q.s0 = q.s1 = q.m = 0.0f;
            }
            st_group(sW[gk][r], q.q);
            sS0[gk][r] = q.s0;
            if (TWO) sS1[gk][r] = q.s1;
            if (MIN) sM[gk][r] = q.m;
        }
        // activations: BN tokens x 4 groups, one per thread
        if (tid < BN * GK) {
            const int gk = tid & 3, j = tid >> 2;
            const size_t a = (size_t)sArow[j] * K + 32 * (kg0 + gk);
            const int4 u = *reinterpret_cast<const int4*>(xq + a), v = *reinterpret_cast<const int4*>(xq + a + 16);
            const int q[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
            st_group(sX[gk][j], q);
            sXd[gk][j] = xd[a >> 5];
            if (MIN) {
                int s = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) s = __dp4a(0x01010101, q[w], s);
                sXs[gk][j] = (float)s;
            }
        }
        __syncthreads();
        const int r0 = 16 * warp;
#pragma unroll
        for (int gk = 0; gk < GK; ++gk) {
            const int2 alo = *reinterpret_cast<const int2*>(&sW[gk][r0 + g][2 * t]);
            const int2 ahi = *reinterpret_cast<const int2*>(&sW[gk][r0 + g + 8][2 * t]);
            const float s0a = sS0[gk][r0 + g], s0b = sS0[gk][r0 + g + 8];
            const float s1a = TWO ? sS1[gk][r0 + g] : s0a, s1b = TWO ? sS1[gk][r0 + g + 8] : s0b;
            const float ma = MIN ? sM[gk][r0 + g] : 0.0f, mb = MIN ? sM[gk][r0 + g + 8] : 0.0f;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int2 b = *reinterpret_cast<const int2*>(&sX[gk][8 * j + g][2 * t]);
                const float2 xs = *reinterpret_cast<const float2*>(&sXd[gk][8 * j + 2 * t]);
                const float2 xm = MIN ? *reinterpret_cast<const float2*>(&sXs[gk][8 * j + 2 * t]) : make_float2(0.0f, 0.0f);
#if __CUDA_ARCH__ >= 800
                if (TWO) {
                    int lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
                    mma_k16(lo, alo.x, ahi.x, b.x);
                    mma_k16(hi, alo.y, ahi.y, b.y);
                    acc[j][0] += cdc::g32_fin(lo[0], hi[0], 0, 0, s0a, s1a, 0.0f, xs.x, xs.x);
                    acc[j][1] += cdc::g32_fin(lo[1], hi[1], 0, 0, s0a, s1a, 0.0f, xs.y, xs.y);
                    acc[j][2] += cdc::g32_fin(lo[2], hi[2], 0, 0, s0b, s1b, 0.0f, xs.x, xs.x);
                    acc[j][3] += cdc::g32_fin(lo[3], hi[3], 0, 0, s0b, s1b, 0.0f, xs.y, xs.y);
                } else {
                    int c[4] = {0, 0, 0, 0};
                    mma_k32(c, alo.x, ahi.x, alo.y, ahi.y, b.x, b.y);
                    // one scale for the group: g32_fin with the whole sum in the first half
                    acc[j][0] += cdc::g32_fin(c[0], 0, (int)xm.x, 0, s0a, s0a, ma, xs.x, xs.x);
                    acc[j][1] += cdc::g32_fin(c[1], 0, (int)xm.y, 0, s0a, s0a, ma, xs.y, xs.y);
                    acc[j][2] += cdc::g32_fin(c[2], 0, (int)xm.x, 0, s0b, s0b, mb, xs.x, xs.x);
                    acc[j][3] += cdc::g32_fin(c[3], 0, (int)xm.y, 0, s0b, s0b, mb, xs.y, xs.y);
                }
#else
                // no int8 MMA (before sm_80): the same four sums with dp4a straight from shared memory
                {
                    const int* wa = sW[gk][r0 + g];
                    const int* wb = sW[gk][r0 + g + 8];
                    const int* x0 = sX[gk][8 * j + 2 * t];
                    const int* x1 = sX[gk][8 * j + 2 * t + 1];
                    int l[4] = {0, 0, 0, 0}, h[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        l[0] = __dp4a(wa[2 * w], x0[2 * w], l[0]), h[0] = __dp4a(wa[2 * w + 1], x0[2 * w + 1], h[0]);
                        l[1] = __dp4a(wa[2 * w], x1[2 * w], l[1]), h[1] = __dp4a(wa[2 * w + 1], x1[2 * w + 1], h[1]);
                        l[2] = __dp4a(wb[2 * w], x0[2 * w], l[2]), h[2] = __dp4a(wb[2 * w + 1], x0[2 * w + 1], h[2]);
                        l[3] = __dp4a(wb[2 * w], x1[2 * w], l[3]), h[3] = __dp4a(wb[2 * w + 1], x1[2 * w + 1], h[3]);
                    }
                    if (TWO) {
                        acc[j][0] += cdc::g32_fin(l[0], h[0], 0, 0, s0a, s1a, 0.0f, xs.x, xs.x);
                        acc[j][1] += cdc::g32_fin(l[1], h[1], 0, 0, s0a, s1a, 0.0f, xs.y, xs.y);
                        acc[j][2] += cdc::g32_fin(l[2], h[2], 0, 0, s0b, s1b, 0.0f, xs.x, xs.x);
                        acc[j][3] += cdc::g32_fin(l[3], h[3], 0, 0, s0b, s1b, 0.0f, xs.y, xs.y);
                    } else {
                        acc[j][0] += cdc::g32_fin(l[0] + h[0], 0, (int)xm.x, 0, s0a, s0a, ma, xs.x, xs.x);
                        acc[j][1] += cdc::g32_fin(l[1] + h[1], 0, (int)xm.y, 0, s0a, s0a, ma, xs.y, xs.y);
                        acc[j][2] += cdc::g32_fin(l[2] + h[2], 0, (int)xm.x, 0, s0b, s0b, mb, xs.x, xs.x);
                        acc[j][3] += cdc::g32_fin(l[3] + h[3], 0, (int)xm.y, 0, s0b, s0b, mb, xs.y, xs.y);
                    }
                }
#endif
            }
        }
        __syncthreads();
    }
    // C fragment: (row g, tokens 2t, 2t + 1), (row g + 8, same tokens)
    const int ra = row0 + 16 * warp + g, rb2 = ra + 8;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int c0 = 8 * j + 2 * t, c1 = c0 + 1;
        if (c0 < ncol) {
            float* yo = y + (size_t)sOrow[c0] * ldy;
            if (ra < N) yo[ra] = acc[j][0];
            if (rb2 < N) yo[rb2] = acc[j][2];
        }
        if (c1 < ncol) {
            float* yo = y + (size_t)sOrow[c1] * ldy;
            if (ra < N) yo[ra] = acc[j][1];
            if (rb2 < N) yo[rb2] = acc[j][3];
        }
    }
}

}  // namespace mmq

// fq_mm_q_F_BN: grid (ceil(N / 128), token tiles), 256 threads; K a multiple of 128. Dense (tiles null): tile y
// takes tokens y BN .. of T, activation row = output row = token. MoE (tiles set): tile y < *n_tiles is (expert,
// begin, end) into the grouped list ent; column c reads activation row ent[c] / adiv and writes output row ent[c].
// Output row r is y + r ldy.
#define FQ_MM_Q(FM, BN)                                                                                                \
    FQ_EXTERN void __launch_bounds__(256)                                                                              \
        fq_mm_q_##FM##_##BN(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq,                \
                            const float* __restrict__ xd, float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, \
                            int adiv, const int4* __restrict__ tiles, const int* __restrict__ n_tiles) {               \
        mmq::mm_q<FM, BN>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles);                                      \
    }
#define FQ_MM_Q_ALL(FM) FQ_MM_Q(FM, 8) FQ_MM_Q(FM, 16) FQ_MM_Q(FM, 32) FQ_MM_Q(FM, 64)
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
                                     int T) {
    __shared__ float sw[16][65], sx[16][65];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.x * 64, col0 = blockIdx.y * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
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

// fq_mm_f: grid (ceil(N / 64), ceil(T / 64)), 256 threads; fmt the ggml type of W.
FQ_EXTERN void __launch_bounds__(256) fq_mm_f(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                              float* __restrict__ y, int ldy, int T) {
    if (fmt == 0) mm_f<0>(W, N, K, x, ldx, y, ldy, T);
    else if (fmt == 1) mm_f<1>(W, N, K, x, ldx, y, ldy, T);
    else mm_f<30>(W, N, K, x, ldx, y, ldy, T);
}

// The expert lists of a batch: ids [n] (n = tokens x n_used, entry i = token i / n_used's slot i % n_used) grouped
// by expert into ent (entry indices, expert-major), and the tiles of at most BN entries of one expert: tiles[k] =
// (expert, begin, end, 0), *n_tiles of them. One block of 1024 threads; n_expert <= 1024.
FQ_EXTERN void __launch_bounds__(1024) fq_moe_group(const int* __restrict__ ids, int n, int n_expert, int BN, int* __restrict__ ent, int4* __restrict__ tiles,
                                                    int* __restrict__ n_tiles) {
    __shared__ int cnt[1024], off[1024];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_expert; e += 1024) cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int o = 0, nt = 0;
        for (int e = 0; e < n_expert; ++e) {
            off[e] = o;
            for (int b = 0; b < cnt[e]; b += BN) tiles[nt++] = make_int4(e, o + b, o + min(b + BN, cnt[e]), 0);
            o += cnt[e];
        }
        *n_tiles = nt;
    }
    __syncthreads();
    for (int i = tid; i < n; i += 1024) ent[atomicAdd(&off[ids[i]], 1)] = i;
}
