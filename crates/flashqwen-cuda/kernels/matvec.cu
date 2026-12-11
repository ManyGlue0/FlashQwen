// Generic dense kernels for a weight matrix in any supported format: activation quantization, the decode matvec
// and the row gather (embeddings, tests). Quantized formats go through codecs.cuh with int8 activations (q8_1 blocks
// of 32, as llama.cpp's mmvq); F32 / F16 / BF16 matrices take f32 activations.
#include "mvq.cuh"
#include "route.cuh"

// q8_1 activations: one warp per 32-value block, d = amax / 127, xq = round(x / d). n a multiple of 32.
FQ_EXTERN void fq_quant_q8_1(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] : 0.0f;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    if (i < n) {
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
}

// fq_mv_q_multi_F: up to four matrices of format F reading the same x (K values) in one launch, y_i = W_i x: the
// blocks of matrix 0 first, then those of 1, ... (ceil(n_i tpr / 256) each; n_i 0 for an unused slot).
#define FQ_MVQ_MULTI(FM)                                                                                              FQ_EXTERN void __launch_bounds__(256)                                                                                 fq_mv_q_multi_##FM(const int8_t* __restrict__ xq, const float* __restrict__ xd, int K, int tpr,                                      const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,                                                   const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,                                                   const uint8_t* __restrict__ w2, float* __restrict__ y2, int n2,                                                   const uint8_t* __restrict__ w3, float* __restrict__ y3, int n3) {                              const int rpb = 256 / tpr, b0 = (n0 + rpb - 1) / rpb, b1 = (n1 + rpb - 1) / rpb, b2 = (n2 + rpb - 1) / rpb;         int b = blockIdx.x;                                                                                               if (b < b0) return mvq_tpr<FM>(w0, xq, xd, y0, n0, K, 0, 0, tpr, b);                                              b -= b0;                                                                                                          if (b < b1) return mvq_tpr<FM>(w1, xq, xd, y1, n1, K, 0, 0, tpr, b);                                              b -= b1;                                                                                                          if (b < b2) return mvq_tpr<FM>(w2, xq, xd, y2, n2, K, 0, 0, tpr, b);                                              mvq_tpr<FM>(w3, xq, xd, y3, n3, K, 0, 0, tpr, b - b2);                                                        }
FQ_MVQ_MULTI(12)
FQ_MVQ_MULTI(13)
FQ_MVQ_MULTI(14)
FQ_MVQ_MULTI(23)
FQ_MVQ_MULTI(108)

// One kernel per weight format (fq_mv_q_<ggml id>, fq_mv_q_ex_<ggml id>): a kernel's register count is that of
// its own decoder, not of the costliest format (one kernel for all ran at 128 registers, a quarter occupancy).
//
// fq_mv_q_F: y[n] (+)= W[n] . x for a quantized W [N][K] in its GGUF block layout. tpr threads per row (8, 16, 32,
// 64 or 128: short rows take fewer, few rows more), 256 / tpr rows per block. add != 0 accumulates into y.
//
// fq_mv_q_ex_F, the MoE matvec: grid (N tpr / 256, n_used). Slot s multiplies rows [ids[s] N, ids[s] N + N) of a
// stacked expert tensor with its activations (xq + s * x_stride; x_stride = 0 when every slot reads the same
// input) into y + s * y_stride.
#define FQ_MVQ_KERNELS(FM)                                                                                        \
    FQ_EXTERN void __launch_bounds__(256)                                                                         \
        fq_mv_q_##FM(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,   \
                     float* __restrict__ y, int N, int K, int add, int tpr) {                                     \
        mvq_tpr<FM>(w, xq, xd, y, N, K, add, 0, tpr);                                                             \
    }                                                                                                             \
    FQ_EXTERN void __launch_bounds__(256)                                                                         \
        fq_mv_q_ex_##FM(const uint8_t* __restrict__ w, const int* __restrict__ ids, const int8_t* __restrict__ xq, \
                        const float* __restrict__ xd, int x_stride, float* __restrict__ y, int y_stride, int N,   \
                        int K, int tpr) {                                                                         \
        const int s = blockIdx.y;                                                                                 \
        mvq_tpr<FM>(w, xq + (size_t)s * x_stride, xd + (size_t)s * x_stride / 32, y + (size_t)s * y_stride, N, K, \
                    0, (size_t)ids[s] * N, tpr);                                                                  \
    }
// A short chain: up to 8 token rows against W at once (each weight group decoded once), with the arguments of
// fq_mm_q_F_BN (mm.cu). Dense: activation and output row r for r < T. Grouped (MoE, tiles of at most 8 entries):
// block y takes tile k = (expert, first, end) of the entry list; entry c reads activation row ent[c] / adiv and
// writes output row ent[c]. tpr (8, 16 or 32) threads per weight row, 256 / tpr rows per block.
template <int FM, int TPR>
__device__ __forceinline__ void mvqt_rows(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                          float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                          const int* __restrict__ n_tiles) {
    __shared__ int sA[8], sO[8];
    __shared__ float red[8][8];  // [warp][token row], TPR > 32
    int nr, expert = 0;
    if (tiles) {
        if ((int)blockIdx.y >= *n_tiles) return;
        const int4 tl = tiles[blockIdx.y];
        expert = tl.x;
        nr = min(8, tl.z - tl.y);
        if ((int)threadIdx.x < nr) {
            sA[threadIdx.x] = ent[tl.y + threadIdx.x] / adiv;
            sO[threadIdx.x] = ent[tl.y + threadIdx.x];
        }
    } else {
        nr = min(T, 8);
        if ((int)threadIdx.x < nr) sA[threadIdx.x] = sO[threadIdx.x] = threadIdx.x;
    }
    __syncthreads();
    const int t = threadIdx.x % TPR, row = blockIdx.x * (256 / TPR) + threadIdx.x / TPR;
    const int G = K / 32;
    const uint8_t* r = W + ((size_t)expert * N + min(row, N - 1)) * cdc::row_bytes(FM, K);
    const cdc::Tabs TB = cdc::global_tabs(FM);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // rows past N compute nothing but stay for the reductions
    for (int g = row < N ? t : G; g < G; g += TPR) {
        const cdc::G32 q = cdc::g32t(FM, r, g, TB);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < nr) {
                const int8_t* xg = xq + (size_t)sA[j] * K + 32 * g;
                const int4 a = *reinterpret_cast<const int4*>(xg), b = *reinterpret_cast<const int4*>(xg + 16);
                const int x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                const float sc = xd[(size_t)sA[j] * G + g];
                acc[j] += cdc::g32_dot(q, x, sc, sc);
            }
        }
    }
    constexpr int WS = TPR < 32 ? TPR : 32;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int o = WS / 2; o > 0; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
    }
    if (TPR > 32) {
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) red[w][j] = acc[j];
        }
        __syncthreads();
        if (t == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = 0.0f;
                for (int k = 0; k < TPR / 32; ++k) v += red[w + k][j];
                acc[j] = v;
            }
        }
    }
    if (t == 0 && row < N) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < nr) y[(size_t)sO[j] * ldy + row] = acc[j];
    }
}

#define FQ_MVQT_KERNEL(FM)                                                                                                   FQ_EXTERN void __launch_bounds__(256)                                                                                        fq_mv_qt_##FM(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,                       float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,                       const int* __restrict__ n_tiles, int tpr) {                                                                 switch (tpr) {                                                                                                               case 8: mvqt_rows<FM, 8>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break;                                 case 16: mvqt_rows<FM, 16>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break;                               case 64: mvqt_rows<FM, 64>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break;                               case 128: mvqt_rows<FM, 128>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break;                             default: mvqt_rows<FM, 32>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break;                           }                                                                                                                    }

FQ_MVQ_KERNELS(2)
FQ_MVQ_KERNELS(6)
FQ_MVQ_KERNELS(7)
FQ_MVQ_KERNELS(8)
FQ_MVQ_KERNELS(11)
FQ_MVQ_KERNELS(12)
FQ_MVQ_KERNELS(13)
FQ_MVQ_KERNELS(14)
FQ_MVQ_KERNELS(16)
FQ_MVQ_KERNELS(17)
FQ_MVQ_KERNELS(18)
FQ_MVQ_KERNELS(19)
FQ_MVQ_KERNELS(20)
FQ_MVQ_KERNELS(21)
FQ_MVQ_KERNELS(22)
FQ_MVQ_KERNELS(23)
FQ_MVQ_KERNELS(29)
FQ_MVQ_KERNELS(39)
FQ_MVQ_KERNELS(42)
FQ_MVQ_KERNELS(108)
FQ_MVQT_KERNEL(2)
FQ_MVQT_KERNEL(6)
FQ_MVQT_KERNEL(7)
FQ_MVQT_KERNEL(8)
FQ_MVQT_KERNEL(11)
FQ_MVQT_KERNEL(12)
FQ_MVQT_KERNEL(13)
FQ_MVQT_KERNEL(14)
FQ_MVQT_KERNEL(16)
FQ_MVQT_KERNEL(17)
FQ_MVQT_KERNEL(18)
FQ_MVQT_KERNEL(19)
FQ_MVQT_KERNEL(20)
FQ_MVQT_KERNEL(21)
FQ_MVQT_KERNEL(22)
FQ_MVQT_KERNEL(23)
FQ_MVQT_KERNEL(29)
FQ_MVQT_KERNEL(39)
FQ_MVQT_KERNEL(42)
FQ_MVQT_KERNEL(108)

// fq_mv_qt_g2_F_S: the grouped short chain of fq_mv_qt_F (routed experts, tiles in block y < gridDim.y - 1) and,
// in the last block row, the shared expert Ws [N][K] of format S over the T dense rows (activations xqs / xds,
// output ys rows ldys apart): one launch for both. tpr 16 or 32.
#define FQ_MVQT_G2(FM, FS)                                                                                         \
    FQ_EXTERN void __launch_bounds__(256)                                                                          \
        fq_mv_qt_g2_##FM##_##FS(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K,       \
                                const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, \
                                int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles, \
                                const int* __restrict__ n_tiles, int tpr, const int8_t* __restrict__ xqs,         \
                                const float* __restrict__ xds, float* __restrict__ ys, int ldys) {                 \
        if (blockIdx.y == gridDim.y - 1) {                                                                         \
            if (tpr == 16) mvqt_rows<FS, 16>(Ws, N, K, xqs, xds, ys, ldys, T, nullptr, 1, nullptr, nullptr);       \
            else mvqt_rows<FS, 32>(Ws, N, K, xqs, xds, ys, ldys, T, nullptr, 1, nullptr, nullptr);                 \
            return;                                                                                                \
        }                                                                                                          \
        if (tpr == 16) mvqt_rows<FM, 16>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles);                   \
        else mvqt_rows<FM, 32>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles);                             \
    }
#define FQ_MVQT_G2_ALL(FM) FQ_MVQT_G2(FM, 13) FQ_MVQT_G2(FM, 14) FQ_MVQT_G2(FM, 108)
FQ_MVQT_G2_ALL(12)
FQ_MVQT_G2_ALL(13)
FQ_MVQT_G2_ALL(14)
FQ_MVQT_G2_ALL(16)
FQ_MVQT_G2_ALL(17)
FQ_MVQT_G2_ALL(18)
FQ_MVQT_G2_ALL(19)
FQ_MVQT_G2_ALL(21)
FQ_MVQT_G2_ALL(22)
FQ_MVQT_G2_ALL(23)
FQ_MVQT_G2_ALL(29)

// element i of a float-typed row (ggml ids: 0 F32, 1 F16, 30 BF16)
__device__ __forceinline__ float fval(const void* row, int fmt, int i) {
    if (fmt == 0) return reinterpret_cast<const float*>(row)[i];
    const uint16_t v = reinterpret_cast<const uint16_t*>(row)[i];
    return fmt == 1 ? cdc::h2f(v) : bf2f(v);
}

// Row `row` of W (rows `ld` values apart, K by default) against x: this lane's partial sum.
template <int FM>
__device__ __forceinline__ float mvf_dot(const uint8_t* __restrict__ w, const float* __restrict__ x, size_t row, int K, int lane, int ld = 0) {
    constexpr int ES = FM == 0 ? 4 : 2;
    const uint8_t* r = w + row * (size_t)(ld ? ld : K) * ES;
    float acc = 0.0f;
    if (K % 128 == 0) {  // 4 values per lane and step (16-byte loads for F32, 8-byte for the halves)
        // unrolled: the loads of several steps in flight at once (one at a time is latency bound)
#pragma unroll 8
        for (int i = 4 * lane; i < K; i += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(x + i);
            float a, b, c, d;
            if (FM == 0) {
                const float4 v = *reinterpret_cast<const float4*>(r + 4 * (size_t)i);
                a = v.x; b = v.y; c = v.z; d = v.w;
            } else {
                const uint2 v = *reinterpret_cast<const uint2*>(r + 2 * (size_t)i);
                if (FM == 1) {
                    a = cdc::h2f(v.x & 0xffff); b = cdc::h2f(v.x >> 16); c = cdc::h2f(v.y & 0xffff); d = cdc::h2f(v.y >> 16);
                } else {
                    a = bf2f(v.x & 0xffff); b = bf2f(v.x >> 16); c = bf2f(v.y & 0xffff); d = bf2f(v.y >> 16);
                }
            }
            acc = fmaf(a, xv.x, acc);
            acc = fmaf(b, xv.y, acc);
            acc = fmaf(c, xv.z, acc);
            acc = fmaf(d, xv.w, acc);
        }
    } else {
        for (int i = lane; i < K; i += 32) acc = fmaf(fval(r, FM, i), x[i], acc);
    }
    return acc;
}

// y[n] (+)= W[n] . x for a float-typed W [N][K] (F32 / F16 / BF16) and f32 x; a warp per row.
FQ_EXTERN void __launch_bounds__(256) fq_mv_f(const uint8_t* __restrict__ w, int fmt, const float* __restrict__ x, float* __restrict__ y, int N, int K,
                                              int add) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float acc = warp_sum(fmt == 0 ? mvf_dot<0>(w, x, row, K, lane) : fmt == 1 ? mvf_dot<1>(w, x, row, K, lane) : mvf_dot<30>(w, x, row, K, lane));
    if (lane == 0) y[row] = add ? y[row] + acc : acc;
}

// fq_mv_f over up to two float matrices of the same format reading the same x: the blocks of matrix 0, then of 1.
FQ_EXTERN void __launch_bounds__(256) fq_mv_f_multi(int fmt, const float* __restrict__ x, int K, const uint8_t* __restrict__ w0, float* __restrict__ y0,
                                                    int n0, const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1) {
    const int b0 = (n0 + 7) / 8, second = (int)blockIdx.x >= b0;
    const uint8_t* w = second ? w1 : w0;
    float* y = second ? y1 : y0;
    const int N = second ? n1 : n0, row = ((int)blockIdx.x - (second ? b0 : 0)) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float acc = warp_sum(fmt == 0 ? mvf_dot<0>(w, x, row, K, lane) : fmt == 1 ? mvf_dot<1>(w, x, row, K, lane) : mvf_dot<30>(w, x, row, K, lane));
    if (lane == 0) y[row] = acc;
}

// y[t][n] = W[n] . x[t] for a float W (F32 / BF16) and T <= 8 token rows of f32 x (rows ldx apart; y rows ldy
// apart): WPR warps per weight row, each a WPR-th of K (a multiple of 128 WPR), 8 / WPR rows per block. The
// weights are read once for all the rows (a short pass: speculative verify, draft rows), where the tensor-core
// tile of fq_mm_fm would be mostly empty.
template <int FM, int WPR>
__device__ __forceinline__ void mv_ft(const uint8_t* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                      int T) {
    constexpr int ES = FM == 0 ? 4 : 2, RPB = 8 / WPR;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * RPB + w / WPR, pw = w % WPR, kp = K / WPR;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (row < N) {
        const uint8_t* r = W + ((size_t)row * K + (size_t)pw * kp) * ES;
        const float* xr = x + pw * kp;
#pragma unroll 4
        for (int i = 4 * lane; i < kp; i += 128) {
            float a, b, c, d;
            if (FM == 0) {
                const float4 v = *reinterpret_cast<const float4*>(r + 4 * (size_t)i);
                a = v.x; b = v.y; c = v.z; d = v.w;
            } else {
                const uint2 v = *reinterpret_cast<const uint2*>(r + 2 * (size_t)i);
                a = bf2f(v.x & 0xffff); b = bf2f(v.x >> 16); c = bf2f(v.y & 0xffff); d = bf2f(v.y >> 16);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const float4 xv = *reinterpret_cast<const float4*>(xr + (size_t)t * ldx + i);
                    acc[t] = fmaf(a, xv.x, fmaf(b, xv.y, fmaf(c, xv.z, fmaf(d, xv.w, acc[t]))));
                }
            }
        }
    }
    __shared__ float part[8][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) part[w][t] = v;
    }
    __syncthreads();
    if (pw == 0 && lane < T && row < N) {
        float v = 0.0f;
        for (int k = 0; k < WPR; ++k) v += part[w + k][lane];
        y[(size_t)lane * ldy + row] = v;
    }
}

// fq_mv_ft: grid ceil(N / (8 / wpr)), 256 threads; fmt 0 (F32) or 30 (BF16), wpr 1, 2, 4 or 8.
FQ_EXTERN void __launch_bounds__(256) fq_mv_ft(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                               float* __restrict__ y, int ldy, int T, int wpr) {
#define FQ_MV_FT_CASE(P)                                                        if (wpr == P) {                                                                 if (fmt == 0) mv_ft<0, P>(W, N, K, x, ldx, y, ldy, T);                      else mv_ft<30, P>(W, N, K, x, ldx, y, ldy, T);                              return;                                                                 }
    FQ_MV_FT_CASE(1)
    FQ_MV_FT_CASE(2)
    FQ_MV_FT_CASE(4)
    FQ_MV_FT_CASE(8)
#undef FQ_MV_FT_CASE
}

// fq_mv_q_ex2_F_S: fq_mv_q_ex_F over n_used routed slots plus the shared expert as slot n_used (grid y n_used + 1),
// whose weights ws [N][K] are in format S: one launch for both, the small shared matvec beside the routed ones.
#define FQ_MVQ_EX2(FM, FS)                                                                                             FQ_EXTERN void __launch_bounds__(256)                                                                                  fq_mv_q_ex2_##FM##_##FS(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,                                                    const int* __restrict__ ids, const int8_t* __restrict__ xq,                                                        const float* __restrict__ xd, int x_stride, float* __restrict__ y, int y_stride,                                   int N, int K, int tpr) {                                                                   const int s = blockIdx.y;                                                                                          xq += (size_t)s * x_stride;                                                                                        xd += (size_t)s * x_stride / 32;                                                                                   y += (size_t)s * y_stride;                                                                                         if (s == gridDim.y - 1) mvq_tpr<FS>(ws, xq, xd, y, N, K, 0, 0, tpr);                                               else mvq_tpr<FM>(w, xq, xd, y, N, K, 0, (size_t)ids[s] * N, tpr);                                              }
// (the routed formats of the Unsloth quants; their shared experts are Q8_0, Q5_K or Q6_K)
#define FQ_MVQ_EX2_ALL(FM) FQ_MVQ_EX2(FM, 8) FQ_MVQ_EX2(FM, 13) FQ_MVQ_EX2(FM, 14) FQ_MVQ_EX2(FM, 108)
FQ_MVQ_EX2_ALL(12)
FQ_MVQ_EX2_ALL(13)
FQ_MVQ_EX2_ALL(14)
FQ_MVQ_EX2_ALL(16)
FQ_MVQ_EX2_ALL(17)
FQ_MVQ_EX2_ALL(18)
FQ_MVQ_EX2_ALL(19)
FQ_MVQ_EX2_ALL(21)
FQ_MVQ_EX2_ALL(22)
FQ_MVQ_EX2_ALL(23)
FQ_MVQ_EX2_ALL(29)

// The MoE router, 256 threads: y = W x for an F32 W [N][K] (two warps per row, each half of K: 4 rows per block)
// and, by the first K / 256 blocks, x quantized to q8_1 (xq, xd) as fq_quant_q8_1 for the expert projections (K a
// multiple of 256).
// The last block to finish (counted in *done, zero between launches) routes over the first n_expert logits
// (moe_route_warp).
FQ_EXTERN void __launch_bounds__(256) fq_router(const uint8_t* __restrict__ wt, const float* __restrict__ x, float* __restrict__ y, int N, int K,
                                                int8_t* __restrict__ xq, float* __restrict__ xd, int* __restrict__ ids, float* __restrict__ wts,
                                                int n_expert, int n_used, unsigned* __restrict__ done) {
    const int i = blockIdx.x * 256 + threadIdx.x, w = threadIdx.x >> 5, row = blockIdx.x * 4 + (w >> 1), lane = threadIdx.x & 31;
    if (i < K) {
        const float v = x[i];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if (lane == 0) xd[i >> 5] = d;
    }
    __shared__ float half[4];
    // the second warp of a row takes the second half of K (a row of K / 2 values, from W + K / 2 floats)
    const float acc = row < N ? warp_sum(mvf_dot<0>(wt + (w & 1) * (K / 2) * 4, x + (w & 1) * (K / 2), row, K / 2, lane, K)) : 0.0f;
    if (lane == 0 && (w & 1)) half[w >> 1] = acc;
    __syncthreads();
    if (lane == 0 && !(w & 1) && row < N) y[row] = acc + half[w >> 1];
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) *done = 0;
    if (threadIdx.x < 32) moe_route_warp(y, ids, wts, n_expert, n_used);
}

// out[b][:] = dequant(W[rows[b]]) for any format, K values per row; grid = number of rows.
FQ_EXTERN void fq_rows(const uint8_t* __restrict__ w, int fmt, const int* __restrict__ rows, int K, float* __restrict__ out) {
    const size_t r = (size_t)rows[blockIdx.x];
    out += (size_t)blockIdx.x * K;
    if (fmt == 0 || fmt == 1 || fmt == 30) {
        const uint8_t* p = w + r * (size_t)K * (fmt == 0 ? 4 : 2);
        for (int i = threadIdx.x; i < K; i += blockDim.x) out[i] = fval(p, fmt, i);
        return;
    }
    const uint8_t* p = w + r * cdc::row_bytes(fmt, K);
    for (int g = threadIdx.x; g < K / 32; g += blockDim.x) {
        const cdc::G32 q = cdc::g32(fmt, p, g);
#pragma unroll
        for (int i = 0; i < 32; ++i) out[32 * g + i] = (i < 16 ? q.s0 : q.s1) * (float)(int8_t)((q.q[i >> 2] >> (8 * (i & 3))) & 0xff) - q.m;
    }
}

// y[n] (+)= W[n] . x with x kept in f32 (no q8_1 rounding of the activations): slower, for accuracy checks.
template <int FM>
__device__ __forceinline__ float mvx_dot(const uint8_t* __restrict__ w, const float* __restrict__ x, size_t row, int K, int lane) {
    const uint8_t* r = w + row * cdc::row_bytes(FM, K);
    const cdc::Tabs T = cdc::global_tabs(FM);
    float acc = 0.0f;
    for (int g = lane; g < K / 32; g += 32) {
        const cdc::G32 q = cdc::g32t(FM, r, g, T);
        const float* xg = x + 32 * g;
        float t0 = 0.0f, t1 = 0.0f, s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float a = (float)(int8_t)(q.q[i >> 2] >> (8 * (i & 3))), b = (float)(int8_t)(q.q[4 + (i >> 2)] >> (8 * (i & 3)));
            t0 = fmaf(a, xg[i], t0);
            t1 = fmaf(b, xg[16 + i], t1);
            s0 += xg[i];
            s1 += xg[16 + i];
        }
        acc += q.s0 * t0 + q.s1 * t1 - q.m * (s0 + s1);
    }
    return acc;
}

FQ_EXTERN void __launch_bounds__(256) fq_mv_qx(const uint8_t* __restrict__ w, int fmt, const float* __restrict__ x, float* __restrict__ y, int N, int K,
                                               int add) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    float acc = 0.0f;
#define FQ_MVX(FM) acc = mvx_dot<FM>(w, x, row, K, lane)
    CDC_DISPATCH(fmt, FQ_MVX)
#undef FQ_MVX
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add ? y[row] + acc : acc;
}
