// The hyper-connection mix (docs/MODEL.md) in three kernels instead of eight: the previous block's pending combine,
// grouped RMS norm and q8_1 quantization; the down projection with its silu / inject epilogue; quantization of the
// low-rank vector, up projection and the gated stream mean. Numerics follow the unfused kernels (fq_rms, fq_quant_q8_1, fq_mv_q,
// fq_hc_lo, fq_hc_pre, fq_hc_post) except for the summation order of the norm.
#include "mvq.cuh"

__device__ __forceinline__ float hc_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float hc_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// Part 1a, grid HC (a block per stream), 1024 threads, D a multiple of 1024 and at most 4096. With y or ed set
// first the pending combine of the previous block, h += y * 2 sigmoid(inject[s]) (fq_hc_post), written back; ed
// set: y is the unsummed MoE output, y = sum_e wts[e] ed[e] + sigmoid(sg) sd (fq_moe_sum). Then
// xn = h * (1 / rms of the stream) * nw, quantized to q8_1 (xq, xd: a warp per group as in fq_quant_q8_1), and
// the 1 / rms to inv[s] for part 2.
FQ_EXTERN void __launch_bounds__(1024) fq_hc_norm(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                  const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                  const float* __restrict__ sg, int n_used,
                                                 const float* __restrict__ nw, int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ inv,
                                                 int D, float eps) {
    const int s = blockIdx.x, t = threadIdx.x, nk = D / 1024;
    float v[4];
    float ss = 0.0f;
    const bool post = y || ed;
    const float ig = post ? hc_sigm(inject[s]) : 0.0f;
    const float sgs = ed ? hc_sigm(sg[0]) : 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < nk) {
            const int i = s * D + 1024 * k + t;
            v[k] = h[i];
            if (post) {
                const int j = 1024 * k + t;
                float yj;
                if (ed) {
                    float acc = 0.0f;
                    for (int e = 0; e < n_used; ++e) acc += wts[e] * ed[e * D + j];
                    yj = acc + sgs * sd[j];
                } else {
                    yj = y[j];
                }
                v[k] += yj * 2.0f * ig;
                h[i] = v[k];
            }
            ss += v[k] * v[k];
        }
    }
    const float iv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    if (t == 0) inv[s] = iv;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < nk) {
            const int i = s * D + 1024 * k + t;
            const float x = v[k] * iv * nw[i];
            const float amax = warp_max(fabsf(x));
            const float d = amax / 127.0f;
            xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
            if ((t & 31) == 0) xd[i >> 5] = d;
        }
    }
}

// Part 1b: rows of the down projection W [NR][K] against part 1a's activations, TPR threads per row:
// lo[r] = silu(acc / HC) for r < R, inject[r - R] = acc / HC for the rest (inject may be null when NR == R).
template <int FM, int TPR>
__device__ __forceinline__ void hc_down(const int8_t* __restrict__ xq, const float* __restrict__ xd, const uint8_t* __restrict__ W, int NR, int K, int R,
                                        int HC, float* __restrict__ lo, float* __restrict__ inject) {
    const int tr = threadIdx.x % TPR, row = blockIdx.x * (256 / TPR) + threadIdx.x / TPR;
    float acc = row < NR ? mvq_dot<FM, TPR>(W, xq, xd, row, K, tr) : 0.0f;
    acc = row_sum<TPR>(acc);
    if (tr == 0 && row < NR) {
        if (row < R) lo[row] = hc_silu(acc / (float)HC);
        else if (inject) inject[row - R] = acc / (float)HC;
    }
}

// Part 2. Every block quantizes lo (R = 32 TPR values) into shared memory and computes the up projection rows
// s D + i (W [HC D][R]) of E = 256 / TPR / HC consecutive elements i: gate[s D + i] = acc, then
// x[i] = mean_s xn[s][i] * sigmoid(gate[s][i]) with xn = h * inv[s] * nw rebuilt from part 1's norm.
template <int FM, int TPR>
__device__ __forceinline__ void hc_mix2(const float* __restrict__ lo, const uint8_t* __restrict__ W, const float* __restrict__ h,
                                        const float* __restrict__ nw, const float* __restrict__ inv, float* __restrict__ gate, float* __restrict__ x,
                                        int HC, int D) {
    constexpr int R = 32 * TPR, RPB = 256 / TPR;
    __shared__ __align__(16) int8_t sxq[R];
    __shared__ float sxd[R / 32];
    __shared__ float sg[RPB];
    const int t = threadIdx.x;
    for (int k = t; k < R; k += 256) {
        const float v = lo[k];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        sxq[k] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((k & 31) == 0) sxd[k >> 5] = d;
    }
    __syncthreads();
    const int E = RPB / HC, j = t / TPR, s = j / E, e = j % E, i = blockIdx.x * E + e, row = s * D + i, tr = t % TPR;
    float acc = mvq_dot<FM, TPR>(W, sxq, sxd, row, R, tr);
    acc = row_sum<TPR>(acc);
    if (tr == 0) {
        gate[row] = acc;
        sg[j] = h[row] * inv[s] * nw[row] * hc_sigm(acc);
    }
    __syncthreads();
    if (t < E) {
        float a = 0.0f;
        for (int k = 0; k < HC; ++k) a += sg[k * E + t];
        x[blockIdx.x * E + t] = a / (float)HC;
    }
}

// fq_hc_down_F: grid ceil(NR tpr / 256), 256 threads, tpr 32, 64 or 128. fq_hc_mix2_F: grid D / E, 256 threads;
// R = 256.
#define FQ_HC_KERNELS(FM)                                                                                                        \
    FQ_EXTERN void __launch_bounds__(256) fq_hc_down_##FM(const int8_t* __restrict__ xq, const float* __restrict__ xd,             \
                                                          const uint8_t* __restrict__ W, int NR, int K, int R, int HC,             \
                                                          float* __restrict__ lo, float* __restrict__ inject, int tpr) {           \
        if (tpr == 128) hc_down<FM, 128>(xq, xd, W, NR, K, R, HC, lo, inject);                                                    \
        else if (tpr == 64) hc_down<FM, 64>(xq, xd, W, NR, K, R, HC, lo, inject);                                                 \
        else hc_down<FM, 32>(xq, xd, W, NR, K, R, HC, lo, inject);                                                                \
    }                                                                                                                            \
    FQ_EXTERN void __launch_bounds__(256) fq_hc_mix2_##FM(const float* __restrict__ lo, const uint8_t* __restrict__ W,             \
                                                          const float* __restrict__ h, const float* __restrict__ nw,               \
                                                          const float* __restrict__ inv, float* __restrict__ gate, float* __restrict__ x, \
                                                          int HC, int D) {                                                         \
        hc_mix2<FM, 8>(lo, W, h, nw, inv, gate, x, HC, D);                                                                        \
    }
FQ_HC_KERNELS(8)
FQ_HC_KERNELS(12)
FQ_HC_KERNELS(13)
FQ_HC_KERNELS(14)
FQ_HC_KERNELS(23)
FQ_HC_KERNELS(108)
