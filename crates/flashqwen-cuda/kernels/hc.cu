// The hyper-connection mix (docs/MODEL.md) in three kernels instead of eight: the previous block's pending combine,
// grouped RMS norm and q8_1 quantization; the down projection with its silu / inject epilogue; quantization of the
// low-rank vector, up projection and the gated stream mean. Numerics follow the unfused kernels (fq_rms, fq_quant_q8_1, fq_mv_q,
// fq_hc_lo, fq_hc_pre, fq_hc_post) except for the summation order of the norm.
#include "mvq.cuh"

__device__ __forceinline__ float hc_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float hc_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// 1 / rms of stream s from the NB partial sums of squares ssp[s][NB] of its D values.
__device__ __forceinline__ float hc_inv(const float* __restrict__ ssp, int s, int NB, int D, float eps) {
    float ss = 0.0f;
    for (int b = 0; b < NB; ++b) ss += ssp[s * NB + b];
    return 1.0f / sqrtf(ss / D + eps);
}

// Part 1a, grid (HC, D / 256), 256 threads, a value each. With y or ed set first the pending combine of the
// previous block, h += y * 2 sigmoid(inject[s]) (fq_hc_post), written back; ed set: y is the unsummed MoE output,
// y = sum_e wts[e] ed[e] + sigmoid(sg) sd (fq_moe_sum). Then h * nw quantized to q8_1 (xq, xd: a warp per group as
// in fq_quant_q8_1; q8_1 is scale-invariant, so the 1 / rms of the norm is applied by its users), and the block's
// sum of squares of h to ssp[s][blockIdx.y].
__device__ __forceinline__ void hc_norm1(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                 const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                 const float* __restrict__ sg, int n_used, const float* __restrict__ nw, int8_t* __restrict__ xq,
                                                 float* __restrict__ xd, float* __restrict__ ssp, int D) {
    const int s = blockIdx.x, j = blockIdx.y * 256 + threadIdx.x, i = s * D + j;
    float v = h[i];
    if (y || ed) {
        float yj;
        if (ed) {
            float acc = 0.0f;
            for (int e = 0; e < n_used; ++e) acc += wts[e] * ed[e * D + j];
            yj = acc + hc_sigm(sg[0]) * sd[j];
        } else {
            yj = y[j];
        }
        v += yj * 2.0f * hc_sigm(inject[s]);
        h[i] = v;
    }
    const float ss = block_sum(v * v);
    if (threadIdx.x == 0) ssp[s * gridDim.y + blockIdx.y] = ss;
    const float x = v * nw[i];
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
    if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
}

FQ_EXTERN void __launch_bounds__(256) fq_hc_norm(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                 const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                 const float* __restrict__ sg, int n_used, const float* __restrict__ nw, int8_t* __restrict__ xq,
                                                 float* __restrict__ xd, float* __restrict__ ssp, int D) {
    hc_norm1(h, y, inject, ed, wts, sd, sg, n_used, nw, xq, xd, ssp, D);
}

// fq_hc_norm over T tokens (a short pass): grid (HC, D / 256, T), every buffer [T][...]: h, xq [T][HC D], y [T][D],
// inject [T][HC], ed [T][n_used][D], sd [T][D], wts [T][n_used], router logits [T][ld] (the shared expert's gate
// at n_expert), ssp [T][HC][D / 256].
FQ_EXTERN void __launch_bounds__(256) fq_hc_norm_t(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                   const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                   const float* __restrict__ logits, int ld, int n_expert, int n_used, const float* __restrict__ nw,
                                                   int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ ssp, int D) {
    const int t = blockIdx.z, HC = gridDim.x, NB = gridDim.y;
    const size_t n = (size_t)HC * D;
    hc_norm1(h + t * n, y ? y + (size_t)t * D : y, inject ? inject + t * HC : inject, ed ? ed + (size_t)t * n_used * D : ed, wts ? wts + t * n_used : wts,
             sd ? sd + (size_t)t * D : sd, logits ? logits + (size_t)t * ld + n_expert : logits, n_used, nw, xq + t * n, xd + t * n / 32, ssp + (size_t)t * HC * NB, D);
}

// Part 1b: rows of the down projection W [NR][HC D] against part 1a's activations, TPR (<= D / 32) threads per row,
// each stream's part of the dot scaled by its 1 / rms: lo[r] = silu(acc / HC) for r < R, inject[r - R] = acc / HC
// for the rest (inject may be null when NR == R).
template <int FM, int TPR>
__device__ __forceinline__ void hc_down(const int8_t* __restrict__ xq, const float* __restrict__ xd, const uint8_t* __restrict__ W, int NR, int D, int R,
                                        int HC, float* __restrict__ lo, float* __restrict__ inject, const float* __restrict__ ssp, int NB, float eps) {
    __shared__ float inv[8];
    const int tr = threadIdx.x % TPR, row = blockIdx.x * (256 / TPR) + threadIdx.x / TPR, gps = D / 32;
    const bool fast = row < NR && gps == TPR && HC <= 4;
    float acc = 0.0f;
    // one group per stream and thread (the usual shape): every stream's weights and activations loaded at once,
    // before the norm's 1 / rms is read and shared, then the dots (a loop over the streams waits for one round
    // trip to memory per stream)
    cdc::G32 q[4];
    int4 u[4], b[4];
    float sc[4];
    if (fast) {
        const uint8_t* r = W + (size_t)row * cdc::row_bytes(FM, HC * D);
        const cdc::Tabs T = cdc::global_tabs(FM);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < HC) {
                const int g = s * gps + tr;
                q[s] = cdc::g32t(FM, r, g, T);
                u[s] = *reinterpret_cast<const int4*>(xq + 32 * g);
                b[s] = *reinterpret_cast<const int4*>(xq + 32 * g + 16);
                sc[s] = xd[g];
            }
        }
    }
    if (threadIdx.x < HC) inv[threadIdx.x] = hc_inv(ssp, threadIdx.x, NB, D, eps);
    __syncthreads();
    if (fast) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < HC) {
                const int x[8] = {u[s].x, u[s].y, u[s].z, u[s].w, b[s].x, b[s].y, b[s].z, b[s].w};
                acc += cdc::g32_dot(q[s], x, sc[s], sc[s]) * inv[s];
            }
        }
    } else if (row < NR) {
        const uint8_t* r = W + (size_t)row * cdc::row_bytes(FM, HC * D);
        const cdc::Tabs T = cdc::global_tabs(FM);
        for (int s = 0; s < HC; ++s) {
            float a = 0.0f;
            for (int g = s * gps + tr; g < (s + 1) * gps; g += TPR) {
                const cdc::G32 q = cdc::g32t(FM, r, g, T);
                const int4 u = *reinterpret_cast<const int4*>(xq + 32 * g), b = *reinterpret_cast<const int4*>(xq + 32 * g + 16);
                const int x[8] = {u.x, u.y, u.z, u.w, b.x, b.y, b.z, b.w};
                const float sc = xd[g];
                a += cdc::g32_dot(q, x, sc, sc);
            }
            acc += a * inv[s];
        }
    }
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
                                        const float* __restrict__ nw, const float* __restrict__ ssp, int NB, float eps, float* __restrict__ gate,
                                        float* __restrict__ x, int HC, int D) {
    static_assert(TPR == 8, "one group of the R = 256 row per thread");
    constexpr int R = 32 * TPR, RPB = 256 / TPR;
    __shared__ __align__(16) int8_t sxq[R];
    __shared__ float sxd[R / 32];
    __shared__ float sg[RPB];
    __shared__ float inv[8];
    const int t = threadIdx.x;
    if (t < HC) inv[t] = hc_inv(ssp, t, NB, D, eps);
    const int E = RPB / HC, j = t / TPR, s = j / E, e = j % E, i = blockIdx.x * E + e, row = s * D + i, tr = t % TPR;
    // this thread's weight group and the row's stream value first: they do not depend on lo
    const cdc::G32 q = cdc::g32t(FM, W + (size_t)row * cdc::row_bytes(FM, R), tr, cdc::global_tabs(FM));
    const float hv = tr == 0 ? h[row] * nw[row] : 0.0f;
    for (int k = t; k < R; k += 256) {
        const float v = lo[k];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        sxq[k] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((k & 31) == 0) sxd[k >> 5] = d;
    }
    __syncthreads();
    const int4 u = *reinterpret_cast<const int4*>(sxq + 32 * tr), b = *reinterpret_cast<const int4*>(sxq + 32 * tr + 16);
    const int xv[8] = {u.x, u.y, u.z, u.w, b.x, b.y, b.z, b.w};
    float acc = cdc::g32_dot(q, xv, sxd[tr], sxd[tr]);
    acc = row_sum<TPR>(acc);
    if (tr == 0) {
        gate[row] = acc;
        sg[j] = hv * inv[s] * hc_sigm(acc);
    }
    __syncthreads();
    if (t < E) {
        float a = 0.0f;
        for (int k = 0; k < HC; ++k) a += sg[k * E + t];
        x[blockIdx.x * E + t] = a / (float)HC;
    }
}

// fq_hc_down_F: grid ceil(NR tpr / 256), 256 threads, tpr 32 or 64 (<= D / 32). fq_hc_mix2_F: grid D / E, 256
// threads; R = 256. ssp: part 1a's NB partial sums of squares per stream.
#define FQ_HC_KERNELS(FM)                                                                                                        \
    FQ_EXTERN void __launch_bounds__(256) fq_hc_down_##FM(const int8_t* __restrict__ xq, const float* __restrict__ xd,             \
                                                          const uint8_t* __restrict__ W, int NR, int D, int R, int HC,             \
                                                          float* __restrict__ lo, float* __restrict__ inject, int tpr,             \
                                                          const float* __restrict__ ssp, int NB, float eps) {                      \
        if (tpr == 64) hc_down<FM, 64>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                        \
        else hc_down<FM, 32>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                                  \
    }                                                                                                                            \
    FQ_EXTERN void __launch_bounds__(256) fq_hc_mix2_##FM(const float* __restrict__ lo, const uint8_t* __restrict__ W,             \
                                                          const float* __restrict__ h, const float* __restrict__ nw,               \
                                                          const float* __restrict__ ssp, int NB, float eps,                        \
                                                          float* __restrict__ gate, float* __restrict__ x, int HC, int D) {        \
        hc_mix2<FM, 8>(lo, W, h, nw, ssp, NB, eps, gate, x, HC, D);                                                               \
    }
// The same over T tokens (grid y the token): xq / xd [T][HC D], lo [T][R], inject [T][HC], ssp [T][HC][NB], h /
// gate [T][HC D], x [T][D].
#define FQ_HC_T_KERNELS(FM)                                                                                                          FQ_EXTERN void __launch_bounds__(256) fq_hc_down_t_##FM(const int8_t* __restrict__ xq, const float* __restrict__ xd,                                                                       const uint8_t* __restrict__ W, int NR, int D, int R, int HC,                                                                       float* __restrict__ lo, float* __restrict__ inject, int tpr,                                                                       const float* __restrict__ ssp, int NB, float eps) {                            const int t = blockIdx.y;                                                                                                        const size_t n = (size_t)HC * D;                                                                                                 xq += t * n;                                                                                                                     xd += t * n / 32;                                                                                                                lo += t * R;                                                                                                                     if (inject) inject += t * HC;                                                                                                    ssp += t * HC * NB;                                                                                                              if (tpr == 64) hc_down<FM, 64>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                                else hc_down<FM, 32>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                                      }                                                                                                                                FQ_EXTERN void __launch_bounds__(256) fq_hc_mix2_t_##FM(const float* __restrict__ lo, const uint8_t* __restrict__ W,                                                                       const float* __restrict__ h, const float* __restrict__ nw,                                                                         const float* __restrict__ ssp, int NB, float eps,                                                                                  float* __restrict__ gate, float* __restrict__ x, int HC, int D, int R) {         const int t = blockIdx.y;                                                                                                        const size_t n = (size_t)HC * D;                                                                                                 hc_mix2<FM, 8>(lo + t * R, W, h + t * n, nw, ssp + t * HC * NB, NB, eps, gate + t * n, x + (size_t)t * D, HC, D);             }
FQ_HC_T_KERNELS(8)
FQ_HC_T_KERNELS(12)
FQ_HC_T_KERNELS(13)
FQ_HC_T_KERNELS(14)
FQ_HC_T_KERNELS(23)
FQ_HC_T_KERNELS(108)

FQ_HC_KERNELS(8)
FQ_HC_KERNELS(12)
FQ_HC_KERNELS(13)
FQ_HC_KERNELS(14)
FQ_HC_KERNELS(23)
FQ_HC_KERNELS(108)
