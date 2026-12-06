// Generic dense kernels for a weight matrix in any supported format: activation quantization, the decode matvec
// and the row gather (embeddings, tests). Quantized formats go through codecs.cuh with int8 activations (q8_1 blocks
// of 32, as llama.cpp's mmvq); F32 / F16 / BF16 matrices take f32 activations.
#include "codecs.cuh"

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

// A warp's dot of row `row` (format FM) with the int8 activations: lane takes groups lane + 32 i.
template <int FM>
__device__ __forceinline__ float mvq_dot(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd, size_t row,
                                         int K, int lane) {
    const uint8_t* r = w + row * cdc::row_bytes(FM, K);
    const cdc::Tabs T = cdc::global_tabs(FM);
    float acc = 0.0f;
    for (int g = lane; g < K / 32; g += 32) {
        const cdc::G32 q = cdc::g32t(FM, r, g, T);
        const int4 a = *reinterpret_cast<const int4*>(xq + 32 * g), b = *reinterpret_cast<const int4*>(xq + 32 * g + 16);
        const int x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float s = xd[g];
        acc += cdc::g32_dot(q, x, s, s);
    }
    return acc;
}

// y[n] (+)= W[n] . x for a quantized W [N][K] in its GGUF block layout; 8 warps per block, a warp per row.
// add != 0 accumulates into y.
FQ_EXTERN void __launch_bounds__(256) fq_mv_q(const uint8_t* __restrict__ w, int fmt, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                              float* __restrict__ y, int N, int K, int add) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    float acc = 0.0f;
#define FQ_MVQ(FM) acc = mvq_dot<FM>(w, xq, xd, row, K, lane)
    CDC_DISPATCH(fmt, FQ_MVQ)
#undef FQ_MVQ
    acc = warp_sum(acc);
    if (lane == 0) y[row] = add ? y[row] + acc : acc;
}

// element i of a float-typed row (ggml ids: 0 F32, 1 F16, 30 BF16)
__device__ __forceinline__ float fval(const void* row, int fmt, int i) {
    if (fmt == 0) return reinterpret_cast<const float*>(row)[i];
    const uint16_t v = reinterpret_cast<const uint16_t*>(row)[i];
    return fmt == 1 ? cdc::h2f(v) : bf2f(v);
}

template <int FM>
__device__ __forceinline__ float mvf_dot(const uint8_t* __restrict__ w, const float* __restrict__ x, size_t row, int K, int lane) {
    constexpr int ES = FM == 0 ? 4 : 2;
    const uint8_t* r = w + row * (size_t)K * ES;
    float acc = 0.0f;
    if (K % 128 == 0) {  // 4 values per lane and step (16-byte loads for F32, 8-byte for the halves)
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

// MoE matvec: grid (N / 8, n_used). Slot s multiplies rows [ids[s] N, ids[s] N + N) of a stacked expert tensor
// with its activations (xq + s * x_stride; x_stride = 0 when every slot reads the same input) into y + s N.
FQ_EXTERN void __launch_bounds__(256) fq_mv_q_ex(const uint8_t* __restrict__ w, int fmt, const int* __restrict__ ids, const int8_t* __restrict__ xq,
                                                 const float* __restrict__ xd, int x_stride, float* __restrict__ y, int N, int K) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, s = blockIdx.y;
    if (row >= N) return;
    const size_t r = (size_t)ids[s] * N + row;
    xq += (size_t)s * x_stride;
    xd += (size_t)s * x_stride / 32;
    float acc = 0.0f;
#define FQ_MVQ(FM) acc = mvq_dot<FM>(w, xq, xd, r, K, lane)
    CDC_DISPATCH(fmt, FQ_MVQ)
#undef FQ_MVQ
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t)s * N + row] = acc;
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
