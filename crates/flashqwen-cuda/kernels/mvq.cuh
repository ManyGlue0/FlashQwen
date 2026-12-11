#pragma once
// The quantized dot product core shared by the matvec kernels (matvec.cu) and the fused kernels that feed it their
// own activations (hc.cu): a row of any GGUF format against q8_1 activations, split over TPR threads.
#include "codecs.cuh"

// Part of the dot of row `row` (format FM) with the int8 activations: thread t of the TPR threads of the row takes
// groups t, t + TPR, ...
template <int FM, int TPR>
__device__ __forceinline__ float mvq_dot(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd, size_t row,
                                         int K, int t) {
    const uint8_t* r = w + row * cdc::row_bytes(FM, K);
    const cdc::Tabs T = cdc::global_tabs(FM);
    float acc = 0.0f;
    for (int g = t; g < K / 32; g += TPR) {
        const cdc::G32 q = cdc::g32t(FM, r, g, T);
        const int4 a = *reinterpret_cast<const int4*>(xq + 32 * g), b = *reinterpret_cast<const int4*>(xq + 32 * g + 16);
        const int x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float s = xd[g];
        acc += cdc::g32_dot(q, x, s, s);
    }
    return acc;
}

// Sum over the TPR threads of a row (aligned groups of TPR threads; TPR > 32 spans several warps). Every thread of
// the block must call it; thread 0 of the row gets the sum.
template <int TPR>
__device__ __forceinline__ float row_sum(float v) {
    if (TPR <= 32) {
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    } else {
        __shared__ float part[8];
        v = warp_sum(v);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
        __syncthreads();
        float s = 0.0f;
        if (threadIdx.x % TPR == 0) {
            const int w0 = threadIdx.x >> 5;
#pragma unroll
            for (int k = 0; k < TPR / 32; ++k) s += part[w0 + k];
        }
        return s;
    }
}

// y[row] (+)= W[wrow0 + row] . x with TPR threads per row and 256 / TPR rows per block (this block: blk).
template <int FM, int TPR>
__device__ __forceinline__ void mvq_rows(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                         float* __restrict__ y, int N, int K, int add, size_t wrow0, int blk) {
    const int t = threadIdx.x % TPR, row = blk * (256 / TPR) + threadIdx.x / TPR;
    float acc = row < N ? mvq_dot<FM, TPR>(w, xq, xd, wrow0 + row, K, t) : 0.0f;
    acc = row_sum<TPR>(acc);
    if (t == 0 && row < N) y[row] = add ? y[row] + acc : acc;
}

template <int FM>
__device__ __forceinline__ void mvq_tpr(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                        float* __restrict__ y, int N, int K, int add, size_t wrow0, int tpr, int blk = -1) {
    if (blk < 0) blk = blockIdx.x;
    switch (tpr) {
        case 8: mvq_rows<FM, 8>(w, xq, xd, y, N, K, add, wrow0, blk); break;
        case 16: mvq_rows<FM, 16>(w, xq, xd, y, N, K, add, wrow0, blk); break;
        case 64: mvq_rows<FM, 64>(w, xq, xd, y, N, K, add, wrow0, blk); break;
        case 128: mvq_rows<FM, 128>(w, xq, xd, y, N, K, add, wrow0, blk); break;
        default: mvq_rows<FM, 32>(w, xq, xd, y, N, K, add, wrow0, blk); break;
    }
}
