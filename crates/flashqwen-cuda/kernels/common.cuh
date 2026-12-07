#pragma once
// Shared helpers for FlashQwen kernels.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define FQ_EXTERN extern "C" __global__

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Sum / max over a block of up to 1024 threads (blockDim.x a multiple of 32). Every thread gets the result.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) part[w] = v;
    __syncthreads();
    v = (threadIdx.x & 31) < nw ? part[threadIdx.x & 31] : 0.0f;
    return warp_sum(v);
}

__device__ __forceinline__ float block_max(float v) {
    __shared__ float part[32];
    v = warp_max(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) part[w] = v;
    __syncthreads();
    v = (threadIdx.x & 31) < nw ? part[threadIdx.x & 31] : -INFINITY;
    return warp_max(v);
}

__device__ __forceinline__ float bf2f(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }

// The rope position of cell `cell` for rotated pair p. The frequency table holds, after the n_rot / 2 frequencies,
// each pair's M-RoPE section (0 t, 1 h, 2 w; int bits) and then the image positions: {delta, img_end, -, -} and
// per cell below img_end its (t, h, w). Cells from img_end on (text after the last image, or every cell without
// images: img_end 0) sit at cell - delta in every section.
__device__ __forceinline__ int mrope_pos(const float* __restrict__ freq, int n_rot, int cell, int p) {
    const int* mr = reinterpret_cast<const int*>(freq + n_rot);
    return cell >= mr[1] ? cell - mr[0] : mr[4 + 3 * cell + __float_as_int(freq[n_rot / 2 + p])];
}
