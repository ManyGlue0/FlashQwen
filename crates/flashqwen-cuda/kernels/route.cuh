#pragma once
// Block-wide argmax and the MoE routing, shared by the routing kernels (forward.cu, matvec.cu).
#include "common.cuh"

// (value, index) pair reduction: the larger value wins, ties go to the lower index
__device__ __forceinline__ void amax_merge(float& v, int& i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) {
        v = v2;
        i = i2;
    }
}

__device__ __forceinline__ void block_argmax(float& v, int& i) {
    __shared__ float sv[32];
    __shared__ int si[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax_merge(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();  // a previous call's readers are done with sv / si
    if (lane == 0) {
        sv[w] = v;
        si[w] = i;
    }
    __syncthreads();
    v = lane < nw ? sv[lane] : -INFINITY;
    i = lane < nw ? si[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax_merge(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
}


// The routing by one warp (its lanes; n_expert <= 256, n_used <= 32): softmax over the router logits, the n_used
// largest (ties: lower id) by n_used warp argmax rounds over 8 values per lane, weights renormalized over them.
// Logits are read past L1 (they may come from other blocks of the same kernel).
__device__ __forceinline__ void moe_route_warp(const float* logits, int* __restrict__ ids, float* __restrict__ wts, int n_expert, int n_used) {
    const int lane = threadIdx.x & 31;
    float p[8], m = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        p[k] = lane + 32 * k < n_expert ? __ldcg(logits + lane + 32 * k) : -INFINITY;
        m = fmaxf(m, p[k]);
    }
    m = warp_max(m);
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        p[k] = lane + 32 * k < n_expert ? expf(p[k] - m) : 0.0f;
        s += p[k];
    }
    s = warp_sum(s);
#pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = lane + 32 * k < n_expert ? p[k] / s : -1.0f;
    float mine = 0.0f, tot = 0.0f;
    int my_id = 0;
    for (int r = 0; r < n_used; ++r) {
        float v = -2.0f;
        int i = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < 8; ++k) amax_merge(v, i, p[k], lane + 32 * k);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax_merge(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (lane + 32 * k == i) p[k] = -1.0f;
        if (lane == r) mine = v, my_id = i;
        tot += v;
    }
    if (lane < n_used) {
        ids[lane] = my_id;
        wts[lane] = mine / tot;
    }
}
