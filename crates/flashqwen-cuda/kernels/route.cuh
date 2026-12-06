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


// The routing by one block of at least n_expert threads (a multiple of 32, n_expert <= blockDim.x): softmax over
// the router logits, the n_used largest (ties: lower id) by n_used block-wide argmax rounds, weights renormalized
// over them. Logits are read past L1 (they may come from other blocks of the same kernel).
__device__ __forceinline__ void moe_route_block(const float* logits, int* __restrict__ ids, float* __restrict__ wts, int n_expert, int n_used) {
    __shared__ float sel[64];
    const int i = threadIdx.x;
    const float l = i < n_expert ? __ldcg(logits + i) : -INFINITY;
    const float m = block_max(l);
    const float e = i < n_expert ? expf(l - m) : 0.0f;
    const float s = block_sum(e);
    float p = i < n_expert ? e / s : -1.0f;
    float tot = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float v = p;
        int b = i;
        block_argmax(v, b);  // every thread gets the winner
        if (i == b) p = -1.0f;
        if (i == 0) {
            ids[k] = b;
            sel[k] = v;
        }
        tot += v;
    }
    __syncthreads();
    if (i < n_used) wts[i] = sel[i] / tot;
}
