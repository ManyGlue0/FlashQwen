// KV cache formats of the sparse attention layers. A cache is [cell][n_kv] rows of 256 channels (head size 256),
// each row KV_ROW(fmt) bytes, 16-byte aligned:
//   0 f16 (512 B): 256 halves.
//   1 q8  (272 B): 256 int8 | 8 f16 scales. Values -127..127 (symmetric).
//   2 q6  (208 B): 128 B low nibbles (channel c: byte c / 2, the low nibble for even c) | 64 B high bits (channel c:
//                  byte c / 4, bits 2 (c % 4)) | 8 f16 scales. Values q - 32 with q in 1..63 (symmetric).
//   3 q4  (144 B): 128 B nibbles (as q6) | 8 f16 scales. Values q - 8 with q in 0..15, scale = the group's signed
//                  extreme / -8 (as ggml q4_0: the largest magnitude is exact).
// Quant groups are 32 channels (one warp of the writing block) with an f16 scale at the end of the row.
#pragma once
#include "common.cuh"

// A windowed cache (the MTP head's with --draft-window): a ring of `wrap` cells, position p in cell p % wrap, its
// pooled indexer keys a ring of wrap / bs blocks. wrap 0: a cache of the whole context, cell = position.
__device__ __forceinline__ int ring_cell(int p, int wrap) {
    return wrap ? p % wrap : p;
}

// The first complete block a token with nblk complete blocks may attend to: all of them without a window; with one,
// the ring's blocks but the one being filled and those the up to 8 cells of a rejected draft pass overwrite ahead.
__device__ __forceinline__ int ring_lo(int nblk, int bs, int wrap) {
    return wrap ? max(0, nblk - (wrap / bs - 1 - (8 + bs - 1) / bs)) : 0;
}

enum : int { KV_F16 = 0, KV_Q8 = 1, KV_Q6 = 2, KV_Q4 = 3 };
__host__ __device__ constexpr int kv_row(int fmt) { return fmt == KV_Q8 ? 272 : fmt == KV_Q6 ? 208 : fmt == KV_Q4 ? 144 : 512; }
// offset of the scales in a row
__host__ __device__ constexpr int kv_sc(int fmt) { return fmt == KV_Q8 ? 256 : fmt == KV_Q6 ? 192 : 128; }

__device__ __forceinline__ float kv_h2f(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ uint16_t kv_f2h(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Store channel c (IEEE divisions, so the stored row does not depend on --use_fast_math) (thread c of a block of 256: one quant group per warp, every lane takes part) of cache row `row`.
__device__ __forceinline__ void kv_store(void* cache, int fmt, size_t row, int c, float v) {
    uint8_t* r = reinterpret_cast<uint8_t*>(cache) + row * kv_row(fmt);
    if (fmt == KV_F16) {
        reinterpret_cast<uint16_t*>(r)[c] = kv_f2h(v);
        return;
    }
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(v));
    uint16_t* sc = reinterpret_cast<uint16_t*>(r + kv_sc(fmt));
    if (fmt == KV_Q8) {
        const uint16_t sh = kv_f2h(__fdiv_rn(amax, 127.0f));
        const float s = kv_h2f(sh);
        const int q = s == 0.0f ? 0 : (int)fminf(fmaxf(rintf(__fdiv_rn(v, s)), -127.0f), 127.0f);
        reinterpret_cast<int8_t*>(r)[c] = (int8_t)q;
        if (lane == 0) sc[c >> 5] = sh;
        return;
    }
    int q;
    uint16_t sh;
    if (fmt == KV_Q6) {
        sh = kv_f2h(__fdiv_rn(amax, 31.0f));
        const float s = kv_h2f(sh);
        q = (s == 0.0f ? 0 : (int)fminf(fmaxf(rintf(__fdiv_rn(v, s)), -31.0f), 31.0f)) + 32;
    } else {
        // the group's signed extreme (the first lane with the largest magnitude) maps to -8
        const unsigned m = __ballot_sync(0xffffffffu, fabsf(v) == amax);
        const float ext = __shfl_sync(0xffffffffu, v, __ffs(m) - 1);
        sh = kv_f2h(__fdiv_rn(ext, -8.0f));
        const float s = kv_h2f(sh);
        q = s == 0.0f ? 8 : (int)fminf(fmaxf(rintf(__fdiv_rn(v, s)) + 8.0f, 0.0f), 15.0f);
    }
    const int q1 = __shfl_down_sync(0xffffffffu, q, 1), q2 = __shfl_down_sync(0xffffffffu, q, 2), q3 = __shfl_down_sync(0xffffffffu, q, 3);
    if ((c & 1) == 0) r[c >> 1] = (uint8_t)((q & 15) | ((q1 & 15) << 4));
    if (fmt == KV_Q6 && (c & 3) == 0) r[128 + (c >> 2)] = (uint8_t)((q >> 4) | ((q1 >> 4) << 2) | ((q2 >> 4) << 4) | ((q3 >> 4) << 6));
    if (lane == 0) sc[c >> 5] = sh;
}

// Channels 8 j .. 8 j + 7 of cache row `row`, as floats.
__device__ __forceinline__ void kv_load8(const void* cache, int fmt, size_t row, int j, float (&o)[8]) {
    const uint8_t* r = reinterpret_cast<const uint8_t*>(cache) + row * kv_row(fmt);
    if (fmt == KV_F16) {
        const uint4 u = *reinterpret_cast<const uint4*>(r + 16 * j);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) o[2 * i] = kv_h2f((uint16_t)w[i]), o[2 * i + 1] = kv_h2f((uint16_t)(w[i] >> 16));
        return;
    }
    const float s = kv_h2f(reinterpret_cast<const uint16_t*>(r + kv_sc(fmt))[j >> 2]);
    if (fmt == KV_Q8) {
        const uint2 u = *reinterpret_cast<const uint2*>(r + 8 * j);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[i] = (float)(int8_t)(u.x >> (8 * i)) * s;
            o[4 + i] = (float)(int8_t)(u.y >> (8 * i)) * s;
        }
        return;
    }
    const uint32_t lo = *reinterpret_cast<const uint32_t*>(r + 4 * j);
    if (fmt == KV_Q6) {
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(r + 128 + 2 * j);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (float)((int)(((lo >> (4 * i)) & 15) | (((hi >> (2 * i)) & 3) << 4)) - 32) * s;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (float)((int)((lo >> (4 * i)) & 15) - 8) * s;
    }
}
