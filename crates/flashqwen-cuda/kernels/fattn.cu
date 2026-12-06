// Prefill attention on the tensor cores for chunks whose tokens all attend to their whole causal prefix (cells
// 0..position, the cell lists of fq_qsa_select below its top-k): fq_attn_pf_G then fq_attn_pf_combine. Head size
// 256, G query heads per KV head. Needs sm_80 (f16 m16n8k16 MMA, ldmatrix, cvt.f16x2); the host takes the per-token
// path (fq_attn_split_G) before that.
#include "common.cuh"
#include "kv.cuh"

namespace fa {
constexpr int HD = 256;  // head size
constexpr int R = 64;    // query rows per block: 64 / G tokens x the G heads of one KV head
constexpr int BC = 16;   // cells per KV tile

// [rows][256] f16 tiles without padding: 16-byte chunk c of row r stored at chunk c ^ (r & 7), so the 8 row
// addresses of an ldmatrix (same logical chunk) fall in 8 different bank groups.
__device__ __forceinline__ int sw(int row, int col) { return row * HD + ((((col >> 3) ^ (row & 7))) << 3) + (col & 7); }

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    uint32_t r;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#else
    r = 0;
#endif
    return r;
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const uint16_t* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const uint16_t* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// 4 f32 values to 4 f16 at a swizzled tile position (col % 4 == 0)
__device__ __forceinline__ void st4(uint16_t* tile, int row, int col, float4 v, float s) {
    uint2 u;
    u.x = pack(v.x * s, v.y * s);
    u.y = pack(v.z * s, v.w * s);
    *reinterpret_cast<uint2*>(tile + sw(row, col)) = u;
}
// channels col .. col + 7 of a cache row into a swizzled f16 tile
__device__ __forceinline__ void st8(uint16_t* tile, int r, int col, const void* cache, int fmt, size_t row) {
    uint4 u;
    if (fmt == KV_F16) {
        u = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(cache) + row * 512 + 2 * col);
    } else {
        float o[8];
        kv_load8(cache, fmt, row, col >> 3, o);
        u = make_uint4(pack(o[0], o[1]), pack(o[2], o[3]), pack(o[4], o[5]), pack(o[6], o[7]));
    }
    *reinterpret_cast<uint4*>(tile + sw(r, col)) = u;
}
}  // namespace fa

// Grid (token tiles of 64 / G, n_kv, cell chunks), 128 threads (warp w: query rows 16 w .. 16 w + 15). Tokens
// x < T at positions *posp + x; q [T][n_kv G][256] (f32, roped), kc / vc [cell][n_kv][256] (f32, cells up to the
// chunk's last position written). Block (tile, kvh, sp) takes cells sp CH .. sp CH + CH - 1 up to the tile's last
// position: per row (token x, head h) part[((x n_head + h) NS + sp)][256] = sum p v and ml[..] = (max score, sum p)
// with scores in log2 units (q pre-scaled by scale log2 e). Rows whose position is before the chunk keep (-inf, 0).
template <int G>
__device__ __forceinline__ void attn_pf(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf,
                                        const int* __restrict__ posp, float* __restrict__ part, float* __restrict__ ml, int T, int n_kv,
                                        int NS, int CH, float scale) {
    using namespace fa;
    constexpr int TQ = R / G;
    __shared__ __align__(16) uint16_t sQ[R * HD], sK[BC * HD], sV[BC * HD];
    const int kvh = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int pos0 = *posp, t0 = blockIdx.x * TQ, n_head = n_kv * G;
    const int pmax = pos0 + min(t0 + TQ, T) - 1;
    const int c0 = sp * CH;
    if (c0 > pmax) return;
    const int c1 = min(c0 + CH, pmax + 1);

    const float qs = scale * 1.4426950408889634f;
    for (int i = tid; i < R * HD / 4; i += 128) {
        const int r = i / (HD / 4), col = (i % (HD / 4)) * 4;
        const int x = min(t0 + r / G, T - 1), h = kvh * G + r % G;
        st4(sQ, r, col, *reinterpret_cast<const float4*>(q + ((size_t)x * n_head + h) * HD + col), qs);
    }
    // this thread's rows: 16 warp + g (a) and + 8 (b)
    const int ra = 16 * warp + g, rb = ra + 8;
    const int pa = pos0 + min(t0 + ra / G, T - 1), pb = pos0 + min(t0 + rb / G, T - 1);
    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;  // l: this thread's columns only, summed at the end

    for (int cb = c0; cb < c1; cb += BC) {
        __syncthreads();
        // the KV tile: 16 cells x 32 chunks of 8 channels of K and of V, 4 + 4 per thread; cells past the last
        // position repeat it. f16 caches copy straight in.
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + 128 * u, r = i >> 5, col = (i & 31) * 8;
            const size_t row = (size_t)min(cb + r, pmax) * n_kv + kvh;
            st8(sK, r, col, kc, kf, row);
            st8(sV, r, col, vc, vf, row);
        }
        __syncthreads();
        // S = Q K^T: 16 rows x 16 cells (two n-tiles) per warp
        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            uint32_t a[4], b[4];
            ldsm4(a, sQ + sw(16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)));
            ldsm4(b, sK + sw((lane & 7) + 8 * (lane >> 4), 16 * kk + 8 * ((lane >> 3) & 1)));
            mma(s[0], a, b[0], b[1]);
            mma(s[1], a, b[2], b[3]);
        }
        // causal mask, online softmax (log2 units); the row max over the quad sharing the row
        float xa = -INFINITY, xb = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = cb + 8 * j + 2 * t4 + e;
                if (c > pa) s[j][e] = -INFINITY;
                if (c > pb) s[j][2 + e] = -INFINITY;
                xa = fmaxf(xa, s[j][e]);
                xb = fmaxf(xb, s[j][2 + e]);
            }
        }
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 1));
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 2));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 1));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 2));
        const float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
        // a row with no cell yet keeps max -inf: offsets 0 there (its p are all exp2(-inf) = 0)
        const float ba = na == -INFINITY ? 0.0f : na, bb = nb == -INFINITY ? 0.0f : nb;
        const float fa_ = exp2f(ma - ba), fb = exp2f(mb - bb);
        ma = na, mb = nb;
        float p[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            p[j][0] = exp2f(s[j][0] - ba), p[j][1] = exp2f(s[j][1] - ba);
            p[j][2] = exp2f(s[j][2] - bb), p[j][3] = exp2f(s[j][3] - bb);
        }
        la = la * fa_ + (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
        lb = lb * fb + (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
#pragma unroll
        for (int n = 0; n < 32; ++n) o[n][0] *= fa_, o[n][1] *= fa_, o[n][2] *= fb, o[n][3] *= fb;
        // O += P V: P (16 rows x 16 cells) as the A fragment straight from the S layout
        const uint32_t pa4[4] = {pack(p[0][0], p[0][1]), pack(p[0][2], p[0][3]), pack(p[1][0], p[1][1]), pack(p[1][2], p[1][3])};
#pragma unroll
        for (int n2 = 0; n2 < HD / 16; ++n2) {
            uint32_t b[4];
            ldsm4t(b, sV + sw((lane & 7) + 8 * ((lane >> 3) & 1), 16 * n2 + 8 * (lane >> 4)));
            mma(o[2 * n2], pa4, b[0], b[1]);
            mma(o[2 * n2 + 1], pa4, b[2], b[3]);
        }
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const int r = hf ? rb : ra, x = t0 + r / G;
        if (x >= T) continue;
        const size_t idx = ((size_t)x * n_head + kvh * G + r % G) * NS + sp;
        float* po = part + idx * HD + 2 * t4;
#pragma unroll
        for (int n = 0; n < 32; ++n) *reinterpret_cast<float2*>(po + 8 * n) = make_float2(o[n][2 * hf], o[n][2 * hf + 1]);
        if (t4 == 0) ml[2 * idx] = hf ? mb : ma, ml[2 * idx + 1] = hf ? lb : la;
    }
}

#define FQ_ATTN_PF(G)                                                                                                       \
    FQ_EXTERN void __launch_bounds__(128, 2)                                                                                \
        fq_attn_pf_##G(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf, \
                       const int* __restrict__ posp, float* __restrict__ part, float* __restrict__ ml, int T, int n_kv, int NS, \
                       int CH, float scale) {                                                                               \
        attn_pf<G>(q, kc, vc, kf, vf, posp, part, ml, T, n_kv, NS, CH, scale);                                             \
    }
FQ_ATTN_PF(1)
FQ_ATTN_PF(2)
FQ_ATTN_PF(4)
FQ_ATTN_PF(8)

// Grid (n_head, T), hd threads: token z (position *posp + z) merges its chunks 0 .. position / CH of fq_attn_pf,
// out[z][h] = attention * sigmoid(gate) (gate from qg [T][n_head][2 hd], second half).
FQ_EXTERN void fq_attn_pf_combine(const float* __restrict__ part, const float* __restrict__ ml, const float* __restrict__ qg, float* __restrict__ out,
                                  const int* __restrict__ posp, int n_head, int NS, int CH, int hd) {
    const int h = blockIdx.x, z = blockIdx.y, i = threadIdx.x;
    const int nc = (*posp + z) / CH + 1;
    const size_t o0 = ((size_t)z * n_head + h) * NS;
    float M = -INFINITY;
    for (int sp = 0; sp < nc; ++sp) M = fmaxf(M, ml[2 * (o0 + sp)]);
    float a = 0.0f, L = 0.0f;
    for (int sp = 0; sp < nc; ++sp) {
        const float w = exp2f(ml[2 * (o0 + sp)] - M);
        L += w * ml[2 * (o0 + sp) + 1];
        a += w * part[(o0 + sp) * hd + i];
    }
    const float gt = qg[((size_t)z * n_head + h) * 2 * hd + hd + i];
    out[((size_t)z * n_head + h) * hd + i] = a / L / (1.0f + expf(-gt));
}
