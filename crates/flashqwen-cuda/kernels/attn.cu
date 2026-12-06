// Attention of one token split over the cells (flash decoding): fq_attn_split_G then fq_attn_combine. Head size 256,
// G query heads per KV head (read once for all G).
#include "common.cuh"

// Grid (n_kv, NS), 256 threads. Block (kvh, sp) takes the sp-th of NS equal chunks of the cells (0..T-1, or with
// `cells` set the *n_cells listed there); warp w every 8th cell of it, lane the dims 8 lane .. 8 lane + 7. Online
// softmax per warp, merged over the warps: per query head g, part[(kvh NS + sp) G + g][256] = sum p v and
// ml[..] = (max score, sum p) relative to that max (-inf, 0 for an empty chunk).
template <int G>
__device__ __forceinline__ void attn_split(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
                                           const int* __restrict__ cells, const int* __restrict__ n_cells, float* __restrict__ part,
                                           float* __restrict__ ml, int T, int n_kv, float scale) {
    constexpr int HD = 256;
    const int kvh = blockIdx.x, sp = blockIdx.y, NS = gridDim.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (cells) T = *n_cells;
    const int chunk = (T + NS - 1) / NS, t0 = sp * chunk, t1 = min(T, t0 + chunk);
    float qr[G][8], acc[G][8], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* qp = reinterpret_cast<const float4*>(q + (size_t)(kvh * G + g) * HD + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qr[g][0] = a.x, qr[g][1] = a.y, qr[g][2] = a.z, qr[g][3] = a.w, qr[g][4] = b.x, qr[g][5] = b.y, qr[g][6] = b.z, qr[g][7] = b.w;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }
    for (int t = t0 + w; t < t1; t += 8) {
        const size_t c = ((size_t)(cells ? cells[t] : t) * n_kv + kvh) * HD + lane * 8;
        const float4 k0 = *reinterpret_cast<const float4*>(kc + c), k1 = *reinterpret_cast<const float4*>(kc + c + 4);
        const float4 v0 = *reinterpret_cast<const float4*>(vc + c), v1 = *reinterpret_cast<const float4*>(vc + c + 4);
        const float k[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float d[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            d[g] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d[g] += qr[g][j] * k[j];
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float s = warp_sum(d[g]) * scale;  // every lane gets the sum
            const float mn = fmaxf(m[g], s), corr = expf(m[g] - mn), p = expf(s - mn);
            l[g] = l[g] * corr + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * corr + p * v[j];
            m[g] = mn;
        }
    }
    __shared__ float sm[8][G], sl[8][G], buf[8][HD];
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) sm[w][g] = m[g], sl[w][g] = l[g];
    }
    __syncthreads();
    const int i = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -INFINITY;
        for (int u = 0; u < 8; ++u) M = fmaxf(M, sm[u][g]);
        const float f = m[g] == -INFINITY ? 0.0f : expf(m[g] - M);
#pragma unroll
        for (int j = 0; j < 8; ++j) buf[w][lane * 8 + j] = acc[g][j] * f;
        __syncthreads();
        float s = 0.0f, L = 0.0f;
        for (int u = 0; u < 8; ++u) {
            s += buf[u][i];
            if (sm[u][g] != -INFINITY) L += sl[u][g] * expf(sm[u][g] - M);
        }
        const size_t o = (size_t)(kvh * NS + sp) * G + g;
        part[o * HD + i] = s;
        if (i == 0) ml[2 * o] = M, ml[2 * o + 1] = L;
        __syncthreads();
    }
}

#define FQ_ATTN_SPLIT(G)                                                                                               \
    FQ_EXTERN void __launch_bounds__(256)                                                                              \
        fq_attn_split_##G(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,      \
                          const int* __restrict__ cells, const int* __restrict__ n_cells, float* __restrict__ part,     \
                          float* __restrict__ ml, int T, int n_kv, float scale) {                                      \
        attn_split<G>(q, kc, vc, cells, n_cells, part, ml, T, n_kv, scale);                                            \
    }
FQ_ATTN_SPLIT(1)
FQ_ATTN_SPLIT(2)
FQ_ATTN_SPLIT(4)
FQ_ATTN_SPLIT(8)

// Grid n_head, hd threads: merges the NS partials of head h, out[h] = attention * sigmoid(gate[h]) (gate from qg).
FQ_EXTERN void fq_attn_combine(const float* __restrict__ part, const float* __restrict__ ml, const float* __restrict__ qg, float* __restrict__ out,
                               int n_head, int n_kv, int NS, int hd) {
    const int h = blockIdx.x, G = n_head / n_kv, kvh = h / G, g = h % G, i = threadIdx.x;
    float M = -INFINITY;
    for (int sp = 0; sp < NS; ++sp) M = fmaxf(M, ml[2 * ((size_t)(kvh * NS + sp) * G + g)]);
    float L = 0.0f, a = 0.0f;
    for (int sp = 0; sp < NS; ++sp) {
        const size_t o = (size_t)(kvh * NS + sp) * G + g;
        const float ms = ml[2 * o];
        if (ms == -INFINITY) continue;
        const float f = expf(ms - M);
        L += ml[2 * o + 1] * f;
        a += part[o * hd + i] * f;
    }
    const float gt = qg[(size_t)h * 2 * hd + hd + i];
    out[h * hd + i] = a / L / (1.0f + expf(-gt));
}
