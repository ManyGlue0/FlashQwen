// Attention of one token split over the cells (flash decoding): fq_attn_split_G then fq_attn_combine. Head size 256,
// G query heads per KV head (read once for all G).
#include "common.cuh"

// Chunks in use for T cells: at least 32 cells each (4 per warp), at most the NS of the grid.
__device__ __forceinline__ int attn_chunks(int T, int NS) { return max(1, min(NS, (T + 15) / 16)); }

// Grid (n_kv, NS, tokens), 256 threads; token z's cells at cells + z cstride (batched prefill; one token: z = 0). Block (kvh, sp) takes the sp-th of attn_chunks equal chunks of the cells (0..T-1,
// or with `cells` set the *n_cells listed there; blocks past the chunks in use exit); warp w every 8th cell of it, lane the dims 8 lane .. 8 lane + 7. Online
// softmax per warp, merged over the warps: per query head g, part[(kvh NS + sp) G + g][256] = sum p v and
// ml[..] = (max score, sum p) relative to that max (-inf, 0 for an empty chunk).
template <int G>
__device__ __forceinline__ void attn_split(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
                                           const int* __restrict__ cells, const int* __restrict__ n_cells, float* __restrict__ part,
                                           float* __restrict__ ml, int T, int n_kv, float scale, int cstride) {
    constexpr int HD = 256;
    const int kvh = blockIdx.x, sp = blockIdx.y, NS = gridDim.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, z = blockIdx.z;
    // batched (grid z = tokens): token z's query, cell list and partials
    q += (size_t)z * n_kv * G * HD;
    part += (size_t)z * n_kv * NS * G * HD;
    ml += (size_t)z * n_kv * NS * G * 2;
    if (cells) {
        cells += (size_t)z * cstride;
        n_cells += z;
        T = *n_cells;
    }
    const int nc = attn_chunks(T, NS);
    if (sp >= nc) return;
    const int chunk = (T + nc - 1) / nc, t0 = sp * chunk, t1 = min(T, t0 + chunk);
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
    // two cells per step (their loads in flight together); t1 - t0 is padded by a masked cell when odd
    for (int t = t0 + w; t < t1; t += 16) {
        const bool two = t + 8 < t1;
        const size_t c = ((size_t)(cells ? cells[t] : t) * n_kv + kvh) * HD + lane * 8;
        const size_t c2 = two ? ((size_t)(cells ? cells[t + 8] : t + 8) * n_kv + kvh) * HD + lane * 8 : c;
        float k[2][8], v[2][8];
        {
            const float4 a = *reinterpret_cast<const float4*>(kc + c), b = *reinterpret_cast<const float4*>(kc + c + 4);
            const float4 e = *reinterpret_cast<const float4*>(kc + c2), f = *reinterpret_cast<const float4*>(kc + c2 + 4);
            const float4 va = *reinterpret_cast<const float4*>(vc + c), vb = *reinterpret_cast<const float4*>(vc + c + 4);
            const float4 ve = *reinterpret_cast<const float4*>(vc + c2), vf = *reinterpret_cast<const float4*>(vc + c2 + 4);
            k[0][0] = a.x, k[0][1] = a.y, k[0][2] = a.z, k[0][3] = a.w, k[0][4] = b.x, k[0][5] = b.y, k[0][6] = b.z, k[0][7] = b.w;
            k[1][0] = e.x, k[1][1] = e.y, k[1][2] = e.z, k[1][3] = e.w, k[1][4] = f.x, k[1][5] = f.y, k[1][6] = f.z, k[1][7] = f.w;
            v[0][0] = va.x, v[0][1] = va.y, v[0][2] = va.z, v[0][3] = va.w, v[0][4] = vb.x, v[0][5] = vb.y, v[0][6] = vb.z, v[0][7] = vb.w;
            v[1][0] = ve.x, v[1][1] = ve.y, v[1][2] = ve.z, v[1][3] = ve.w, v[1][4] = vf.x, v[1][5] = vf.y, v[1][6] = vf.z, v[1][7] = vf.w;
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1 && !two) break;
            float d[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                d[g] = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) d[g] += qr[g][j] * k[u][j];
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float s = warp_sum(d[g]) * scale;  // every lane gets the sum
                const float mn = fmaxf(m[g], s), corr = expf(m[g] - mn), p = expf(s - mn);
                l[g] = l[g] * corr + p;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * corr + p * v[u][j];
                m[g] = mn;
            }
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
                          float* __restrict__ ml, int T, int n_kv, float scale, int cstride) {                                      \
        attn_split<G>(q, kc, vc, cells, n_cells, part, ml, T, n_kv, scale, cstride);                                            \
    }
FQ_ATTN_SPLIT(1)
FQ_ATTN_SPLIT(2)
FQ_ATTN_SPLIT(4)
FQ_ATTN_SPLIT(8)

// Grid (n_head, tokens), hd threads (token y's partials, cells at cells + y cstride, gate and output): merges the partials of head h (the chunks in use for T cells, or *n_cells with `cells`
// set; at most 64), out[h] = attention * sigmoid(gate[h]) (gate from qg).
FQ_EXTERN void fq_attn_combine(const float* __restrict__ part, const float* __restrict__ ml, const float* __restrict__ qg, float* __restrict__ out,
                               int n_head, int n_kv, int NS, int hd, const int* __restrict__ cells, const int* __restrict__ n_cells, int T,
                               int cstride) {
    const int h = blockIdx.x, G = n_head / n_kv, kvh = h / G, g = h % G, i = threadIdx.x, z = blockIdx.y;
    part += (size_t)z * n_head * NS * hd;
    ml += (size_t)z * n_head * NS * 2;
    qg += (size_t)z * 2 * n_head * hd;
    out += (size_t)z * n_head * hd;
    if (cells) cells += (size_t)z * cstride, n_cells += z;
    const int nc = attn_chunks(cells ? *n_cells : T, NS);
    const size_t o0 = (size_t)kvh * NS * G + g;  // partial of chunk sp: o0 + sp G
    // chunk weights exp(max_sp - max) in parallel (thread sp), their sum L
    __shared__ float wsp[64];
    __shared__ float Ls;
    if (i < 32) {
        float ms[2], M = -INFINITY;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int sp = i + 32 * u;
            ms[u] = sp < nc ? ml[2 * (o0 + (size_t)sp * G)] : -INFINITY;
            M = fmaxf(M, ms[u]);
        }
        M = warp_max(M);
        float L = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int sp = i + 32 * u;
            const float f = ms[u] == -INFINITY ? 0.0f : expf(ms[u] - M);
            if (sp < 64) wsp[sp] = f;
            if (sp < nc) L += f * ml[2 * (o0 + (size_t)sp * G) + 1];
        }
        L = warp_sum(L);
        if (i == 0) Ls = L;
    }
    __syncthreads();
    float a = 0.0f;
#pragma unroll 16
    for (int sp = 0; sp < nc; ++sp) a += part[(o0 + (size_t)sp * G) * hd + i] * wsp[sp];
    const float gt = qg[(size_t)h * 2 * hd + hd + i];
    out[h * hd + i] = a / Ls / (1.0f + expf(-gt));
}
