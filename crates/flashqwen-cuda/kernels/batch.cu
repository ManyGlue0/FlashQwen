// Batched prefill: the per-token kernels of forward.cu over T tokens at once (row t of every activation buffer is
// token t), and the sequential parts (causal convs, the DeltaNet recurrence) as scans over the tokens. Numerics
// follow the one-token kernels.
#include "route.cuh"
#include "kv.cuh"

__device__ __forceinline__ float b_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float b_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- hyper-connections: h [T][HC][D], x / y [T][D] ------------------------------------------------------------

// h[t][s][i] = x[t][i]
FQ_EXTERN void fq_hc_init_b(const float* __restrict__ x, float* __restrict__ h, int D, int HC, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = x[(i / (HC * D)) * D + i % D];
}

// h[t][s][i] += y[t][i] * 2 sigmoid(inject[t][s])
FQ_EXTERN void fq_hc_post_b(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject, int D, int HC, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += y[(i / (HC * D)) * D + i % D] * 2.0f * b_sigm(inject[i / D]);
}

// Grouped RMS norm over groups of D values (grid = groups); group b takes weight row b % wg (w [wg][D]).
FQ_EXTERN void fq_rms_b(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int D, int wg, float eps) {
    x += (size_t)blockIdx.x * D;
    y += (size_t)blockIdx.x * D;
    w += (size_t)(blockIdx.x % wg) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

// li [T][NR] (NR = R, or R + HC with inject rows): lo[t] = silu(li[t][:R] / HC), inject[t] = li[t][R:] / HC
FQ_EXTERN void fq_hc_lo_b(const float* __restrict__ li, float* __restrict__ lo, float* __restrict__ inject, int R, int HC, int NR, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / NR, k = i % NR;
    const float inv = 1.0f / (float)HC;
    if (k < R) lo[t * R + k] = b_silu(li[i] * inv);
    else if (inject) inject[t * HC + k - R] = li[i] * inv;
}

// x[t][i] = mean_s xn[t][s][i] * sigmoid(gate[t][s][i])
FQ_EXTERN void fq_hc_pre_b(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ x, int D, int HC, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / D, j = i % D;
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) {
        const size_t o = ((size_t)t * HC + s) * D + j;
        acc += xn[o] * b_sigm(gate[o]);
    }
    x[i] = acc / (float)HC;
}

// Fused mix front (grid T, 256 threads, one block per token; HC <= 8 streams of D <= 2048 values, D % 256 == 0):
// first the pending combine h[s] += y * 2 sigmoid(inject[s]) with y the block output (y set), or the unsummed MoE
// output (ed set: y = sum_e wts[e] ed[e] + sigmoid(logits[n_expert]) sd, as fq_moe_sum_b), h written back; then
// per stream 1 / rms (to inv[t][s]) and xn = h inv nw quantized to q8_1 (xq / xd [T][HC D]).
FQ_EXTERN void __launch_bounds__(256) fq_hc_norm_b(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                   const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                   const float* __restrict__ logits, int ld, int n_expert, int n_used, const float* __restrict__ nw,
                                                   int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ inv, int D, int HC, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x, E = D / 256;
    float* ht = h + (size_t)t * HC * D;
    float v[8][8];  // [stream][element k: j = tid + 256 k]
    float g[8];
    const bool pend = y || ed;
#pragma unroll
    for (int s = 0; s < 8; ++s) g[s] = pend && s < HC ? 2.0f * b_sigm(inject[t * HC + s]) : 0.0f;
    const float sg = ed ? b_sigm(logits[(size_t)t * ld + n_expert]) : 0.0f;
    float ss[8];
    // constant trip counts with guards: v, g and ss stay in registers
#pragma unroll
    for (int s = 0; s < 8; ++s) ss[s] = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= E) break;
        const int j = tid + 256 * k;
        float yj = 0.0f;
        if (ed) {
            for (int e = 0; e < n_used; ++e) yj += wts[t * n_used + e] * ed[((size_t)t * n_used + e) * D + j];
            yj += sg * sd[(size_t)t * D + j];
        } else if (y) {
            yj = y[(size_t)t * D + j];
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s >= HC) break;
            float x = ht[s * D + j];
            if (pend) {
                x += yj * g[s];
                ht[s * D + j] = x;
            }
            v[s][k] = x;
            ss[s] += x * x;
        }
    }
    __shared__ float red[8][8], is[8];
    const int w = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s >= HC) break;
        const float r = warp_sum(ss[s]);
        if (lane == 0) red[s][w] = r;
    }
    __syncthreads();
    if (tid < HC) {
        float r = 0.0f;
        for (int u = 0; u < 8; ++u) r += red[tid][u];
        is[tid] = 1.0f / sqrtf(r / D + eps);
        inv[t * HC + tid] = is[tid];
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s >= HC) break;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= E) break;
            const int j = tid + 256 * k;
            const float x = v[s][k] * is[s] * nw[s * D + j];
            const float amax = warp_max(fabsf(x));
            const float d = amax / 127.0f;
            const size_t i = ((size_t)t * HC + s) * D + j;
            xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
            if (lane == 0) xd[i >> 5] = d;
        }
    }
}

// fq_hc_norm_b for a few tokens, over more blocks: grid (D / 256, T), 256 threads (HC <= 8). Part 1: the pending
// combine (as fq_hc_norm_b; h written back) and per stream the column slab's sum of squares to ssp[t][s][slab].
FQ_EXTERN void __launch_bounds__(256) fq_hc_norm_s1(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                    const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                    const float* __restrict__ logits, int ld, int n_expert, int n_used, float* __restrict__ ssp, int D,
                                                    int HC) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, nb = gridDim.x;
    float* ht = h + (size_t)t * HC * D;
    const bool pend = y || ed;
    float yj = 0.0f;
    if (ed) {
        const float sg = b_sigm(logits[(size_t)t * ld + n_expert]);
        for (int e = 0; e < n_used; ++e) yj += wts[t * n_used + e] * ed[((size_t)t * n_used + e) * D + j];
        yj += sg * sd[(size_t)t * D + j];
    } else if (y) {
        yj = y[(size_t)t * D + j];
    }
    for (int s = 0; s < HC; ++s) {
        float x = ht[s * D + j];
        if (pend) {
            x += yj * 2.0f * b_sigm(inject[t * HC + s]);
            ht[s * D + j] = x;
        }
        const float ss = block_sum(x * x);
        if (threadIdx.x == 0) ssp[((size_t)t * HC + s) * nb + blockIdx.x] = ss;
    }
}

// Part 2: per stream 1 / rms from the slabs' sums (to inv[t][s]) and xn = h inv nw quantized to q8_1 (xq / xd
// [T][HC D]). Grid (D / 256, T), 256 threads.
FQ_EXTERN void __launch_bounds__(256) fq_hc_norm_s2(const float* __restrict__ h, const float* __restrict__ ssp, const float* __restrict__ nw,
                                                    int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ inv, int D, int HC, float eps) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, nb = gridDim.x;
    for (int s = 0; s < HC; ++s) {
        float r = 0.0f;
        for (int k = 0; k < nb; ++k) r += ssp[((size_t)t * HC + s) * nb + k];
        const float is = 1.0f / sqrtf(r / D + eps);
        if (blockIdx.x == 0 && threadIdx.x == 0) inv[t * HC + s] = is;
        const size_t i = ((size_t)t * HC + s) * D + j;
        const float x = h[i] * is * nw[s * D + j];
        const float amax = warp_max(fabsf(x));
        const float d = amax / 127.0f;
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
}

// lo = silu(li[:R] / HC) quantized to q8_1 (xq / xd [T][R]), inject = li[R:] / HC: grid T, R threads (R % 32 == 0,
// R >= HC); li rows NR apart.
FQ_EXTERN void fq_hc_lo_q_b(const float* __restrict__ li, int NR, int R, int HC, int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ inject) {
    const int t = blockIdx.x, k = threadIdx.x;
    const float inv = 1.0f / (float)HC;
    const float v = b_silu(li[(size_t)t * NR + k] * inv);
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const size_t i = (size_t)t * R + k;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((k & 31) == 0) xd[i >> 5] = d;
    if (inject && k < HC) inject[t * HC + k] = li[(size_t)t * NR + R + k] * inv;
}

// x[t][j] = mean_s xn[t][s][j] sigmoid(gate[t][s][j]) with xn = h inv nw rebuilt from the norm, in f32 and quantized
// to q8_1 (xq / xd [T][D]): grid (D / 256, T), 256 threads.
FQ_EXTERN void fq_hc_pre_q_b(const float* __restrict__ h, const float* __restrict__ inv, const float* __restrict__ nw, const float* __restrict__ gate,
                             float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int D, int HC) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) {
        const size_t o = ((size_t)t * HC + s) * D + j;
        acc += h[o] * inv[t * HC + s] * nw[s * D + j] * b_sigm(gate[o]);
    }
    const float v = acc / (float)HC;
    const size_t i = (size_t)t * D + j;
    x[i] = v;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
}

// ---- causal conv over the tokens ------------------------------------------------------------------------------

// fq_conv (forward.cu) over T tokens: in[t][c] (rows ld_in apart), out[t][c] (rows ld_out apart); the state (the
// last (K-1) dil inputs, oldest first, [hist][C]) supplies the inputs before token 0. Grid (C / 256, T): a thread
// per (channel, token); fq_conv_state then moves the state on.
FQ_EXTERN void fq_conv_b(const float* __restrict__ in, int ld_in, const float* __restrict__ state, const float* __restrict__ w, float* __restrict__ out,
                         int ld_out, int C, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    float acc = w[c * K + K - 1] * in[(size_t)t * ld_in + c];
    for (int k = 0; k < K - 1; ++k) {
        const int src = t - (K - 1 - k) * dil;
        acc += w[c * K + k] * (src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(hist + src) * C + c]);
    }
    out[(size_t)t * ld_out + c] = b_silu(acc);
}

// The conv state after T tokens: the last hist inputs (thread per channel).
FQ_EXTERN void fq_conv_state(const float* __restrict__ in, int ld_in, float* __restrict__ state, int C, int K, int dil, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    // input T - hist + j: from the batch, or from the old state (index T + j > j, not yet overwritten)
    for (int j = 0; j < hist; ++j) {
        const int src = T - hist + j;
        state[(size_t)j * C + c] = src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(T + j) * C + c];
    }
}

// For a speculative rollback, before fq_conv_state: the state after each of the first ns tokens, slots [ns][hist][C].
FQ_EXTERN void fq_conv_slots(const float* __restrict__ in, int ld_in, const float* __restrict__ state, float* __restrict__ slots, int C, int K, int dil,
                             int ns) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    for (int t = 0; t < ns; ++t)
        for (int j = 0; j < hist; ++j) {
            const int src = t + 1 - hist + j;
            slots[((size_t)t * hist + j) * C + c] = src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(hist + src) * C + c];
        }
}

// The same in one thread per channel, token after token (reference for fq_conv_b + fq_conv_state).
FQ_EXTERN void fq_conv_seq(const float* __restrict__ in, int ld_in, float* __restrict__ state, const float* __restrict__ w, float* __restrict__ out,
                           int ld_out, int C, int K, int dil, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    float wk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) wk[k] = k < K ? w[c * K + k] : 0.0f;
    for (int t = 0; t < T; ++t) {
        float acc = wk[K - 1] * in[(size_t)t * ld_in + c];
        for (int k = 0; k < K - 1; ++k) {
            const int src = t - (K - 1 - k) * dil;
            const float x = src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(hist + src) * C + c];
            acc += wk[k] * x;
        }
        out[(size_t)t * ld_out + c] = b_silu(acc);
    }
    // new state j = input T - hist + j: from the batch, or from the old state (index T + j > j, not yet overwritten)
    for (int j = 0; j < hist; ++j) {
        const int src = T - hist + j;
        state[(size_t)j * C + c] = src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(T + j) * C + c];
    }
}

// ---- Gated DeltaNet -------------------------------------------------------------------------------------------

// l2 norm of every q and k head of the conv output conv [T][ld] = [q (nk heads) | k (nk) | v]: x / sqrt(sum x^2 +
// eps), q also times 1/sqrt(128) (as fq_deltanet). Grid (2 nk, T), 128 threads; in place.
FQ_EXTERN void __launch_bounds__(128) fq_l2norm_qk_b(float* __restrict__ conv, int ld, int nk, float eps) {
    float* p = conv + (size_t)blockIdx.y * ld + blockIdx.x * 128;
    const float v = p[threadIdx.x];
    const float ss = block_sum(v * v);
    p[threadIdx.x] = v / sqrtf(ss + eps) * ((int)blockIdx.x < nk ? rsqrtf(128.0f) : 1.0f);
}

// The recurrence of fq_deltanet over T tokens (q, k already normalized by fq_l2norm_qk_b): grid (nv, 4), 128
// threads, the block's 128 x 32 slice of the state in registers throughout. conv [T][ldc], ba [T][ldba] =
// [beta (nv) | alpha (nv)], o [T][nv 128]. Two barriers per token: q / k of the next token are staged in the other
// half of the double buffers before the first.
__device__ __forceinline__ void deltanet_run(const float* __restrict__ conv, int ldc, const float* __restrict__ ba, int ldba,
                                             const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ S,
                                             float* __restrict__ o, int nk, int nv, int T, float* __restrict__ slots, int ns) {
    constexpr int DH = 128;
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x, lane = t & 31, w = t >> 5, j = 32 * blockIdx.y + lane;
    __shared__ float qs[2][DH], ks[2][DH], red[2][4][32], red2[2][4][32];
    float* Sh = S + (size_t)h * DH * DH + (size_t)(32 * w) * DH + j;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = Sh[i * DH];
    const float A = ssm_a[h], db = dt_bias[h];
    qs[0][t] = conv[kh * DH + t];
    ks[0][t] = conv[(nk + kh) * DH + t];
    __syncthreads();
    for (int tk = 0; tk < T; ++tk) {
        const int b = tk & 1;
        const float* ct = conv + (size_t)tk * ldc;
        const float v = ct[2 * nk * DH + h * DH + j];
        const float beta = b_sigm(ba[(size_t)tk * ldba + h]);
        const float a = ba[(size_t)tk * ldba + nv + h] + db;
        const float sp = a > 20.0f ? a : log1pf(expf(a));
        const float decay = expf(sp * A);
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) kv += s[i] * ks[b][32 * w + i];
        red[b][w][lane] = kv;
        if (tk + 1 < T) {
            qs[b ^ 1][t] = ct[ldc + kh * DH + t];
            ks[b ^ 1][t] = ct[ldc + (nk + kh) * DH + t];
        }
        __syncthreads();
        kv = red[b][0][lane] + red[b][1][lane] + red[b][2][lane] + red[b][3][lane];
        const float delta = (v - decay * kv) * beta;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            s[i] = s[i] * decay + ks[b][32 * w + i] * delta;
            acc += s[i] * qs[b][32 * w + i];
        }
        red2[b][w][lane] = acc;
        __syncthreads();
        if (w == 0) o[(size_t)tk * nv * DH + h * DH + j] = red2[b][0][lane] + red2[b][1][lane] + red2[b][2][lane] + red2[b][3][lane];
        if (tk < ns) {
            // the state after this token, for a speculative rollback (slots [ns][nv][128][128])
            float* St = slots + (size_t)tk * nv * DH * DH + (Sh - S);
#pragma unroll
            for (int i = 0; i < 32; ++i) St[i * DH] = s[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) Sh[i * DH] = s[i];
}

FQ_EXTERN void __launch_bounds__(128) fq_deltanet_seq(const float* __restrict__ conv, int ldc, const float* __restrict__ ba, int ldba,
                                                      const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ S,
                                                      float* __restrict__ o, int nk, int nv, int T, float* __restrict__ slots, int ns) {
    deltanet_run(conv, ldc, ba, ldba, dt_bias, ssm_a, S, o, nk, nv, T, slots, ns);
}

// fq_dn_out_q8 over T tokens: grid (nv, T), 128 threads. o [T][nv 128], z rows ldz apart; q8_1 out [T][nv 128].
FQ_EXTERN void __launch_bounds__(128) fq_dn_out_q8_b(const float* __restrict__ o, const float* __restrict__ z, int ldz, const float* __restrict__ norm_w,
                                                     int8_t* __restrict__ xq, float* __restrict__ xd, float eps) {
    constexpr int DH = 128;
    const size_t i = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * DH + threadIdx.x;
    const float v = o[i];
    const float so = block_sum(v * v);
    const float r = v / sqrtf(so / DH + eps) * norm_w[threadIdx.x] * b_sigm(z[(size_t)blockIdx.y * ldz + blockIdx.x * DH + threadIdx.x]);
    const float amax = warp_max(fabsf(r));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(r / d);
    if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
}

// ---- attention ------------------------------------------------------------------------------------------------

// rope_at of forward.cu
__device__ __forceinline__ float b_rope_at(const float* t, int i, int cell, int n_rot, const float* __restrict__ freq) {
    if (i >= n_rot) return t[i];
    const int half = n_rot / 2, p = i % half;
    const float theta = (float)mrope_pos(freq, n_rot, cell, p) * freq[p];
    const double td = (double)theta;
    const float r = (float)(td - 6.283185307179586 * rint(td * 0.15915494309189535));
    float sn, cs;
    __sincosf(r, &sn, &cs);
    return i < half ? t[i] * cs - t[i + half] * sn : t[i - half] * sn + t[i] * cs;
}

// fq_attn_prep over T tokens: grid (n_head + n_kv, T), hd threads; token y at position *posp + y. qg [T][n_head 2
// hd], kin / vin [T][n_kv hd], qo [T][n_head hd].
// (token y: rotated at position pos, stored at cell `cell`)
__device__ __forceinline__ void attn_prep_row(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin,
                                              const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc,
                                              void* __restrict__ vc, int kf, int vf, int y, int pos, int cell, int n_head, int n_kv, int hd, int n_rot,
                                              const float* __restrict__ freq, float eps) {
    extern __shared__ float tb[];
    const int b = blockIdx.x, i = threadIdx.x;
    const bool isq = b < n_head;
    const int kvh = b - n_head;
    const float x = isq ? qg[((size_t)y * n_head + b) * 2 * hd + i] : kin[((size_t)y * n_kv + kvh) * hd + i];
    const float ss = block_sum(x * x);
    tb[i] = x / sqrtf(ss / hd + eps) * (isq ? qn[i] : kn[i]);
    __syncthreads();
    const float r = b_rope_at(tb, i, pos, n_rot, freq);
    if (isq) {
        qo[((size_t)y * n_head + b) * hd + i] = r;
    } else {
        const size_t row = (size_t)cell * n_kv + kvh;
        kv_store(kc, kf, row, i, r);
        kv_store(vc, vf, row, i, vin[((size_t)y * n_kv + kvh) * hd + i]);
    }
}

FQ_EXTERN void fq_attn_prep_b(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ qn,
                              const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc, void* __restrict__ vc, int kf, int vf,
                              const int* __restrict__ posp, int n_head, int n_kv, int hd, int n_rot, const float* __restrict__ freq, float eps, int wrap) {
    const int pos = *posp + blockIdx.y;
    attn_prep_row(qg, kin, vin, qn, kn, qo, kc, vc, kf, vf, blockIdx.y, pos, ring_cell(pos, wrap), n_head, n_kv, hd, n_rot, freq, eps);
}

// fq_norm_rope over T tokens: grid (heads, T), hd threads; x / y [T][heads][hd]
FQ_EXTERN void fq_norm_rope_b(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int hd, const int* __restrict__ posp, int n_rot,
                              const float* __restrict__ freq, float eps) {
    extern __shared__ float tb[];
    const int i = threadIdx.x, pos = *posp + blockIdx.y;
    const size_t o = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * hd;
    const float v = x[o + i];
    const float ss = block_sum(v * v);
    tb[i] = v / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    y[o + i] = b_rope_at(tb, i, pos, n_rot, freq);
}

// Every block the T tokens' raw indexer keys kr [T][hd] complete, pooled as fq_idx_store_pool does it (keys of the
// block from before the chunk come from the ring kraw [bs][hd], slot = position % bs): grid T / bs + 1, block i the
// i-th block completed in the batch (if any). Then (fq_idx_store_b, grid T, hd threads) the last bs keys go into
// the ring.
FQ_EXTERN void fq_idx_store_b(const float* __restrict__ kr, float* __restrict__ kraw, const int* __restrict__ posp, int T, int bs, int hd) {
    const int y = blockIdx.x;
    if (y < T - bs) return;
    kraw[(size_t)((*posp + y) % bs) * hd + threadIdx.x] = kr[(size_t)y * hd + threadIdx.x];
}

// For a speculative rollback, before fq_idx_store_b: the ring after each of the first ns tokens, slots [ns][bs][hd].
// Grid (ns, bs), hd threads.
FQ_EXTERN void fq_ring_slots(const float* __restrict__ kr, const float* __restrict__ kraw, float* __restrict__ slots, const int* __restrict__ posp, int bs,
                             int hd) {
    const int t = blockIdx.x, k = blockIdx.y, i = threadIdx.x, p0 = *posp, p = p0 + t;
    const int q = p - ((p - k) % bs + bs) % bs;  // the last position up to p in ring slot k
    slots[((size_t)t * bs + k) * hd + i] = q >= p0 ? kr[(size_t)(q - p0) * hd + i] : kraw[(size_t)k * hd + i];
}

FQ_EXTERN void fq_idx_pool_b(const float* __restrict__ kr, const float* __restrict__ kraw, const float* __restrict__ w, float* __restrict__ kpool,
                             const int* __restrict__ posp, int T, int bs, int hd, int n_rot, const float* __restrict__ freq, float eps, int wrap) {
    extern __shared__ float tb[];
    const int p0 = *posp, i = threadIdx.x;
    const int first = (p0 + bs) / bs - 1, last = (p0 + T) / bs - 1;  // blocks whose last cell is in p0 .. p0 + T - 1
    const int b = first + blockIdx.x;
    if (b > last) return;
    float m = 0.0f;
    for (int j = 0; j < bs; ++j) {
        const int p = b * bs + j;
        m += p >= p0 ? kr[(size_t)(p - p0) * hd + i] : kraw[(size_t)(p % bs) * hd + i];
    }
    m /= (float)bs;
    const float ss = block_sum(m * m);
    tb[i] = m / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    kpool[(size_t)(wrap ? b % (wrap / bs) : b) * hd + i] = b_rope_at(tb, i, b * bs, n_rot, freq);
}

// ---- MoE ------------------------------------------------------------------------------------------------------

// The routing of T tokens: grid T, 32 threads; logits rows ld apart, ids / wts [T][n_used].
FQ_EXTERN void fq_moe_route_b(const float* __restrict__ logits, int ld, int* __restrict__ ids, float* __restrict__ wts, int n_expert, int n_used) {
    const int t = blockIdx.x;
    moe_route_warp(logits + (size_t)t * ld, ids + t * n_used, wts + t * n_used, n_expert, n_used);
}

// y[t][i] = sum_s wts[t][s] ed[t n_used + s][i] + sigmoid(logits[t][n_expert]) sd[t][i]
FQ_EXTERN void fq_moe_sum_b(const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd, const float* __restrict__ logits, int ld,
                            int n_expert, float* __restrict__ y, int D, int n_used, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / D, j = i % D;
    float acc = 0.0f;
    for (int s = 0; s < n_used; ++s) acc += wts[t * n_used + s] * ed[((size_t)t * n_used + s) * D + j];
    y[i] = acc + b_sigm(logits[(size_t)t * ld + n_expert]) * sd[i];
}

// ---- PLE ------------------------------------------------------------------------------------------------------

// gv[t][s][i] = val[t][i] * gate[t][s]
FQ_EXTERN void fq_ple_gv_b(const float* __restrict__ val, const float* __restrict__ gate, float* __restrict__ gv, int D, int HC, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gv[i] = val[(i / (HC * D)) * D + i % D] * gate[i / D];
}
