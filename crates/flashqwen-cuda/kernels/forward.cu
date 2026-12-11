// The Qwen4 decode step, one token at a time, all in f32 (docs/MODEL.md). These are the reference kernels the
// first milestone validates against llama.cpp: simple, one launch per op. The fused and batched kernels come later.
#include "route.cuh"
#include "kv.cuh"

__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- hyper-connections ---------------------------------------------------------------------------------------

// h[s][i] = x[i] for every stream s
FQ_EXTERN void fq_hc_init(const float* __restrict__ x, float* __restrict__ h, int D, int HC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D * HC) h[i] = x[i % D];
}

// Grouped RMS norm: grid = groups, y[g][i] = x[g][i] / sqrt(mean_i x[g]^2 + eps) * w[g * w_stride + i]
// (w_stride = D: one weight per group, 0: shared; w may be null). Used for every RMS norm of the model.
FQ_EXTERN void fq_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int D, int w_stride, float eps) {
    x += (size_t)blockIdx.x * D;
    y += (size_t)blockIdx.x * D;
    if (w) w += (size_t)blockIdx.x * w_stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// li = [down . xn | inject . xn] (R + HC values): lo = silu(li[:R] / HC), inject = li[R:] / HC (inject may be null)
FQ_EXTERN void fq_hc_lo(const float* __restrict__ li, float* __restrict__ lo, float* __restrict__ inject, int R, int HC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv = 1.0f / (float)HC;
    if (i < R) {
        lo[i] = siluf(li[i] * inv);
    } else if (i < R + HC && inject) {
        inject[i - R] = li[i] * inv;
    }
}

// x[i] = mean_s xn[s][i] * sigmoid(gate[s][i])
FQ_EXTERN void fq_hc_pre(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ x, int D, int HC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) acc += xn[s * D + i] * sigm(gate[s * D + i]);
    x[i] = acc / (float)HC;
}

// h[s][i] += y[i] * 2 sigmoid(inject[s])
FQ_EXTERN void fq_hc_post(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject, int D, int HC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D * HC) return;
    h[i] += y[i % D] * 2.0f * sigm(inject[i / D]);
}

// ---- causal convolutions -------------------------------------------------------------------------------------

// Depthwise causal conv over C channels with kernel K and dilation dil, then silu:
//   out[c] = silu(sum_k w[c][k] * x[c][t - (K-1-k) dil])
// `in` is this token's input, `state` the last (K-1) dil inputs per channel, oldest first ([hist][C]); it is
// shifted by one token. w is [C][K] (ggml [K, C]).
FQ_EXTERN void fq_conv(const float* __restrict__ in, float* __restrict__ state, const float* __restrict__ w, float* __restrict__ out, int C, int K,
                       int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    const float x = in[c];
    float acc = w[c * K + K - 1] * x;
    for (int k = 0; k < K - 1; ++k) acc += w[c * K + k] * state[(size_t)(hist - (K - 1 - k) * dil) * C + c];
    for (int j = 0; j < hist - 1; ++j) state[(size_t)j * C + c] = state[(size_t)(j + 1) * C + c];
    state[(size_t)(hist - 1) * C + c] = x;
    out[c] = siluf(acc);
}

// ---- Gated DeltaNet ------------------------------------------------------------------------------------------

// Grid (nv V heads, 4 chunks of 32 value channels), 128 threads: lane = value channel j of the chunk, warp w = key
// rows 32 w .. 32 w + 31. conv = silu'd [q (nk heads) | k (nk) | v (nv)], ba = [beta (nv) | alpha (nv)],
// S = state [nv][128 (key i)][128 (value j)]. After the delta rule update, o = S^T q / sqrt(128) -> o[h][j] (the
// gated norm follows in fq_dn_out_q8).
FQ_EXTERN void __launch_bounds__(128) fq_deltanet(const float* __restrict__ conv, const float* __restrict__ ba, const float* __restrict__ dt_bias,
                                                  const float* __restrict__ ssm_a, float* __restrict__ S, float* __restrict__ o, int nk, int nv,
                                                  float eps) {
    constexpr int DH = 128;
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x, lane = t & 31, w = t >> 5, j = 32 * blockIdx.y + lane;
    __shared__ float qs[DH], ks[DH], red[4][32];
    float q = conv[kh * DH + t], k = conv[(nk + kh) * DH + t];
    // l2 norms (x / sqrt(sum x^2 + eps)); q also takes the 1/sqrt(d) attention scale
    const float sq = block_sum(q * q), sk = block_sum(k * k);
    qs[t] = q / sqrtf(sq + eps) * rsqrtf((float)DH);
    ks[t] = k / sqrtf(sk + eps);
    __syncthreads();
    const float v = conv[2 * nk * DH + h * DH + j];
    const float beta = sigm(ba[h]);
    const float a = ba[nv + h] + dt_bias[h];
    const float sp = a > 20.0f ? a : log1pf(expf(a));
    const float decay = expf(sp * ssm_a[h]);
    float* Sh = S + (size_t)h * DH * DH + (size_t)(32 * w) * DH + j;
    float s[32], kv = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        s[i] = Sh[i * DH];
        kv += s[i] * ks[32 * w + i];
    }
    red[w][lane] = kv;
    __syncthreads();
    kv = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    const float delta = (v - decay * kv) * beta;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float sn = s[i] * decay + ks[32 * w + i] * delta;
        Sh[i * DH] = sn;
        acc += sn * qs[32 * w + i];
    }
    __syncthreads();
    red[w][lane] = acc;
    __syncthreads();
    if (w == 0) o[h * DH + j] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
}

// Grid nv, 128 threads: out[h] = rms(o[h]) * norm_w * sigmoid(z[h]) (f32) and quantized to q8_1 (xq, xd) for the
// output projection.
FQ_EXTERN void __launch_bounds__(128) fq_dn_out_q8(const float* __restrict__ o, const float* __restrict__ z, const float* __restrict__ norm_w,
                                                   float* __restrict__ out, int8_t* __restrict__ xq, float* __restrict__ xd, float eps) {
    constexpr int DH = 128;
    const int i = blockIdx.x * DH + threadIdx.x;
    const float v = o[i];
    const float so = block_sum(v * v);
    const float r = v / sqrtf(so / DH + eps) * norm_w[threadIdx.x] * sigm(z[i]);
    out[i] = r;
    const float amax = warp_max(fabsf(r));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(r / d);
    if ((i & 31) == 0) xd[i >> 5] = d;
}

// ---- attention -----------------------------------------------------------------------------------------------

// RoPE (NeoX pairs (i, i + n_rot/2) over the first n_rot dims) of t[0..n_rot) held in shared memory; returns
// element i. The angle as ggml computes it, pos * theta_scale^p in float (freq[p] = theta_scale^p, a host-made
// table: fast-math powf is too coarse); reduced to [-pi, pi] in double before the fast-math sine and cosine,
// which are only accurate on small arguments (long positions reach 1e6 radians).
__device__ __forceinline__ float rope_at(const float* t, int i, int cell, int n_rot, const float* __restrict__ freq) {
    if (i >= n_rot) return t[i];
    const int half = n_rot / 2, p = i % half;
    const float theta = (float)mrope_pos(freq, n_rot, cell, p) * freq[p];
    const double td = (double)theta;
    const float r = (float)(td - 6.283185307179586 * rint(td * 0.15915494309189535));
    float sn, cs;
    __sincosf(r, &sn, &cs);
    return i < half ? t[i] * cs - t[i + half] * sn : t[i - half] * sn + t[i] * cs;
}

// grid n_head + n_kv blocks of hd threads. Q heads (qg = per head [q hd | gate hd]): rms * q_norm, rope -> qo.
// KV heads: k rms * k_norm, rope -> kc[pos], v -> vc[pos] (caches [ctx][n_kv] rows of 256 in formats kf / vf,
// kv.cuh; hd = 256). The position is read from device memory (*posp), as in every kernel of the step: the step is
// captured once into a CUDA graph.
FQ_EXTERN void fq_attn_prep(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ qn,
                            const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc, void* __restrict__ vc, int kf, int vf,
                            const int* __restrict__ posp, int n_head, int n_kv, int hd, int n_rot, const float* __restrict__ freq, float eps, int wrap) {
    extern __shared__ float t[];
    const int b = blockIdx.x, i = threadIdx.x, pos = *posp;
    const bool isq = b < n_head;
    const int kvh = b - n_head;
    const float x = isq ? qg[(size_t)b * 2 * hd + i] : kin[kvh * hd + i];
    const float ss = block_sum(x * x);
    t[i] = x / sqrtf(ss / hd + eps) * (isq ? qn[i] : kn[i]);
    __syncthreads();
    const float r = rope_at(t, i, pos, n_rot, freq);
    if (isq) {
        qo[b * hd + i] = r;
    } else {
        const size_t row = (size_t)ring_cell(pos, wrap) * n_kv + kvh;
        kv_store(kc, kf, row, i, r);
        kv_store(vc, vf, row, i, vin[kvh * hd + i]);
    }
}

// ---- QSA block index ------------------------------------------------------------------------------------------

// grid = heads, block = hd: y[h] = rope(rms(x[h]) * w, pos) (w shared by the heads)
FQ_EXTERN void fq_norm_rope(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int hd, const int* __restrict__ posp,
                            int n_rot, const float* __restrict__ freq, float eps) {
    extern __shared__ float t[];
    const int i = threadIdx.x, pos = *posp;
    const float v = x[blockIdx.x * hd + i];
    const float ss = block_sum(v * v);
    t[i] = v / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    y[blockIdx.x * hd + i] = rope_at(t, i, pos, n_rot, freq);
}

// Store this cell's raw indexer key (kr -> kraw[pos % bs], a ring of the block's bs keys); when it completes block
// b = pos / bs, pool the block:
// rope(rms(mean of its raw keys) * w, pos of the first cell) -> kpool[b]. One block of hd threads.
FQ_EXTERN void fq_idx_store_pool(const float* __restrict__ kr, float* __restrict__ kraw, const float* __restrict__ w, float* __restrict__ kpool,
                                 const int* __restrict__ posp, int bs, int hd, int n_rot, const float* __restrict__ freq, float eps, int wrap) {
    extern __shared__ float t[];
    const int i = threadIdx.x, pos = *posp, b = pos / bs;
    kraw[(size_t)(pos % bs) * hd + i] = kr[i];  // thread i reads back only element i below: no barrier needed
    if ((pos + 1) % bs != 0) return;
    float m = 0.0f;
    for (int j = 0; j < bs; ++j) m += kraw[(size_t)j * hd + i];
    m /= (float)bs;
    const float ss = block_sum(m * m);
    t[i] = m / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    kpool[(size_t)(wrap ? b % (wrap / bs) : b) * hd + i] = rope_at(t, i, b * bs, n_rot, freq);
}

// Block scores: warp per complete block b < nblk = (pos + 1) / bs: sum_h relu(qi[h] . kpool[b]) * scale. The grid
// covers the largest context; warps past nblk exit. With a window (wrap) block lo + j scores to score[j].
__device__ __forceinline__ void idx_score(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, int r, int bs, int n_ih,
                                          int hd, float scale, int wrap = 0) {
    const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, nblk = (r + 1) / bs;
    const int b = ring_lo(nblk, bs, wrap) + j;
    if (b >= nblk) return;
    const float* k = kpool + (size_t)(wrap ? b % (wrap / bs) : b) * hd;
    float tot = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        float d = 0.0f;
        for (int i = lane; i < hd; i += 32) d += qi[h * hd + i] * k[i];
        tot += fmaxf(warp_sum(d), 0.0f);
    }
    if (lane == 0) score[j] = tot * scale;
}

FQ_EXTERN void fq_idx_score(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, const int* __restrict__ posp, int bs,
                            int n_ih, int hd, float scale, int wrap) {
    idx_score(qi, kpool, score, *posp, bs, n_ih, hd, scale, wrap);
}

// Batched: grid (blocks / 8, T), token y at position *posp + y0 + y with its query qi + y n_ih hd and scores at
// score + y ld (a slice of the chunk's rows from row y0).
FQ_EXTERN void fq_idx_score_b(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, const int* __restrict__ posp, int bs,
                              int n_ih, int hd, float scale, int ld, int y0, int wrap) {
    const int y = blockIdx.y;
    idx_score(qi + (size_t)y * n_ih * hd, kpool, score + (size_t)y * ld, *posp + y0 + y, bs, n_ih, hd, scale, wrap);
}

// Exclusive prefix sum of v over the block (blockDim.x a multiple of 32); `total` gets the sum. sh: 32 ints of shared
// memory, free again on return.
__device__ __forceinline__ int block_scan_excl(int v, int* sh, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        sh[lane] = t;
    }
    __syncthreads();
    total = sh[nw - 1];
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    __syncthreads();
    return r;
}

// The cells token r = *posp attends to: with at most `topb` complete blocks (nblk = (r + 1) / bs) every cell 0..r;
// past that, the cells of its top `topb` complete blocks by score (scores >= 0) in block order, plus its tail (cells
// bs * nblk .. r). One block of 1024 threads; writes cells[] and *n_cells. The topb-th largest score is found by a
// radix select on the float bits (non-negative floats order as their bits), 8 bits per pass; ties at it are taken in
// block order until topb blocks are picked.
__device__ __forceinline__ void qsa_select(const float* __restrict__ score, int r, int topb, int bs, int* __restrict__ cells, int* __restrict__ n_cells,
                                           int off = 0, int wrap = 0) {
    __shared__ int hist[256], sh[32], sel_d, sel_k;
    // with a window (wrap): the blocks from lo on, their scores from score[0], their cells in the ring
    const int tail0 = (r + 1) / bs * bs, lo = ring_lo((r + 1) / bs, bs, wrap), nblk = (r + 1) / bs - lo, c0 = lo * bs;
    if (nblk <= topb) {
        for (int t = c0 + threadIdx.x; t <= r; t += blockDim.x) cells[t - c0] = off + ring_cell(t, wrap);
        if (threadIdx.x == 0) *n_cells = r + 1 - c0;
        return;
    }
    const unsigned* sb = reinterpret_cast<const unsigned*>(score);
    unsigned prefix = 0, mask = 0;
    int k = topb;  // rank still to find among the values matching prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
            const unsigned u = sb[b];
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            // lane l holds digits 255 - 8 l down to 248 - 8 l: lanes in descending digit order
            const int lane = threadIdx.x;
            int c[8], tot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) tot += c[j] = hist[255 - 8 * lane - j];
            int inc = tot;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += y;
            }
            const int first = __ffs(__ballot_sync(0xffffffffu, inc >= k)) - 1;
            if (lane == first) {
                int acc = inc - tot;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (acc + c[j] >= k) {
                        sel_d = 255 - 8 * lane - j;
                        sel_k = k - acc;
                        break;
                    }
                    acc += c[j];
                }
            }
        }
        __syncthreads();
        prefix |= (unsigned)sel_d << shift;
        mask |= 255u << shift;
        k = sel_k;
        __syncthreads();
    }
    // prefix: the topb-th largest value; k: how many blocks equal to it are taken (those above it all are)
    const unsigned th = prefix;
    const int chunk = (nblk + blockDim.x - 1) / blockDim.x, b0 = min(nblk, (int)threadIdx.x * chunk), b1 = min(nblk, b0 + chunk);
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        gt += sb[b] > th;
        eq += sb[b] == th;
    }
    int tot;
    const int eq_before = block_scan_excl(eq, sh, tot);
    const int take_eq = max(0, min(eq, k - eq_before));
    int p = block_scan_excl(gt + take_eq, sh, tot) * bs;
    int e = take_eq;
    for (int b = b0; b < b1; ++b) {
        const unsigned u = sb[b];
        if (u > th || (u == th && e-- > 0)) {
            for (int j = 0; j < bs; ++j) cells[p + j] = off + ring_cell(c0 + b * bs + j, wrap);
            p += bs;
        }
    }
    const int base = tot * bs;
    for (int t = tail0 + threadIdx.x; t <= r; t += blockDim.x) cells[base + t - tail0] = off + ring_cell(t, wrap);
    if (threadIdx.x == 0) *n_cells = base + r + 1 - tail0;
}

FQ_EXTERN void __launch_bounds__(1024) fq_qsa_select(const float* __restrict__ score, const int* __restrict__ posp, int topb, int bs,
                                                     int* __restrict__ cells, int* __restrict__ n_cells, int wrap) {
    qsa_select(score, *posp, topb, bs, cells, n_cells, 0, wrap);
}

// Batched: grid T, token x at position *posp + x0 + x: scores score + x ld_s, cells + x ld_c, n_cells + x (a slice of
// the chunk's rows from row x0).
FQ_EXTERN void __launch_bounds__(1024) fq_qsa_select_b(const float* __restrict__ score, int ld_s, const int* __restrict__ posp, int topb, int bs,
                                                       int* __restrict__ cells, int ld_c, int* __restrict__ n_cells, int x0, int wrap) {
    const int x = blockIdx.x;
    qsa_select(score + (size_t)x * ld_s, *posp + x0 + x, topb, bs, cells + (size_t)x * ld_c, n_cells + x, 0, wrap);
}

// ---- MoE -----------------------------------------------------------------------------------------------------

// One warp: the routing of moe_route_warp (route.cuh).
FQ_EXTERN void fq_moe_route(const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts, int n_expert, int n_used) {
    if (threadIdx.x < 32) moe_route_warp(logits, ids, wts, n_expert, n_used);
}

// eg = [S][gate FF | up FF]: silu(gate) * up of slot s quantized to q8_1 at xq + s FF (FF a multiple of 32; the
// math of fq_swiglu then fq_quant_q8_1)
FQ_EXTERN void fq_swiglu_q8(const float* __restrict__ eg, int8_t* __restrict__ xq, float* __restrict__ xd, int S, int FF) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * FF) return;  // whole warps: S FF is a multiple of 32
    const int s = i / FF, j = i % FF;
    const float v = siluf(eg[(size_t)s * 2 * FF + j]) * eg[(size_t)s * 2 * FF + FF + j];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((i & 31) == 0) xd[i >> 5] = d;
}

// out = silu(g) * u
FQ_EXTERN void fq_swiglu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf(g[i]) * u[i];
}

// y[i] = sum_s wts[s] * yd[s][i] + sigmoid(sg[0]) * ysh[i]
FQ_EXTERN void fq_moe_sum(const float* __restrict__ yd, const float* __restrict__ wts, const float* __restrict__ ysh, const float* __restrict__ sg,
                          float* __restrict__ y, int D, int n_used) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float acc = 0.0f;
    for (int s = 0; s < n_used; ++s) acc += wts[s] * yd[s * D + i];
    y[i] = acc + sigm(sg[0]) * ysh[i];
}

// ---- PLE -----------------------------------------------------------------------------------------------------

// grid HC: s = key[s] . query[s] / sqrt(D), gate[s] = sigmoid(sign(s) sqrt(max(|s|, 1e-6)))
FQ_EXTERN void fq_ple_gate(const float* __restrict__ key, const float* __restrict__ query, float* __restrict__ gate, int D) {
    key += (size_t)blockIdx.x * D;
    query += (size_t)blockIdx.x * D;
    float d = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d += key[i] * query[i];
    const float s = block_sum(d) / sqrtf((float)D);
    if (threadIdx.x == 0) {
        const float sg = s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f;
        gate[blockIdx.x] = sigm(sg * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    }
}

// gv[s][i] = val[i] * gate[s]
FQ_EXTERN void fq_ple_gv(const float* __restrict__ val, const float* __restrict__ gate, float* __restrict__ gv, int D, int HC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D * HC) gv[i] = val[i % D] * gate[i / D];
}

// h += a + b
FQ_EXTERN void fq_add2(float* __restrict__ h, const float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += a[i] + b[i];
}

// ---- greedy sampling -----------------------------------------------------------------------------------------

// Argmax, pass 1: block b writes the best (value, index) of its grid-strided slice of x[0..n) to pv[b], pi[b].
FQ_EXTERN void fq_argmax_part(const float* __restrict__ x, int n, float* __restrict__ pv, int* __restrict__ pi) {
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) amax_merge(v, i, x[k], k);
    block_argmax(v, i);
    if (threadIdx.x == 0) {
        pv[blockIdx.x] = v;
        pi[blockIdx.x] = i;
    }
}

// Argmax, pass 2: one block over the m partial results; the index goes to out[0] (and out2[0] when set), and
// *pos_inc (when set) moves on by one: the next step's token and position, already in place for greedy decoding.
FQ_EXTERN void fq_argmax_final(const float* __restrict__ pv, const int* __restrict__ pi, int m, int* __restrict__ out, int* __restrict__ out2,
                               int* __restrict__ pos_inc) {
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int k = threadIdx.x; k < m; k += blockDim.x) amax_merge(v, i, pv[k], pi[k]);
    block_argmax(v, i);
    if (threadIdx.x == 0) {
        out[0] = i;
        if (out2) out2[0] = i;
        if (pos_inc) pos_inc[0] += 1;
    }
}

// dst[0..n) = src[0..n) (not overlapping; dst may be host-mapped memory), 16 bytes per thread and step when both are
// aligned: a copy as a kernel, which runs right behind the previous kernel (on Windows a copy-engine copy between
// kernels starts tens of microseconds late).
FQ_EXTERN void fq_copy(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, long long n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x, len = (size_t)n;
    size_t done = 0;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
        const size_t n16 = len / 16;
        for (size_t k = i; k < n16; k += stride) reinterpret_cast<int4*>(dst)[k] = reinterpret_cast<const int4*>(src)[k];
        done = n16 * 16;
    } else if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3) == 0) {
        const size_t n4 = len / 4;
        for (size_t k = i; k < n4; k += stride) reinterpret_cast<int*>(dst)[k] = reinterpret_cast<const int*>(src)[k];
        done = n4 * 4;
    }
    for (size_t k = done + i; k < len; k += stride) dst[k] = src[k];
}

// One value from device memory to host-mapped pinned memory (dst: its device address): the host then reads it after
// a stream sync, with no copy-engine transfer (on Windows a device-to-host copy behind a kernel starts tens of
// microseconds after it).
FQ_EXTERN void fq_put_i32(const int* __restrict__ src, int* __restrict__ dst) {
    if (threadIdx.x == 0) *(volatile int*)dst = src[0];
}

// dst[0] = src[0] + add (a position for the next pass, from the one in device memory).
FQ_EXTERN void fq_add_i32(const int* __restrict__ src, int add, int* __restrict__ dst) {
    if (threadIdx.x == 0) dst[0] = src[0] + add;
}

// After the drafts of a speculative pass: the verify pass's tokens tok[0..n] = {tok[t - 1], drafts[0..n)} (the head's
// last row is the next token), and the drafts to host-mapped memory, host[0..n), then host[15] = 1 for the waiting CPU.
FQ_EXTERN void fq_spec_toks(int* __restrict__ tok, int t, const int* __restrict__ drafts, int n, int* __restrict__ host) {
    if (threadIdx.x == 0) {
        tok[0] = tok[t - 1];
        for (int i = 0; i < n; i++) {
            const int d = drafts[i];
            tok[1 + i] = d;
            ((volatile int*)host)[i] = d;
        }
        __threadfence_system();
        ((volatile int*)host)[15] = 1;
    }
}

// ---- sampling ------------------------------------------------------------------------------------------------

// One block of 1024 threads samples the next token from x[0..n) (changed in place), with the rules of the CPU
// sampler (engine model/generate.rs): penalties on the npen distinct tokens pen[2 i] seen pen[2 i + 1] times
// (l = l > 0 ? l / rp : l rp, then l -= count fp + pp); `ban` (-1: none) never sampled; candidates within
// 30 max(1, T) of the best logit (the bound tightened while more than CAP remain), sorted by logit (ties by index),
// cut to top_k (0: off), then top-p and min-p on the untempered probabilities, and one drawn at temperature T > 0
// with a counter-based RNG (seed, ctr). The token goes to out[0] and out2[0] (the next step's input).
namespace smp {
constexpr int CAP = 1024;
__device__ __forceinline__ unsigned long long splitmix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
}  // namespace smp

// With a draft token (>= 0, speculative sampling) it is first accepted with its probability p(draft) under these
// rules (*acc = 1, the token is the draft), else the token is drawn with the draft left out (*acc = 0): the tokens
// come out as if sampled directly.
__device__ __forceinline__ void sample_body(float* __restrict__ x, int n, float T, float top_p, float min_p, int top_k, long long seed,
                                            long long ctr, const int* __restrict__ pen, int npen, float rp, float pp, float fp, int ban,
                                            int draft, int* __restrict__ out, int* __restrict__ out2, int* __restrict__ acc) {
    using namespace smp;
    __shared__ float cl[CAP];
    __shared__ int ci[CAP];
    __shared__ float wv[32];
    __shared__ int wi[32];
    __shared__ int ncand, s_tok;
    __shared__ float s_max;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nt = blockDim.x;
    for (int k = tid; k < npen; k += nt) {
        const int t = pen[2 * k];
        if (t >= 0 && t < n && x[t] != -INFINITY) {
            float l = x[t];
            l = l > 0.0f ? l / rp : l * rp;
            x[t] = l - (float)pen[2 * k + 1] * fp - pp;
        }
    }
    __syncthreads();
    if (tid == 0 && ban >= 0 && ban < n) x[ban] = -INFINITY;
    __syncthreads();
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = tid; i < n; i += nt) {
        const float t = x[i];
        if (t > v) v = t, idx = i;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
    }
    if (lane == 0) wv[warp] = v, wi[warp] = idx;
    __syncthreads();
    if (warp == 0) {
        v = lane < (nt >> 5) ? wv[lane] : -INFINITY;
        idx = lane < (nt >> 5) ? wi[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
        }
        if (lane == 0) s_max = v, s_tok = idx;
    }
    __syncthreads();
    const float M = s_max;
    if (T > 0.0f && top_k != 1 && M != -INFINITY) {
        float span = 30.0f * fmaxf(T, 1.0f);
        for (int attempt = 0; attempt < 12; ++attempt) {
            if (tid == 0) ncand = 0;
            __syncthreads();
            int mine = 0;
            for (int i = tid; i < n; i += nt) mine += x[i] >= M - span;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
            if (lane == 0) atomicAdd(&ncand, mine);
            __syncthreads();
            const int c = ncand;
            __syncthreads();
            if (c <= CAP) break;
            span *= 0.5f;
        }
        if (tid == 0) ncand = 0;
        __syncthreads();
        for (int i = tid; i < n; i += nt) {
            const float t = x[i];
            if (t >= M - span) {
                const int slot = atomicAdd(&ncand, 1);
                if (slot < CAP) cl[slot] = t, ci[slot] = i;
            }
        }
        __syncthreads();
        const int c = min(ncand, CAP);
        for (int i = c + tid; i < CAP; i += nt) cl[i] = -INFINITY, ci[i] = 0x7fffffff;
        __syncthreads();
        // bitonic sort: descending logit, ascending index on ties
        for (int k = 2; k <= CAP; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < CAP; i += nt) {
                    const int l = i ^ j;
                    if (l > i) {
                        const bool desc = (i & k) == 0;
                        const bool i_first = cl[i] > cl[l] || (cl[i] == cl[l] && ci[i] < ci[l]);
                        if (desc != i_first) {
                            const float tl = cl[i];
                            cl[i] = cl[l], cl[l] = tl;
                            const int ti = ci[i];
                            ci[i] = ci[l], ci[l] = ti;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (warp == 0) {
            const int kmax = top_k > 0 ? min(c, top_k) : c;
            // untempered probabilities (unnormalized: e^(l - M)) and their total
            float total = 0.0f;
            for (int i = lane; i < kmax; i += 32) total += expf(cl[i] - M);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
            int kept = kmax;
            if (top_p < 1.0f) {
                const float target = top_p * total;
                float run = 0.0f;
                for (int base = 0; base < kmax; base += 32) {
                    const int i = base + lane;
                    float e = i < kmax ? expf(cl[i] - M) : 0.0f;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const float t = __shfl_up_sync(0xffffffffu, e, o);
                        if (lane >= o) e += t;
                    }
                    const unsigned m = __ballot_sync(0xffffffffu, i < kmax && run + e >= target);
                    if (m) {
                        kept = base + __ffs(m);
                        break;
                    }
                    run += __shfl_sync(0xffffffffu, e, 31);
                }
            }
            if (min_p > 0.0f) {
                // p_i >= min_p p_0  <=>  l_i >= l_0 + ln(min_p)
                const float floor_l = M + logf(min_p);
                int cnt = 0;
                for (int i = lane; i < kept; i += 32) cnt += cl[i] >= floor_l;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
                kept = max(1, min(kept, cnt));  // sorted: the ones above the floor are a prefix
            }
            // tempered weights over the kept prefix, then the draw
            float wsum = 0.0f;
            for (int i = lane; i < kept; i += 32) wsum += expf((cl[i] - M) / T);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
            // a draft: accepted with its probability, else left out of the draw
            int skip = -1;
            bool took = false;
            if (draft >= 0) {
                for (int base = 0; base < kept && skip < 0; base += 32) {
                    const unsigned m = __ballot_sync(0xffffffffu, base + lane < kept && ci[base + lane] == draft);
                    if (m) skip = base + __ffs(m) - 1;
                }
                const float pd = skip >= 0 ? expf((cl[skip] - M) / T) / wsum : 0.0f;
                const unsigned long long ha = splitmix((unsigned long long)seed ^ splitmix((unsigned long long)ctr + 0xACCE97ull));
                took = (float)((double)(ha >> 11) * (1.0 / 9007199254740992.0)) < pd;
                if (!took && skip >= 0) wsum -= expf((cl[skip] - M) / T);
            }
            const unsigned long long h = splitmix((unsigned long long)seed ^ splitmix((unsigned long long)ctr + 0x51ED27ull));
            const float target = (float)((double)(h >> 11) * (1.0 / 9007199254740992.0)) * wsum;
            int tok = ci[kept - 1] == draft && kept > 1 ? ci[kept - 2] : ci[kept - 1];
            float run = 0.0f;
            for (int base = 0; base < kept && !took; base += 32) {
                const int i = base + lane;
                float e = i < kept && i != skip ? expf((cl[i] - M) / T) : 0.0f;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const float t = __shfl_up_sync(0xffffffffu, e, o);
                    if (lane >= o) e += t;
                }
                const unsigned m = __ballot_sync(0xffffffffu, i < kept && run + e > target);
                if (m) {
                    tok = ci[base + __ffs(m) - 1];
                    break;
                }
                run += __shfl_sync(0xffffffffu, e, 31);
            }
            if (lane == 0) {
                s_tok = took ? draft : tok;
                if (acc) *acc = took;
            }
        }
        __syncthreads();
    } else if (tid == 0 && acc) {
        *acc = draft == s_tok;
    }
    if (tid == 0) {
        out[0] = s_tok;
        if (out2) out2[0] = s_tok;
    }
}

FQ_EXTERN void __launch_bounds__(1024) fq_sample(float* __restrict__ x, int n, float T, float top_p, float min_p, int top_k, long long seed,
                                                 long long ctr, const int* __restrict__ pen, int npen, float rp, float pp, float fp, int ban,
                                                 int* __restrict__ out, int* __restrict__ out2) {
    sample_body(x, n, T, top_p, min_p, top_k, seed, ctr, pen, npen, rp, pp, fp, ban, -1, out, out2, nullptr);
}

// Speculative sampling over the rows of a verify pass, a block per row r: logits x + r ld, the seed counter ctr + r,
// penalty pairs pen + r pld (npen[r] of them), draft drafts[r] (-1: none, the row after the last draft); the token
// to out[r] and whether the draft was taken to acc[r].
FQ_EXTERN void __launch_bounds__(1024) fq_sample_rows(float* __restrict__ x, int n, long long ld, float T, float top_p, float min_p, int top_k,
                                                      long long seed, long long ctr, const int* __restrict__ pen, int pld, const int* __restrict__ npen,
                                                      float rp, float pp, float fp, int ban, const int* __restrict__ drafts, int* __restrict__ out,
                                                      int* __restrict__ acc) {
    const int r = blockIdx.x;
    sample_body(x + r * ld, n, T, top_p, min_p, top_k, seed, ctr + r, pen + (size_t)r * pld, npen[r], rp, pp, fp, ban, drafts[r], out + r, nullptr, acc + r);
}

// The MTP head's input rows, token b of grid.x: out[b][s] = [rms(e) * enorm ; (rms(H) * hnorm)[s]] for each of the
// HC streams, e the token's embedding (D values) and H its HC D trunk residual (one norm over all of it). 1024
// threads.
FQ_EXTERN void __launch_bounds__(1024) fq_mtp_in(const float* __restrict__ e, const float* __restrict__ H, const float* __restrict__ enorm,
                                                const float* __restrict__ hnorm, float* __restrict__ out, int D, int HC, float eps) {
    const int n = HC * D;
    e += (size_t)blockIdx.x * D;
    H += (size_t)blockIdx.x * n;
    out += (size_t)blockIdx.x * 2 * n;
    float se = 0.0f, sh = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) se += e[i] * e[i];
    for (int i = threadIdx.x; i < n; i += blockDim.x) sh += H[i] * H[i];
    se = block_sum(se);
    sh = block_sum(sh);
    const float ie = 1.0f / sqrtf(se / D + eps), ih = 1.0f / sqrtf(sh / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int s = i / D, j = i - s * D;
        out[2 * s * D + j] = e[j] * ie * enorm[j];
        out[2 * s * D + D + j] = H[i] * ih * hnorm[i];
    }
}
