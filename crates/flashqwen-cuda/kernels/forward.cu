// The Qwen4 decode step, one token at a time, all in f32 (docs/MODEL.md). These are the reference kernels the
// first milestone validates against llama.cpp: simple, one launch per op. The fused and batched kernels come later.
#include "common.cuh"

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
__device__ __forceinline__ float rope_at(const float* t, int i, int pos, int n_rot, const float* __restrict__ freq) {
    if (i >= n_rot) return t[i];
    const int half = n_rot / 2, p = i % half;
    const float theta = (float)pos * freq[p];
    const double td = (double)theta;
    const float r = (float)(td - 6.283185307179586 * rint(td * 0.15915494309189535));
    float sn, cs;
    __sincosf(r, &sn, &cs);
    return i < half ? t[i] * cs - t[i + half] * sn : t[i - half] * sn + t[i] * cs;
}

// grid n_head + n_kv blocks of hd threads. Q heads (qg = per head [q hd | gate hd]): rms * q_norm, rope -> qo.
// KV heads: k rms * k_norm, rope -> kc[pos], v -> vc[pos] (caches [ctx][n_kv][hd]). The position is read from
// device memory (*posp), as in every kernel of the step: the step is captured once into a CUDA graph.
FQ_EXTERN void fq_attn_prep(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ qn,
                            const float* __restrict__ kn, float* __restrict__ qo, float* __restrict__ kc, float* __restrict__ vc,
                            const int* __restrict__ posp, int n_head, int n_kv, int hd, int n_rot, const float* __restrict__ freq, float eps) {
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
        const size_t c = ((size_t)pos * n_kv + kvh) * hd + i;
        kc[c] = r;
        vc[c] = vin[kvh * hd + i];
    }
}

// Attention of one token: grid n_head, block 256 (hd <= 256). Over cells 0..T-1, or with `cells` set over the
// *n_cells cells listed there (the QSA selection). scores: scratch [n_head][T or *n_cells].
// out[h] = softmax(q k * scale) v * sigmoid(gate[h]) (gate from qg).
FQ_EXTERN void __launch_bounds__(256) fq_attn(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
                                              const float* __restrict__ qg, const int* __restrict__ cells, const int* __restrict__ n_cells,
                                              float* __restrict__ scores, float* __restrict__ out, int T, int n_head, int n_kv, int hd, float scale) {
    const int h = blockIdx.x, kvh = h / (n_head / n_kv), w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (cells) T = *n_cells;
    __shared__ float qs[256];
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[h * hd + i];
    __syncthreads();
    float* sc = scores + (size_t)h * T;
    for (int t = w; t < T; t += nw) {
        const float* k = kc + ((size_t)(cells ? cells[t] : t) * n_kv + kvh) * hd;
        float d = 0.0f;
        for (int i = lane; i < hd; i += 32) d += qs[i] * k[i];
        d = warp_sum(d);
        if (lane == 0) sc[t] = d * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, sc[t]);
    m = block_max(m);
    float s = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float p = expf(sc[t] - m);
        sc[t] = p;
        s += p;
    }
    s = block_sum(s);  // its barriers also publish the sc[] writes
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t) acc += sc[t] * vc[((size_t)(cells ? cells[t] : t) * n_kv + kvh) * hd + i];
        out[h * hd + i] = acc / s * sigm(qg[(size_t)h * 2 * hd + hd + i]);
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

// Store this cell's raw indexer key (kr -> kraw[pos]); when it completes block b = pos / bs, pool the block:
// rope(rms(mean of its raw keys) * w, pos of the first cell) -> kpool[b]. One block of hd threads.
FQ_EXTERN void fq_idx_store_pool(const float* __restrict__ kr, float* __restrict__ kraw, const float* __restrict__ w, float* __restrict__ kpool,
                                 const int* __restrict__ posp, int bs, int hd, int n_rot, const float* __restrict__ freq, float eps) {
    extern __shared__ float t[];
    const int i = threadIdx.x, pos = *posp, b = pos / bs;
    kraw[(size_t)pos * hd + i] = kr[i];  // thread i reads back only element i below: no barrier needed
    if ((pos + 1) % bs != 0) return;
    float m = 0.0f;
    for (int j = 0; j < bs; ++j) m += kraw[((size_t)b * bs + j) * hd + i];
    m /= (float)bs;
    const float ss = block_sum(m * m);
    t[i] = m / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    kpool[(size_t)b * hd + i] = rope_at(t, i, b * bs, n_rot, freq);
}

// Block scores: warp per complete block b < nblk = (pos + 1) / bs: sum_h relu(qi[h] . kpool[b]) * scale. The grid
// covers the largest context; warps past nblk exit.
FQ_EXTERN void fq_idx_score(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, const int* __restrict__ posp, int bs,
                            int n_ih, int hd, float scale) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, nblk = (*posp + 1) / bs;
    if (b >= nblk) return;
    const float* k = kpool + (size_t)b * hd;
    float tot = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        float d = 0.0f;
        for (int i = lane; i < hd; i += 32) d += qi[h * hd + i] * k[i];
        tot += fmaxf(warp_sum(d), 0.0f);
    }
    if (lane == 0) score[b] = tot * scale;
}

// The cells token r = *posp attends to: with at most `topb` complete blocks (nblk = (r + 1) / bs) every cell 0..r;
// past that, the cells of its top `topb` complete blocks by score (scores >= 0) plus its tail (cells bs * nblk .. r).
// One block of 1024 threads; writes cells[] and *n_cells. The k-th largest score is found by bisection on the
// float bits (non-negative floats order as their bits); ties at it are taken in block order until topb blocks are
// picked.
FQ_EXTERN void __launch_bounds__(1024) fq_qsa_select(const float* __restrict__ score, const int* __restrict__ posp, int topb, int bs,
                                                     int* __restrict__ cells, int* __restrict__ n_cells) {
    __shared__ int cnt, n_gt, n_eq, pos;
    const int r = *posp, nblk = (r + 1) / bs;
    if (nblk <= topb) {
        for (int t = threadIdx.x; t <= r; t += blockDim.x) cells[t] = t;
        if (threadIdx.x == 0) *n_cells = r + 1;
        return;
    }
    const unsigned* sb = reinterpret_cast<const unsigned*>(score);
    unsigned lo = 0, hi = 0x7f800000u;  // count(>= lo) >= topb > count(>= hi + 1)
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo + 1) / 2;
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        int c = 0;
        for (int b = threadIdx.x; b < nblk; b += blockDim.x) c += sb[b] >= mid;
        atomicAdd(&cnt, c);
        __syncthreads();
        if (cnt >= topb) lo = mid; else hi = mid - 1;
        __syncthreads();
    }
    const unsigned th = lo;
    if (threadIdx.x == 0) { n_gt = 0; n_eq = 0; }
    __syncthreads();
    int c = 0;
    for (int b = threadIdx.x; b < nblk; b += blockDim.x) c += sb[b] > th;
    atomicAdd(&n_gt, c);
    __syncthreads();
    const int need_eq = topb - n_gt;
    // strictly greater: any order; equal: the first need_eq in block order (serial, ties are rare except at 0)
    if (threadIdx.x == 0) pos = 0;
    __syncthreads();
    for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
        if (sb[b] > th) {
            const int p = atomicAdd(&pos, bs);
            for (int j = 0; j < bs; ++j) cells[p + j] = b * bs + j;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int p = pos, e = 0;
        for (int b = 0; b < nblk && e < need_eq; ++b) {
            if (sb[b] == th) {
                for (int j = 0; j < bs; ++j) cells[p + j] = b * bs + j;
                p += bs;
                ++e;
            }
        }
        for (int t = nblk * bs; t <= r; ++t) cells[p++] = t;
        *n_cells = p;
    }
}

// ---- MoE -----------------------------------------------------------------------------------------------------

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


// One block of n_expert threads (<= 1024, a multiple of 32): softmax over the router logits, the n_used largest
// (ties: lower id) by n_used block-wide argmax rounds, weights renormalized over them. Also quantizes the block
// input x (D values, a multiple of 32; x may be null) to q8_1 for the expert projections, as fq_quant_q8_1.
FQ_EXTERN void fq_moe_route(const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts, int n_expert, int n_used,
                            const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int D) {
    for (int k = threadIdx.x; x && k < D; k += blockDim.x) {
        const float v = x[k];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        xq[k] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((k & 31) == 0) xd[k >> 5] = d;
    }
    __shared__ float sel[64];
    const int i = threadIdx.x;
    const float l = i < n_expert ? logits[i] : -INFINITY;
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

// Argmax, pass 2: one block over the m partial results; the index goes to out[0] (and out2[0] when set).
FQ_EXTERN void fq_argmax_final(const float* __restrict__ pv, const int* __restrict__ pi, int m, int* __restrict__ out, int* __restrict__ out2) {
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int k = threadIdx.x; k < m; k += blockDim.x) amax_merge(v, i, pv[k], pi[k]);
    block_argmax(v, i);
    if (threadIdx.x == 0) {
        out[0] = i;
        if (out2) out2[0] = i;
    }
}
