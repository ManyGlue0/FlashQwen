// Parallel streams (--parallel N): one decode pass over T rows, row t the next token of stream rt[2 t] at position
// rt[2 t + 1] of that stream. Each stream's state is one slice of a buffer of N equal slices, so stream s's copy of a
// per-stream buffer starts s strides into it; its KV cache rows are cells s ctx .. (s + 1) ctx - 1 of one cache, and
// its M-RoPE table (the frequencies, the image header and positions) is s fstride floats into the rope buffer.
// The kernels mirror the batched ones (batch.cu, forward.cu) for one token per stream.
#include "common.cuh"
#include "kv.cuh"

// The causal conv of fq_conv_b for one token per row, then that row's stream state moved on (fq_conv_state with T =
// 1). state: [N][hist][C], sstride floats per stream. Grid (C / 256, T).
FQ_EXTERN void fq_conv_par(const float* __restrict__ in, int ld_in, float* __restrict__ state, int sstride, const float* __restrict__ w,
                           float* __restrict__ out, int ld_out, int C, int K, int dil, const int* __restrict__ rt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    float* st = state + (size_t)rt[2 * t] * sstride;
    const int hist = (K - 1) * dil;
    const float x = in[(size_t)t * ld_in + c];
    float acc = w[c * K + K - 1] * x;
    for (int k = 0; k < K - 1; ++k) acc += w[c * K + k] * st[(size_t)(hist - (K - 1 - k) * dil) * C + c];
    out[(size_t)t * ld_out + c] = b_silu(acc);
    // the state after the token: the inputs one later (each slot read before it is overwritten)
    for (int j = 0; j + 1 < hist; ++j) st[(size_t)j * C + c] = st[(size_t)(j + 1) * C + c];
    if (hist > 0) st[(size_t)(hist - 1) * C + c] = x;
}

// The DeltaNet recurrence (fq_deltanet_seq) of one token per row: grid (nv, 4, T), row blockIdx.z with its stream's
// state S + stream sstride.
FQ_EXTERN void __launch_bounds__(128) fq_deltanet_par(const float* __restrict__ conv, int ldc, const float* __restrict__ ba, int ldba,
                                                      const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ S,
                                                      long long sstride, float* __restrict__ o, int nk, int nv, const int* __restrict__ rt) {
    const int t = blockIdx.z;
    deltanet_run(conv + (size_t)t * ldc, ldc, ba + (size_t)t * ldba, ldba, dt_bias, ssm_a, S + (size_t)rt[2 * t] * sstride, o + (size_t)t * nv * 128, nk,
                 nv, 1, nullptr, 0);
}

// fq_attn_prep_b per row: rotated at the row's position (its stream's M-RoPE table), K and V stored at cell
// stream ctx + position. Grid (n_head + n_kv, T), hd threads.
FQ_EXTERN void fq_attn_prep_par(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ qn,
                                const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc, void* __restrict__ vc, int kf, int vf,
                                const int* __restrict__ rt, int ctx, int n_head, int n_kv, int hd, int n_rot, const float* __restrict__ freq, int fstride,
                                float eps) {
    const int y = blockIdx.y, s = rt[2 * y], pos = rt[2 * y + 1];
    attn_prep_row(qg, kin, vin, qn, kn, qo, kc, vc, kf, vf, y, pos, s * ctx + pos, n_head, n_kv, hd, n_rot, freq + (size_t)s * fstride, eps);
}

// fq_norm_rope_b per row (its position and stream's M-RoPE table). Grid (heads, T), hd threads.
FQ_EXTERN void fq_norm_rope_par(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int hd, const int* __restrict__ rt, int n_rot,
                                const float* __restrict__ freq, int fstride, float eps) {
    extern __shared__ float tb[];
    const int i = threadIdx.x, r = blockIdx.y, pos = rt[2 * r + 1];
    const size_t o = ((size_t)r * gridDim.x + blockIdx.x) * hd;
    const float v = x[o + i];
    const float ss = block_sum(v * v);
    tb[i] = v / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    y[o + i] = b_rope_at(tb, i, pos, n_rot, freq + (size_t)rt[2 * r] * fstride);
}

// fq_idx_pool_b per row: a row whose token completes its block pools the block (the earlier keys from its stream's
// ring kraw [N][bs][hd], the last from kr [T][hd]) into its stream's kpool [N][ctx / bs][hd]. Grid T, hd threads.
FQ_EXTERN void fq_idx_pool_par(const float* __restrict__ kr, const float* __restrict__ kraw, const float* __restrict__ w, float* __restrict__ kpool,
                               const int* __restrict__ rt, int ctx, int bs, int hd, int n_rot, const float* __restrict__ freq, int fstride, float eps) {
    extern __shared__ float tb[];
    const int t = blockIdx.x, s = rt[2 * t], p = rt[2 * t + 1], i = threadIdx.x;
    if ((p + 1) % bs != 0) return;
    const float* ring = kraw + (size_t)s * bs * hd;
    float m = kr[(size_t)t * hd + i];
    for (int j = 0; j + 1 < bs; ++j) m += ring[(size_t)j * hd + i];
    m /= (float)bs;
    const float ss = block_sum(m * m);
    tb[i] = m / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    const int b = p / bs;
    kpool[((size_t)s * (ctx / bs) + b) * hd + i] = b_rope_at(tb, i, b * bs, n_rot, freq + (size_t)s * fstride);
}

// After fq_idx_pool_par: each row's raw key into its stream's ring (slot position % bs). Grid T, hd threads.
FQ_EXTERN void fq_idx_store_par(const float* __restrict__ kr, float* __restrict__ kraw, const int* __restrict__ rt, int bs, int hd) {
    const int t = blockIdx.x, s = rt[2 * t], p = rt[2 * t + 1];
    kraw[((size_t)s * bs + p % bs) * hd + threadIdx.x] = kr[(size_t)t * hd + threadIdx.x];
}

// fq_idx_score_b per row against its stream's pooled keys. Grid (blocks / 8, T).
FQ_EXTERN void fq_idx_score_par(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, const int* __restrict__ rt, int ctx,
                                int bs, int n_ih, int hd, float scale, int ld) {
    const int y = blockIdx.y, s = rt[2 * y], pos = rt[2 * y + 1];
    idx_score(qi + (size_t)y * n_ih * hd, kpool + (size_t)s * (ctx / bs) * hd, score + (size_t)y * ld, pos, bs, n_ih, hd, scale);
}

// fq_qsa_select_b per row, the cells numbered in the shared cache (stream ctx + cell). Grid T, 1024 threads.
FQ_EXTERN void __launch_bounds__(1024) fq_qsa_select_par(const float* __restrict__ score, int ld_s, const int* __restrict__ rt, int ctx, int topb, int bs,
                                                         int* __restrict__ cells, int ld_c, int* __restrict__ n_cells) {
    const int x = blockIdx.x;
    qsa_select(score + (size_t)x * ld_s, rt[2 * x + 1], topb, bs, cells + (size_t)x * ld_c, n_cells + x, rt[2 * x] * ctx);
}
