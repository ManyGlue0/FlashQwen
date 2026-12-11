// The DeltaNet input projection with the causal conv as its epilogue: one launch for fq_mv_q + fq_conv.
#include "mvq.cuh"

__device__ __forceinline__ float dn_silu(float x) { return x / (1.0f + expf(-x)); }

// Rows of W [N][K] against q8_1 activations, TPR threads per row: y[row] = acc for every row; rows below C (the
// conv channels) also go through the depthwise causal conv of kernel KC (dilation 1) and silu, as fq_conv:
//   out[c] = silu(cw[c][KC-1] acc + sum_k cw[c][k] state[k][c]),  state shifted by one token, acc appended.
template <int FM, int TPR>
__device__ __forceinline__ void mv_conv_rows(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                             float* __restrict__ y, int N, int K, int C, float* __restrict__ state, const float* __restrict__ cw,
                                             float* __restrict__ out, int KC) {
    const int t = threadIdx.x % TPR, row = blockIdx.x * (256 / TPR) + threadIdx.x / TPR;
    // the conv's weights and history do not depend on the dot: loaded before it (kernel 4, the usual size), so the
    // epilogue is arithmetic and stores instead of a chain of loads at the end of every block
    constexpr int KM = 4;
    float cwv[KM - 1], st[KM - 1], cl = 0.0f;
    const bool conv_row = t == 0 && row < C && KC <= KM;
    if (conv_row) {
        cl = cw[row * KC + KC - 1];
#pragma unroll
        for (int k = 0; k < KM - 1; ++k) cwv[k] = k < KC - 1 ? cw[row * KC + k] : 0.0f;
#pragma unroll
        for (int j = 0; j < KM - 1; ++j) st[j] = j < KC - 1 ? state[(size_t)j * C + row] : 0.0f;
    }
    float acc = row < N ? mvq_dot<FM, TPR>(w, xq, xd, row, K, t) : 0.0f;
    acc = row_sum<TPR>(acc);
    if (t != 0 || row >= N) return;
    y[row] = acc;
    if (row >= C) return;
    const int c = row, hist = KC - 1;
    if (conv_row) {
        // state rows j = 0 .. hist-1 hold the last hist inputs, oldest first
        float a = cl * acc;
#pragma unroll
        for (int k = 0; k < KM - 1; ++k)
            if (k < hist) a += cwv[k] * st[k];
#pragma unroll
        for (int j = 0; j < KM - 2; ++j)
            if (j < hist - 1) state[(size_t)j * C + c] = st[j + 1];
        state[(size_t)(hist - 1) * C + c] = acc;
        out[c] = dn_silu(a);
        return;
    }
    float a = cw[c * KC + KC - 1] * acc;
    for (int k = 0; k < KC - 1; ++k) a += cw[c * KC + k] * state[(size_t)(hist - (KC - 1 - k)) * C + c];
    for (int j = 0; j < hist - 1; ++j) state[(size_t)j * C + c] = state[(size_t)(j + 1) * C + c];
    state[(size_t)(hist - 1) * C + c] = acc;
    out[c] = dn_silu(a);
}

// fq_mv_conv_F: grid ceil(N tpr / 256) + ceil(nb tpr / 256), 256 threads; tpr 16, 32 or 64. The blocks past the
// projection's run the beta / alpha rows wb [nb][K] (repacked Q8_0, the same x) into yb: one launch for both.
#define FQ_MV_CONV(FM)                                                                                                 \
    FQ_EXTERN void __launch_bounds__(256)                                                                              \
        fq_mv_conv_##FM(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,     \
                        float* __restrict__ y, int N, int K, int C, float* __restrict__ state, const float* __restrict__ cw, \
                        float* __restrict__ out, int KC, int tpr, const uint8_t* __restrict__ wb,                      \
                        float* __restrict__ yb, int nb) {                                                              \
        const int bq = (N * tpr + 255) / 256;                                                                          \
        if ((int)blockIdx.x >= bq) return mvq_tpr<108>(wb, xq, xd, yb, nb, K, 0, 0, tpr, blockIdx.x - bq);             \
        if (tpr == 64) mv_conv_rows<FM, 64>(w, xq, xd, y, N, K, C, state, cw, out, KC);                                \
        else if (tpr == 16) mv_conv_rows<FM, 16>(w, xq, xd, y, N, K, C, state, cw, out, KC);                           \
        else mv_conv_rows<FM, 32>(w, xq, xd, y, N, K, C, state, cw, out, KC);                                          \
    }
FQ_MV_CONV(8)
FQ_MV_CONV(12)
FQ_MV_CONV(13)
FQ_MV_CONV(14)
FQ_MV_CONV(23)
FQ_MV_CONV(108)
