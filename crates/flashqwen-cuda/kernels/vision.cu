// The image encoder (mmproj): a Qwen3-VL ViT. Patches are kept in the merger's order: the 2 x 2 patches of each
// merged token are consecutive (row r: merged token r / 4 in raster order over a grid of wp / 2 columns, then
// (dy, dx) = ((r % 4) / 2, r % 2)), so the final merge is a plain reshape of 4 rows into one.
#include "common.cuh"

// patch coordinates (y, x) of row r for wp patches per row
__device__ __forceinline__ void vit_yx(int r, int wp, int& y, int& x) {
    const int blk = r >> 2, gw = wp >> 1;
    y = (blk / gw) * 2 + ((r >> 1) & 1);
    x = (blk % gw) * 2 + (r & 1);
}

// pix [3][H][W] (normalized) -> rows of 3 * ps * ps values (channel, ky, kx; kx fastest: the conv weight's layout).
// Grid N patches, 256 threads.
FQ_EXTERN void fq_vit_patch(const float* __restrict__ pix, int W, int H, int ps, float* __restrict__ out) {
    const int r = blockIdx.x, kk = ps * ps, n = 3 * kk;
    int py, px;
    vit_yx(r, W / ps, py, px);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int c = j / kk, ky = (j % kk) / ps, kx = j % ps;
        out[(size_t)r * n + j] = pix[((size_t)c * H + py * ps + ky) * W + px * ps + kx];
    }
}

// x[r] += bias + the learned position embedding (side x side rows of D, row y * side + x) bilinearly resampled to
// hp x wp patches with aligned corners. Grid N, 256 threads.
FQ_EXTERN void fq_vit_pos(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pe, int side, int hp, int wp, int D) {
    const int r = blockIdx.x;
    int py, px;
    vit_yx(r, wp, py, px);
    const float sy = hp > 1 ? (float)py * (float)(side - 1) / (float)(hp - 1) : 0.0f;
    const float sx = wp > 1 ? (float)px * (float)(side - 1) / (float)(wp - 1) : 0.0f;
    const int y0 = min((int)floorf(sy), side - 1), x0 = min((int)floorf(sx), side - 1);
    const int y1 = min(y0 + 1, side - 1), x1 = min(x0 + 1, side - 1);
    const float fy = sy - (float)y0, fx = sx - (float)x0;
    const float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
    const float *p00 = pe + (size_t)(y0 * side + x0) * D, *p01 = pe + (size_t)(y0 * side + x1) * D;
    const float *p10 = pe + (size_t)(y1 * side + x0) * D, *p11 = pe + (size_t)(y1 * side + x1) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        x[(size_t)r * D + i] += bias[i] + w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
}

// y[r] = LayerNorm(x[r]) * w + b over D values. Grid N, 256 threads.
FQ_EXTERN void fq_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, int D, float eps) {
    const float* xr = x + (size_t)blockIdx.x * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s) / (float)D;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v) / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[(size_t)blockIdx.x * D + i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

// out[t][c] = act(y[t][c] + b[c]) (+ res[t][c]) for c < n: act 0 none, 1 GELU (tanh), 2 GELU (erf). Rows ld apart
// (y, res and out alike; out may be y or res). Grid (ceil(n / 256), T), 256 threads.
FQ_EXTERN void fq_vit_bias(const float* y, int ld, int n, const float* __restrict__ b, int act, const float* res, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const size_t o = (size_t)blockIdx.y * ld + c;
    float v = y[o] + b[c];
    if (act == 1) v = gelu_tanh(v);
    else if (act == 2) v = gelu_erf(v);
    if (res) v += res[o];
    out[o] = v;
}

// qkv [N][3 D] += bias, then the 2D rope on q and k (heads of hd values; pairs (i, i + hd / 2); the first hd / 4
// frequencies turn with the patch row, the rest with the column; freq[p] = base^(-4p / hd)). Grid N, 256 threads.
FQ_EXTERN void fq_vit_qkv(float* __restrict__ qkv, const float* __restrict__ b, int D, int hd, int wp, const float* __restrict__ freq) {
    const int r = blockIdx.x, half = hd / 2, q4 = hd / 4, np = 2 * (D / hd) * half;
    float* row = qkv + (size_t)r * 3 * D;
    int py, px;
    vit_yx(r, wp, py, px);
    for (int p = threadIdx.x; p < np; p += blockDim.x) {
        const int which = p / (np / 2), h = (p % (np / 2)) / half, i = p % half;
        const int o = which * D + h * hd + i;
        const float a = row[o] + b[o], c = row[o + half] + b[o + half];
        const float theta = (i < q4 ? (float)py * freq[i] : (float)px * freq[i - q4]);
        // reduced to [-pi, pi]: the fast-math sine is only accurate on small arguments
        const float red = theta - 6.283185307179586f * rintf(theta * 0.15915494309189535f);
        float sn, cs;
        __sincosf(red, &sn, &cs);
        row[o] = a * cs - c * sn;
        row[o + half] = a * sn + c * cs;
    }
    for (int j = 2 * D + threadIdx.x; j < 3 * D; j += blockDim.x) row[j] += b[j];
}

// Non-causal attention over N patches: qkv [N][3 D] (q, k, v of H heads of HD values), out [N][D]. A thread per
// query (128 a block, one head), keys in shared tiles of 64, scores in groups of 16 with an online softmax.
// Grid (ceil(N / 128), H), 128 threads.
template <int HD>
__device__ __forceinline__ void vit_attn(const float* __restrict__ qkv, float* __restrict__ out, int N, int D, float scale) {
    constexpr int KT = 64, G = 16;
    __shared__ __align__(16) float sk[KT][HD], sv[KT][HD];
    const int h = blockIdx.y, qi = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t ld = 3 * (size_t)D;
    float q[HD], o[HD];
    const float* qr = qkv + (size_t)min(qi, N - 1) * ld + h * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) q[d] = qr[d] * scale, o[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int k0 = 0; k0 < N; k0 += KT) {
        __syncthreads();
        for (int e = threadIdx.x; e < KT * HD / 4; e += blockDim.x) {
            const int j = e / (HD / 4), d = (e % (HD / 4)) * 4;
            float4 kv = make_float4(0, 0, 0, 0), vv = kv;
            if (k0 + j < N) {
                const float* kr = qkv + (size_t)(k0 + j) * ld + D + h * HD + d;
                kv = make_float4(kr[0], kr[1], kr[2], kr[3]);
                vv = make_float4(kr[D], kr[D + 1], kr[D + 2], kr[D + 3]);
            }
            *reinterpret_cast<float4*>(&sk[j][d]) = kv;
            *reinterpret_cast<float4*>(&sv[j][d]) = vv;
        }
        __syncthreads();
        const int kn = min(KT, N - k0);
        for (int g0 = 0; g0 < kn; g0 += G) {
            float s[G];
            float mg = m;
#pragma unroll
            for (int j = 0; j < G; ++j) {
                float acc = 0.0f;
#pragma unroll
                for (int d = 0; d < HD; d += 4) {
                    const float4 k4 = *reinterpret_cast<const float4*>(&sk[g0 + j][d]);
                    acc = fmaf(q[d], k4.x, fmaf(q[d + 1], k4.y, fmaf(q[d + 2], k4.z, fmaf(q[d + 3], k4.w, acc))));
                }
                s[j] = g0 + j < kn ? acc : -INFINITY;
                mg = fmaxf(mg, s[j]);
            }
            const float corr = __expf(m - mg);
            l *= corr;
#pragma unroll
            for (int d = 0; d < HD; ++d) o[d] *= corr;
            m = mg;
#pragma unroll
            for (int j = 0; j < G; ++j) {
                const float p = __expf(s[j] - m);
                l += p;
#pragma unroll
                for (int d = 0; d < HD; d += 4) {
                    const float4 v4 = *reinterpret_cast<const float4*>(&sv[g0 + j][d]);
                    o[d] = fmaf(p, v4.x, o[d]);
                    o[d + 1] = fmaf(p, v4.y, o[d + 1]);
                    o[d + 2] = fmaf(p, v4.z, o[d + 2]);
                    o[d + 3] = fmaf(p, v4.w, o[d + 3]);
                }
            }
        }
    }
    if (qi >= N) return;
    const float inv = 1.0f / l;
    float* orow = out + (size_t)qi * D + h * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) orow[d] = o[d] * inv;
}

FQ_EXTERN void __launch_bounds__(128) fq_vit_attn_72(const float* __restrict__ qkv, float* __restrict__ out, int N, int D, float scale) {
    vit_attn<72>(qkv, out, N, D, scale);
}
FQ_EXTERN void __launch_bounds__(128) fq_vit_attn_64(const float* __restrict__ qkv, float* __restrict__ out, int N, int D, float scale) {
    vit_attn<64>(qkv, out, N, D, scale);
}
