# Qwen4-35B-A3B: the forward pass

What FlashQwen's kernels implement, written down from the reference (llama.cpp `src/models/qwen4exp.cpp` and the
ops it uses, at commit `527b671`) and checked against the metadata of Unsloth's `UD-IQ4_XS` GGUF. Tensor shapes are
in ggml order: `[in, out]` for a matrix, the first dimension contiguous. All math is in f32 unless noted.

## Shape

| | value | GGUF key (`qwen4exp.` prefix) |
|---|---|---|
| hidden size `D` | 2048 | `embedding_length` |
| layers | 40 trunk + 1 MTP (layer 40) | `block_count` = 41, `nextn_predict_layers` = 1 |
| vocabulary | 248,320 | rows of `token_embd` |
| layer types | `l % 4 == 3` is attention (QSA), the rest Gated DeltaNet | `recurrent_layers`, `full_attention_interval` = 4 |
| hyper-connection streams `HC` | 4, low rank `R` = 256 | `hyper_connection.count`, `hyper_connection.low_rank` |
| RMS norm eps | 1e-6 | `attention.layer_norm_rms_epsilon` |
| experts | 256 routed, top 8, + 1 shared, all of width 512 | `expert_count`, `expert_used_count`, `expert_*feed_forward_length` |
| attention | 16 Q heads, 2 KV heads, head dim 256 | `attention.head_count{,_kv}`, `attention.key_length` |
| RoPE | first 64 dims of each head, base 1e7, IMRoPE sections [11, 11, 10, 0] | `rope.*` |
| QSA indexer | 4 heads of 128, blocks of 4 cells, budget 2048 cells (512 blocks) | `attention.indexer.*`, `attention.compress_ratios` |
| DeltaNet | 16 QK heads, 32 V heads, head dim 128, conv kernel 4 | `ssm.*` |
| PLE (engram) | layer 1, 3-gram hash, 16 heads of 128, causal conv kernel 4 | `ple.*`, `embedding_length_per_layer_input` |

Every weight a layer reads is listed by `flashqwen inspect`; the fused tensors the converter writes are used as is:
`attn_qkv_gate` = `[qkv | z]`, `hc_*_down_inject` = `[down | inject]`, `ssm_beta_alpha` = `[beta | alpha]`.

## Notation

- `rms(x)` over a vector of length `n`: `x / sqrt(mean(x²) + eps)`. Norm weights are stored ready to multiply
  (the converter folded `1 + w` where the checkpoint had it).
- A *grouped* norm over `HC` streams normalizes each stream of `D` separately, then multiplies by an `[D, HC]` weight
  stored stream-major: element `(i, s)` at `s*D + i`.
- `σ` is the logistic sigmoid, `silu(x) = x σ(x)`, `softplus(x) = log(1 + eˣ)`.

## Residual stream: hyper-connections

There is no ordinary residual. Each token carries `HC = 4` streams `h[s]` of width `D` (8192 floats). At the start
every stream is the token embedding (`token_embd`, a row gather).

Before each token mixer and each MoE, a **mix** module reduces the streams to the block input and computes per-stream
injection weights (`norm`, `down`, `up`, `inject` are that module's weights):

```
xn[s]   = rms(h[s]) * norm[s]                  # grouped norm, xn is [HC*D]
lo      = silu(down · xn / HC)                  # [R]     (down: [HC*D, R])
inject  = (inject · xn) / HC                    # [HC]    (rows R..R+HC of the fused down_inject matrix)
gate    = up · lo                               # [HC*D]  (up: [R, HC*D])
x       = mean_s( xn[s] * σ(gate[s]) )          # [D], the block input
```

After the block computes `y` (a `[D]` vector), the **combine** step adds it to every stream with its own weight:

```
h[s] += y * 2σ(inject[s])
```

Per layer `l` (trunk layers 0..39):

```
if l == 1:  h = ple(h)                          # the n-gram embedding, see below
x, inj = mix(h, hc_attn_*);   h = combine(h, mixer(x), inj)      # mixer = DeltaNet or QSA attention
x, inj = mix(h, hc_ffn_*);    h = combine(h, moe(x), inj)
```

After the last layer the **output mix** (`output_hc_norm`, `output_hc_down`, `output_hc_up`, no inject) produces the
final `[D]` vector, and `output.weight` gives the logits. There is no separate output norm. The MTP head reads the
full `[HC*D]` residual from before this mix.

## MoE (every layer)

```
p        = softmax(ffn_gate_inp · x)            # [256], router weights are F32
top      = the 8 largest p;  w = p[top] / sum(p[top])          # renormalized, no extra scale
moe      = Σ_e w_e · down_e( silu(gate_e · x) * (up_e · x) )
shared   = σ(ffn_gate_inp_shexp · x) · down_sh( silu(gate_sh · x) * (up_sh · x) )
y        = moe + shared
```

Expert weights are `[D, 512, 256]` (`gate`, `up`) and `[512, D, 256]` (`down`).

## Gated DeltaNet layers (30 of the 40)

```
qkvz  = attn_qkv_gate · x                       # [12288]: qkv [0, 8192) and z [8192, 12288)
ba    = ssm_beta_alpha · x                      # [64]: beta [0, 32), alpha [32, 64)
c     = silu(causal_conv(qkv))                  # depthwise over 8192 channels, kernel 4 (ssm_conv1d [4, 8192])
q     = c[0, 2048)       as 16 heads of 128,  l2-normalized per head
k     = c[2048, 4096)    as 16 heads of 128,  l2-normalized per head
v     = c[4096, 8192)    as 32 heads of 128
beta  = σ(ba[0, 32))
g     = softplus(ba[32, 64) + ssm_dt.bias) * ssm_a          # ssm_a is stored as -exp(A_log): g < 0
```

`l2(x) = x / sqrt(sum(x²) + eps)` (the reference computes it as an RMS norm with `eps / n`, scaled by `1/sqrt(n)`).
The causal conv keeps the last 3 inputs per channel as state: `c[t] = Σ_k w[k] · qkv[t - 3 + k]`.

V head `h` (0..31) uses QK head `h % 16`. Each V head keeps a state `S` of 128×128 (f32), updated per token:

```
S      = S · exp(g_h)
delta  = (v_h - Sᵀ k) · beta_h                  # [128]
S      = S + k ⊗ delta                          # S[i][j] += k[i] · delta[j]
o_h    = (Sᵀ q) / sqrt(128)
```

Output: `rms(o_h) * ssm_norm` per head (weight `[128]`), times `σ(z_h)` (a sigmoid, where Qwen3.5 had silu), then
`ssm_out` (`[4096, D]`).

State per layer and sequence: 32 × 128 × 128 f32 (2 MiB) plus the conv window of 3 × 8192.

## Attention layers: Qwen Sparse Attention (layers 3, 7, ..., 39, and the MTP layer)

Projections:

```
qg   = attn_q · x                               # [8192]: per head h, q = [512h, 512h+256), gate = [512h+256, 512h+512)
k    = attn_k · x,  v = attn_v · x              # 2 heads of 256 each
q_h  = rope(rms(q_h) * attn_q_norm);   k_j = rope(rms(k_j) * attn_k_norm)
```

`rope` rotates the first 64 dims of a head NeoX-style: pairs `(i, i+32)` for `i < 32`, angle `pos · 1e7^(-2i/64)`.
For text every IMRoPE section reads the same position, so this is exact; image tokens use the 4 position components.

**Block index.** Each attention layer has its own indexer:

```
kr     = indexer.k_proj · x                     # [128] raw indexer key, cached per cell (BF16 weights)
qi_h   = rope(rms(qi_h) * indexer.q_norm)       # qi = indexer.q_proj · x, 4 heads of 128
```

A sequence's cells are grouped in order into blocks of 4: cells `4b..4b+3` form block `b`. When a block is complete
its pooled key is computed once and cached: `kb = rope_at(pos of its first cell, rms(mean of its 4 raw keys) *
indexer.k_norm)`. A token at rank `r` (its index in the sequence) sees the complete blocks `b < (r+1)/4`, which
includes the block it completes itself, and the **tail**: the last `(r+1) % 4` cells (itself and the cells after
the last complete block). Each visible block is scored

```
score_b = Σ_h relu(qi_h · kb) / sqrt(128)
```

and the token attends, with ordinary softmax attention scaled by `1/sqrt(256)`, to the cells of its top 512 blocks
plus its tail. With 512 or fewer visible blocks (2048 tokens of context) that is every earlier cell: the layer is
plain causal attention until the context passes 2048 tokens. Q head `h` reads KV head `h / 8`.

Output: `attn * σ(gate)` per head, then `attn_output` (`[4096, D]`).

Cached per cell and attention layer: K and V (2 × 256 each) and the indexer's raw key and pooled key (128 each).

## PLE: the n-gram hash embedding (layer 1)

Each token gathers 16 rows of 128 from `per_layer_token_embd` (the engram, the second GGUF part, about 160 M rows),
which form a `[2048]` vector `e`. Rows are hashed from the token and its predecessors, on the host:

```
ctx[0] = token,  ctx[1] = previous token,  ctx[2] = the one before   # missing or after an EOS: EOS (248044)
for n in 2..3:                                 # bigram heads 0..7, trigram heads 8..15
    m = (ctx[0]·M[0]) ^ ... ^ (ctx[n-1]·M[n-1])                     # u64 wrapping multiply, M = ple.layer_multipliers
    for g in 0..8:  h = (n-2)·8 + g;   row[h] = m % ple.head_vocab_sizes[h] + ple.head_offsets[h]
```

An EOS in the window cuts everything at and before it (the token's own EOS does not cut). Image positions hash the
image token id (248056). Then, with `h` the `[HC*D]` residual entering layer 1:

```
key    = rms(ple_key · e) * ple_norm_key          # grouped over HC: ple_key is [D, HC*D]
query  = rms(h) * ple_norm_query                  # grouped
s[s]   = (key[s] · query[s]) / sqrt(D)            # one score per stream
gate   = σ(sign(s) · sqrt(max(|s|, 1e-6)))
gv[s]  = (ple_value · e) * gate[s]                # ple_value is [D, D]
u      = rms(gv) * ple_norm_conv                  # grouped
conv   = silu(dilated_causal_conv(u))             # per channel of HC*D: Σ_k w[k] · u[t - (3-k)·3], w = ple_conv1d [4, 8192]
h      = h + gv + conv
```

The conv is dilated by the n-gram size (3), so its state is the last 9 values of `u` per channel.

## MTP head (layer 40)

One QSA block that predicts the token after next. With `e` the embedding of the token just sampled and `H` the
`[HC*D]` trunk residual of the previous position (before the output mix):

```
hn  = rms(H) * nextn.hnorm                       # one norm over all 8192 values
en  = rms(e) * nextn.enorm
h[s] = nextn.eh_proj · [en ; hn[s]]              # per stream, eh_proj is [2D, D]
h   = combine(h, qsa(mix(h, hc_attn_*)));  h = combine(h, moe(mix(h, hc_ffn_*)))
logits = output · mix(h, nextn.hc_head_*)        # the shared output matrix
```

Its residual `h` is the `H` of the next draft step. The layer has its own KV and index cache.

## Bytes read per decoded token (UD-IQ4_XS)

As `flashqwen inspect` computes them (MB = 10⁶ bytes; the MTP layer only counts when drafting):

| part | total |
|---|---|
| DeltaNet layers, dense part: qkv+z (Q5_K), out (Q8_0), shared expert, HC (Q8_0/Q6_K), router (F32) | 1241 MB |
| routed experts: 8/256 of gate+up (IQ4_XS) and down (Q4_K) | 545 MB |
| QSA layers, dense part: q, k, v, o (Q8_0), indexer (BF16), shared expert, HC, router | 451 MB |
| output (Q6_K) and output mix | 422 MB |
| **total** | **2659 MB → roofline 333 tok/s at the 3090's measured 885 GB/s** |

Unlike most MoE models the dense part dominates: 30 DeltaNet projections and 80 hyper-connection matrices cost more
than the experts. The routers are F32 (80 MB per token in all) and can be narrowed at load.
