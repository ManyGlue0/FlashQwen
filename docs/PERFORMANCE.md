# Performance

Measured on an RTX 3090 (24 GB, Windows 11, about 0.9 GB of VRAM taken by the desktop) with
Qwen4-35B-A3B UD-IQ4_XS (19.9 GB of weights), q8 KV cache unless noted. `flashqwen bench` prefills an N-token prose
prompt in one call, then times greedy decoding after it.

## Speed

| context | prefill | decode |
|--:|--:|--:|
| 2,048 | 5,050 tok/s | 170 tok/s |
| 8,192 | 3,750 tok/s | 171 tok/s |
| 16,384 | 3,520 tok/s | 171 tok/s |
| 65,536 | 2,750 tok/s | 165 tok/s |
| 131,072 | 2,100 tok/s | 152 tok/s |

Decoding stays nearly flat with the context. Past the indexer's top-k (2,048 blocks of 4 tokens, 8,192 tokens) a
token attends to only 8,192 selected cells; what grows is the indexer's scoring of every block (a few hundred bytes per
block and layer) and the selection of the top 2,048 (a radix select in one 1024-thread block). Prefill slows
because every chunk scores and selects for each of its tokens.

Through `serve`, sampled decoding (temperature, top-k/top-p/min-p, penalties) runs at 154 to 165 tok/s on a short
prompt: the sampler is one GPU kernel after the step (penalties, a candidate cut, a bitonic sort of up to 1,024
candidates, the draw), and only the token comes back. Sampling on the CPU from the logits read back
(`FLASHQWEN_CPU_SAMPLING=1`, and always with structured output) gives 125 to 131 tok/s.

## KV cache formats

The 11 sparse attention layers keep keys and values per position (2 KV heads of 256 channels each). DeltaNet layers
have a fixed-size state and no cache. `--kv K` or `--kv K:V` sets the format of both, or of keys and values apart
(`--k K` and `--v V` set one alone); the default is q8.

| format | layout per 256-channel row | bytes / position | context that fits (`--ctx auto`) |
|---|---|--:|--:|
| f16 | 256 halves | 22,528 | 114,688 |
| q8 | 256 int8 + 8 f16 scales (groups of 32) | 11,968 | 204,800 |
| q6 | 6-bit (4 + 2 bit planes) + 8 f16 scales | 9,152 | 253,952 |
| q4 | 4-bit, ggml q4_0-style scales + 8 f16 scales | 6,336 | 323,584 |

The bytes per position count K and V only. `--ctx auto` also budgets the indexer's pooled keys and block scores
(about 2.4 KB per position) and leaves 1 GiB for the scratch. It picks the longest multiple of 4,096 that fits in the
VRAM free after the weights, so the figures above depend on what else uses the GPU.

### Quality

`flashqwen kvcheck <model> <text> --prompt 16384 --formats f16,q8,q6,q4` runs the same 16,384 tokens (this
repository's docs and source) through the prefill once per format. It reports the perplexity of the text and, against
f16 at every 16th position, the KL divergence of the next-token distribution and the top-1 agreement. Positions
before 8,192 attend to their whole prefix; later ones attend to the indexer's selection.

| format | perplexity | KL vs f16, < 8,192 | KL vs f16, ≥ 8,192 | top-1 agreement |
|---|--:|--:|--:|--:|
| f16 | 2.3117 | — | — | — |
| *f16, other kernel* | 2.3144 | 1.35e-2 | 5.6e-3 | 991 / 1020 |
| q8 | 2.3109 | 1.44e-2 | 7.2e-3 | 990 / 1020 |
| q6 | 2.3156 | 1.54e-2 | 5.9e-3 | 993 / 1020 |
| q4 | 2.3191 | 2.56e-2 | 1.18e-2 | 978 / 1020 |

The *f16, other kernel* row (`--formats f16,f16!`) is the noise floor. It runs f16 again with the other attention
kernel for the dense prefix, the same math summed in a different order. The model amplifies such rounding
differences: the indexer's top-k selection flips on near ties, and the effect carries through the DeltaNet states.
q8 and q6 sit on the noise floor; q4 is about twice the floor and adds 0.3% perplexity.

### Speed by format

16,384-token prompt, then 128 tokens of greedy decoding:

| format | prefill | decode |
|---|--:|--:|
| f16 | 3,741 tok/s | 172 tok/s |
| q8 | 3,520 tok/s | 171 tok/s |
| q6 | 3,479 tok/s | 171 tok/s |
| q4 | 3,560 tok/s | 172 tok/s |

Decoding reads only the selected cells, so its speed does not depend on the format. The prefill's flash attention
dequantizes every key and value tile, which costs 5 to 7%.

**Choice:** q8 is the default. Its quality equals f16, it doubles the context, and it costs nothing in decode
speed. q6 adds about a quarter more context at the same measured quality. q4 is for the longest contexts.
