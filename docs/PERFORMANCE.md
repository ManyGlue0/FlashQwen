# Performance

Measured on an RTX 3090 (24 GB, Windows 11, about 0.9 GB of VRAM taken by the desktop) with
Qwen4-35B-A3B UD-IQ4_XS (19.6 GB of weights), q8 KV cache unless noted. `flashqwen bench` prefills an N-token prose
prompt in one call, then times greedy decoding after it.

## Linux

Ubuntu 24.04 under WSL2 on the same PC gives the same logits as Windows (`validate`: identical KL and top-1 on
both paths) and the same speed in `bench` (4,790 tok/s prefill at 2,048 tokens, 162 tok/s decode). Two things cost
more there: reading a model from the Windows drives (/mnt/e: a 150 s load, and slower engram reads), and each
CPU offload handoff (a host node took ~620 us per offloaded layer against ~410 us on Windows).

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

Through `serve` without drafts (`--draft-n 0`), sampled decoding (temperature, top-k/top-p/min-p, penalties) runs at
154 to 165 tok/s on a short prompt: the sampler is one GPU kernel after the step (penalties, a candidate cut, a bitonic sort of up to 1,024
candidates, the draw), and only the token comes back. Sampling on the CPU from the logits read back
(`FLASHQWEN_CPU_SAMPLING=1`, and always with structured output) gives 125 to 131 tok/s.

### The decode step

A token step is ~750 kernels on IQ4_XS. Measured with Nsight Systems, the GPU is busy ~93% of the step; the step
reads ~2.7 GB (2.8 ms at the 3090's bandwidth) in ~5.2 ms of kernels, because a small kernel costs ~1.5-2 us beyond
its data whatever it does (launch, ramp-up, its chain of dependent loads). What helped (December 2026, IQ4_XS /
IQ1_S decode without drafts 172 -> 181 / 183 -> 213 tok/s, with drafts on prose 198 -> 218 / 234 -> 311):

- fewer launches where matrices share an input: attention q, k, v (one launch), the indexer's two projections, the
  DeltaNet beta / alpha rows inside the input projection's launch, the shared expert inside the routed experts'
  launch (all IQ formats, and on verify passes);
- loads that do not depend on the dot product issued before it (the DeltaNet conv's weights and history: 28.8 ->
  24.8 us per layer);
- between steps, the next token written by a kernel into host-mapped memory and read after a spinning sync,
  instead of a copy-engine transfer, which on Windows starts tens of microseconds late (137 -> ~60 us of idle GPU
  per step; the rest is the graph launch);
- short passes (verify, drafts): float projections with warps per weight row instead of a mostly empty tensor-core
  tile, and the drafts' vocabulary at 100,000 rows.

What did not: more blocks or threads per row for the hyper-connection kernels, prefetching the next kernel's weights
into L2 (the kernels are not waiting on DRAM: from L2 they take as long), one kernel for the whole mix with grid
barriers (slower: it chains every part's latencies), a block-wide top-k for the router, copy kernels for the
verify loop's device copies (its idle time is host round trips, not the copies).

## Quants

Every Unsloth quant from `UD-IQ1_S` to `UD-Q6_K_XL` and every AtomicChat quant from `AD-IQ1` to the `AD-Q4` builds
decodes with the same kernels: each weight format has its own GPU decoder (codecs.cuh) and AVX2 dot product for the
CPU offload path (cpu_moe.rs). AtomicChat's files have the same tensors as Unsloth's; they mix formats more finely
(gate and up of one layer's experts can differ, the n-gram table can be Q2_0). Measured on the RTX 3090, 5950X,
DDR4-3200, `flashqwen bench --prompt 2048 --gen 128` against `llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -p 2048 -n 128`
(b13083). The Unsloth files were on an NVMe SSD; the AtomicChat files on a hard disk, with the n-gram table read into
RAM before timing (`FLASHQWEN_WAIT_WARM=1`), and llama.cpp not measured (its table reads from that disk dominate):

| quant | GPU weights | n-gram table | CPU layers (FQ / llama.cpp) | llama.cpp pp / tg | FlashQwen pp / tg |
|---|--:|--:|--:|--:|--:|
| `UD-IQ1_S` | 9.5 GB | 11.5 GB | 0 / 0 | 2,243 / 110 | 4,826 / 210 |
| `UD-IQ2_M` | 14.7 GB | 11.5 GB | 0 / 0 | 2,848 / 111 | 4,851 / 187 |
| `UD-IQ4_XS` | 20.2 GB | 11.5 GB | 0 / 0 | 2,797 / 113 | 5,190 / 188 |
| `UD-Q4_K_XL` | 24.4 GB | 11.5 GB | 4 / 8 | 1,054 / 75 | 4,443 / 113 |
| `UD-Q5_K_M` | 26.8 GB | 15.4 GB | 7 / 12 | 658 / 61 | 4,119 / 83 |
| `UD-Q6_K_XL` | 29.9 GB | 21.8 GB | 11 / 16 | 512 / 51 | 2,984 / 59 |
| `AD-IQ1-PLE4-Mixed-v1` | 9.8 GB | 11.5 GB | 0 / – | | 4,655 / 200 |
| `AD-IQ2-Quality-v3` | 17.6 GB | 5.8 GB | 0 / – | | 4,767 / 192 |
| `AD-IQ2_XS` | 12.6 GB | 11.5 GB | 0 / – | | 4,409 / 178 |
| `AD-Q4-Quality` | 24.3 GB | 11.5 GB | 2 / – | | 4,388 / 133 |
| `AD-Q4_K_M-v2` | 26.4 GB | 11.5 GB | 5 / – | | 4,403 / 103 |

Each engine keeps as few layers' experts on the CPU as it can fit with a 4K context. llama.cpp's prefill drops
sharply once experts live in RAM; FlashQwen streams them to the GPU over PCIe for prompt chunks. Below 24 GB of
GPU weights decode tracks the bytes read per token; above, the CPU's share dominates (Q6_K: ~750 us per offloaded
layer, 16 threads).

All of these match llama.cpp's logits within the spread of equivalent summation orders (168-token prompt, top-1
agreement 155-166/168, KL mean 5e-3 to 2.3e-2, single-token and batched paths). The 2-bit `AD-IQ2_XS` spreads
wider, and so does llama.cpp against itself: its single-token and batched runs agree on 154/168 at KL 1.9e-2, and
FlashQwen lands at 151-155/168, KL 1.9e-2 to 2.5e-2. AD-IQ2_XS decodes slower than its size suggests: its DeltaNet
projections are Q6_K, and the IQ2_XS / IQ2_S expert kernels reach only about half the memory bandwidth (`kbench
formats`).

The n-gram table stays in system RAM and is read at random, a few rows per token: from a hard disk instead of the
page cache it costs 10-135 ms per token. When free RAM cannot hold it next to the offloaded experts, FlashQwen warns
and loads anyway.

## Speculative decoding (MTP)

The MTP head drafts tokens (`--draft-n N`, default 2 for `serve` and `generate`); one batched pass of the trunk
runs the next token with its drafts and keeps the drafts it agrees with. `flashqwen mtpcheck <model> --spec
--text T` measures greedy decoding; `--temp T` measures sampled decoding at the server's defaults (top_p 0.95,
top_k 20) against plain sampling. Chat prompts (thinking on), 800 to 1,200 tokens:

| decoding | prompt | 1 draft | 2 drafts | 3 drafts | plain |
|---|---|--:|--:|--:|--:|
| greedy | English | 178 tok/s (1.84 tokens/pass) | 200 tok/s (2.33) | — | 170–178 tok/s |
| greedy | Rust code | — | 205 tok/s (2.39) | — | 178 tok/s |
| greedy | Chinese | 179 tok/s (1.77) | 177 tok/s (2.15) | 158 tok/s (2.19) | 178 tok/s |
| sampled, T 1 | English | 172 tok/s (1.78) | 183 tok/s (2.35) | 172 tok/s (2.37) | 166 tok/s |
| sampled, T 0.6 | English | — | 176 tok/s (2.27) | — | 166 tok/s |

Through `serve` (defaults, 2 drafts) a 1,200-token answer decodes at 170 to 176 tok/s, where plain sampling gave
154 to 165. Sampled drafts are taken with their probability under the request's sampling rules and the first one
refused is replaced by a draw without it, so the output follows the same distribution as plain sampling (checked
by `selftest`).

A verify pass of 3 tokens takes about 9.5 ms against 5.85 ms for a single step. What makes it cheap:

- The pass and the head's draft passes run as CUDA graphs per kind and token count; the matvec kernels take up to
  8 token rows (each weight row read once for all of them); the hyper-connection mixes run the step's three fused
  kernels with a token grid dimension.
- Rollback without a re-run: the verify pass writes the recurrent state (DeltaNet state and convs, the PLE conv,
  the indexer key ring) after each of its first tokens to slots, and a rejected draft copies the slot back (one
  graph of copies, ~0.1 ms).
- The drafts are one graph: the head's rows, then its chained steps, each step's token and position passed on the
  GPU; the graph writes the next verify pass's tokens itself, and the first part of that pass (up to the engram
  layer) is queued right behind it. The CPU waits only for the drafts, in host-mapped memory, to gather their
  engram rows while that part runs. Before, each draft step was a round trip through the CPU, and the GPU idled
  ~4% of the decode; now ~1.7%.
- The drafts choose from the first 100,000 vocabulary rows while under 3% of the recent tokens fall outside them
  (English, code: ~0.6 ms less per pass), from all 248K otherwise (Chinese). With 65,536 rows English prose kept
  switching back to the whole vocabulary (191 tok/s on a 1,200-token essay; 203 with 100,000).

The head's weights take 0.6 GB: with `--ctx auto` the context goes from ~213K to ~152K tokens. `--draft-n 0`
leaves it unloaded.

The head has an attention layer of its own, with a cache of every position (960 bytes each with q6: about 9% of the
context's memory). `--draft-window N` makes it a ring of the last N positions: the KV store, the indexer's pooled
keys, the block scores and the cell selection take the position modulo N (the selection leaves out the block being
filled and the 8 cells a rejected verify pass may have written ahead). The tokens stay bit-identical (bitcheck at
5K, 40K and 60K tokens with windows of 16K and 32K); acceptance at 60K went from 60 of 72 drafts to 61 of 70.
`--ctx auto` gains 7% (180-184K to 197K tokens with 2 GB of VRAM taken by the desktop). After the server's prompt
cache rewinds a conversation past N tokens, the window's oldest cells can hold positions from the discarded turn
until they are written again: that costs acceptance, never correctness.

## Parallel streams

`--parallel N` decodes the next token of up to N sequences in one batched pass: the weights and the experts the
rows route to are read once for all of them, while each row's DeltaNet state, conv history, KV cache cells and
attention are its own stream's (a row table of stream and position per row). `flashqwen parcheck <model>
--parallel N --gen 128`:

| streams decoding | total | per stream |
|--:|--:|--:|
| 1 (single-stream step) | 170–180 tok/s | 170–180 tok/s |
| 1 (parallel pass, one row) | 139 tok/s | 139 tok/s |
| 2 | 228 tok/s | 114 tok/s |
| 4 | 358 tok/s | 89 tok/s |
| 5 | 408 tok/s | 82 tok/s |
| 8 | 483 tok/s | 60 tok/s |

Through `serve` with `--parallel 4`, 400-token greedy answers to 1, 2 and 4 concurrent requests: 173, 230 and 348
tok/s in total. A lone request takes the single-stream step (it is faster than a pass of one row).

`--ctx auto` with streams (q8 KV, no mmproj): 213K tokens with 1, 102K x 2, 46K x 4, 18K x 8. Each stream adds its
recurrent state and the prompt cache's snapshot of it, taken from the KV cache's room.

Numerics: a stream's tokens are the same decoded alone or beside 7 others (a row's sums never depend on the other
rows; the hyper-connection mix picks its threads per row from the shape alone for this). The parallel pass gives
the same logits bit for bit as the single-stream short pass; against the single-token step it differs as the
batched prefill does (KL mean 2.6e-2 over 128 tokens, against 2.5e-2 for the prefill), so greedy text from a
request may change after a few dozen tokens depending on whether it decoded alone or with others.

## CPU offload

`--offload` keeps the routed experts of some MoE layers in system RAM (pinned) and runs them on the CPU. With
`FLASHQWEN_VRAM_LIMIT` capping the 3090's memory (`bench --ctx 32768 --prompt 8192`; Ryzen 9 5950X, dual-channel
DDR4-3200; the desktop and other apps held 2.1 GB of VRAM, which the cap counts as on a real card of that size):

| VRAM | layers in RAM | on the CPU while decoding | prompt (8K) | decode |
|--:|--:|--:|--:|--:|
| 24 GB | 0 | 0 | 3,538 tok/s | 175 tok/s |
| 20 GB | 7 | 6 | 3,529 tok/s | 106 tok/s |
| 18 GB | 11 | 10 | 3,433 tok/s | 82 tok/s |
| 16 GB | 16 | 15 | 3,018 tok/s | 64 tok/s |
| 14 GB | 22 | 21 | 2,378 tok/s | 53 tok/s |

Offloading is the last resort of `--offload auto`. When the model and the requested context are a little too big,
the load first halves the prefill chunk (512 tokens: 250 MiB less scratch, ~8% slower prefill), then drops the MTP
head (0.6 GB, speculative decoding off), then both, and offloads only if none of these fits. On the 3090 with the
desktop holding 2 GB, `--ctx 200000` with the q6 cache was 175 MiB short: it used to put 2 layers in RAM (134 tok/s)
and now runs entirely on the GPU with 512-token chunks (167 tok/s).

Decode: an offloaded layer's 8 experts (IQ4_XS gate and up, Q4_K down: 13.6 MB) take ~410 us on 8 threads, about
30 GB/s against the 40 GB/s of a plain parallel read of the same bytes; the GPU's export of x and the experts, the
host node and the copy back add ~100 us. Each layer's dot products run in two phases (gate | up and the hidden
vector, then down), with the IQ4_XS, Q4_K, Q5_K and Q6_K rows decoded a super-block at a time (2.6x, 1.8x, 1.7x and 1.6x faster
than decoding each group of 32 on its own). The default is one thread per physical core, at most 16: on this
16-core CPU 16 threads beat 8 by 4-7% per offloaded layer. Pinning threads to cores made decoding 7x slower (the CUDA driver's
callback thread then competes with them). Software prefetching did not help. `bench` prints the CPU's share
(`CPU experts: ... ms per token`); `FLASHQWEN_CPU_DIAG=1` adds the phase times and the RAM's plain read speed.

Prefill: a chunk of more than 56 tokens copies each offloaded layer's experts (416 MiB, ~17 ms at PCIe 4.0 x16)
into one GPU staging buffer and runs the regular batched kernels on them (the same logits as without offload). The
copies run on a second stream, each as soon as the previous offloaded layer's expert products are done, so they
overlap the layers in between; with up to ~10 offloaded layers they are almost free. Chunks of up to 56 tokens run
the offloaded layers on the CPU instead (`FLASHQWEN_CPU_ROWS`): the crossover with 16 layers offloaded was ~56
tokens (a 16-token prompt: 164 tok/s on the CPU, 58 with the copies).

The staging buffer takes one offloaded layer's room in VRAM, so offloading n layers frees n - 1 layers' worth. It is
not idle while decoding: between prompts it holds the last offloaded layer's experts (a prompt stages that layer
last), and decode steps run that layer on the GPU from there. Only the other n - 1 run on the CPU (with 3 layers in
RAM on the 3090: 122 -> 134 tok/s; at a 16 GB cap: 55 -> 63 tok/s).

Quality: the CPU sums in another order than the GPU (same int8 products, same hidden quantization); against
llama.cpp's logits on reference/dumps/astro_seq the decode path gives KL 9.6e-3 with 8 layers offloaded and 1.34e-2
without, both within the run-to-run spread of equivalent summation orders.

## Images (vision encoder)

The mmproj is Qwen3-VL's vision transformer: 27 blocks of width 1,152 over 16x16 patches, with a 2x2 merger to the
model's 2,048-wide embeddings (one token per 32x32 pixels). It runs on the GPU in f32 activations with the BF16
weights through the tensor-core GEMM, and with a non-causal attention kernel (a thread per query, keys in shared
memory). `flashqwen visioncheck <mmproj> <image>` times it:

| image | resized to | tokens | encode |
|---|---|--:|--:|
| 640 x 480 | 640 x 480 | 300 | 66–71 ms (llama.cpp: 72 ms) |
| 2,400 x 1,800 | 1,696 x 1,248 | 2,067 | 937 ms |

Preprocessing (llama.cpp's resize rule and a PIL-style antialiased bicubic) takes 1.6 ms and 95 ms on the CPU, while
the request is prepared. The weights take 0.86 GB; the encoder's scratch (252 MB at the largest image) takes the
place of the prefill chunk's, which is freed while it runs, so `--ctx auto` only gives up the weights and 128 MiB.

**Accuracy.** Against a float64 NumPy implementation of the encoder (640 x 480 image), FlashQwen's embeddings are
off by 9.3e-4 (relative RMS; worst token cosine 0.9999) and llama.cpp's by 9.9e-2 (worst cosine 0.596): its patch
stage starts 7e-4 off and the error grows through the blocks. On the text after an image, FlashQwen's logits match
llama.cpp's with a mean KL of 0.022 over 119 positions (`visioncheck --model`, f16 KV); without the M-RoPE positions
it was 0.058. For scale, the two engines differ by a mean KL of 0.10 on a text-only prompt.

**Through `serve`.** A chat turn with the 640 x 480 image (334 tokens) is processed in 0.22 s, encoding included; a
2,101-token turn with the largest image in 2.0 s. The prompt cache keeps the image when the next request continues
the conversation; a request that changes the text after an image runs the image again, because the recurrent
state can only return to the end of the previous prompt.

## KV cache formats

The 11 sparse attention layers keep keys and values per position (2 KV heads of 256 channels each). DeltaNet layers
have a fixed-size state and no cache. `--kv K` or `--kv K:V` sets the format of both, or of keys and values apart
(`--k K` and `--v V` set one alone); the default is q6.

| format | layout per 256-channel row | bytes / position | context that fits (`--ctx auto`) |
|---|---|--:|--:|
| f16 | 256 halves | 22,528 | 114,688 |
| q8 | 256 int8 + 8 f16 scales (groups of 32) | 11,968 | 208,896 |
| q6 | 6-bit (4 + 2 bit planes) + 8 f16 scales | 9,152 | 270,336 |
| q4 | 4-bit, ggml q4_0-style scales + 8 f16 scales | 6,336 | 360,448 |

The bytes per position count K and V only. `--ctx auto` also budgets the indexer's pooled keys and the block scores
of a decode step and of a 128-row slice of a prompt chunk (about 1.4 KB per position) and leaves 976 MiB for the
scratch (1.1 GiB with `--mmproj`). It picks the longest multiple of 4,096 that fits in the VRAM free after the
weights, so the figures depend on what else uses the GPU (here the desktop took 2 GB; `--draft-n 0`, so without the
MTP head: with it, 77,824 / 151,552 / 180,224 / 249,856). The reserve has to hold the peak: a full 1,024-token
prefill chunk takes 503 MiB of scratch with the MTP head (448 without), and on Windows an allocation past the VRAM
does not fail but pages memory out to the host. With a reserve 256 MiB short of today's a long prompt pushed 64 MiB
out and decoding slowed by a fifth afterwards (133 against 154 tok/s); today's leaves about 230 MiB after a prompt
that fills the context.

Three things keep the context's share of the VRAM large. The token embeddings (333 MiB on `UD-IQ4_XS`) stay in
system RAM: the GPU reads one row per token over PCIe. A prompt chunk scores the indexer blocks 128 rows at a time
(all 1,024 at once took 1 KB per position, 256 MiB at 256K). And the chunk's DeltaNet, attention and engram buffers,
never live at once, share one region (304 MiB less). All three give bit-identical outputs (`bitcheck`).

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

**Choice:** q6 is the default. It measures on the noise floor like q8 and f16, costs nothing in decode speed, and
fits about a quarter more context than q8. q4 is for the longest contexts.
