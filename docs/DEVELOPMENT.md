# Development

## Building

Needs Rust 1.85+ and the CUDA toolkit 12.8+ (`nvcc`, found through `CUDA_PATH`, `NVCC` or the `PATH`). On Windows,
`nvcc` needs Visual Studio's C++ compiler (the Build Tools are enough; the build finds `cl.exe` itself). On Linux,
it needs gcc 14 or older.

```sh
cargo build --release                 # kernels for the GPUs in this machine only (about a minute)
cargo test --release                  # unit tests (tokenizer, chat template, server, codecs, CPU kernels)
target/release/flashqwen selftest     # every kernel against a CPU reference
```

`FLASHQWEN_CUDA_ARCHS=75,80,86,89,90,100,120` builds the portable binary that the release zips carry (about 8
minutes). It includes PTX for the newest architecture so that later GPUs can still run it. `python tools/package.py
<target>/release <version> <windows-x64|linux-x64> dist` makes the zip and its `.sha256`.

Tested on an RTX 3090 under Windows 11 and Ubuntu 24.04 (WSL2), which give the same logits. Turing's code paths
(no int8 or bf16 MMA, no flash attention) were checked by running the sm_75 build on the 3090 through the driver's
PTX compiler with `FLASHQWEN_FORCE_CC=75`.

## Diagnostic commands

```sh
flashqwen bench    <model> [--prompt N] [--gen N] [--ctx N] [--profile]   # prefill and decode speed
flashqwen validate <model> <refdump folder> [--batch]                     # logits and per-layer tensors vs llama.cpp
flashqwen pcheck   <model> [--prompt N] [--gen N]                         # batched prefill vs token-by-token steps
flashqwen parcheck <model> --parallel N [--gen N]                         # parallel streams vs single, speed
flashqwen bitcheck <model> <text file> [--prompts N,N] [--gen N]           # output fingerprints: diff two builds for bit-identical results
flashqwen mtpcheck <model> [--spec] [--text FILE]                         # MTP draft acceptance and speed
flashqwen kvcheck  <model> <text file> [--prompt N] [--formats f16,q8,q6,q4]   # KV cache formats compared
flashqwen inspect  <model>                                                # metadata, tensors, bytes per token
flashqwen tokenize <model> prompt.txt
flashqwen codectest <model>                                               # GPU weight decoders vs CPU
flashqwen selftest                                                        # forward-pass kernels vs CPU
flashqwen kbench [CASE] | kbench mm [CASE]                                # matvec and batched matmul kernel timings
flashqwen kbench hc                                                       # hyper-connection mix kernels (A/B: _x variants)
flashqwen visioncheck mmproj-BF16.gguf <image> [--ref DIR] [--model M]   # image encoder timing, vs llama.cpp
```

`bench --prompt N` times the prefill of an N-token prose prompt, and `validate --batch` runs the dump's tokens
through the batched prefill instead of single steps.

Environment variables:

| variable | effect |
|---|---|
| `FLASHQWEN_UBATCH` | prefill chunk size (default 1024 tokens; halved automatically while its scratch does not fit) |
| `FLASHQWEN_VRAM_LIMIT`, `FLASHQWEN_RAM_LIMIT` | pretend the GPU or the PC has this many GiB (to test CPU offload) |
| `FLASHQWEN_CPU_THREADS` | CPU offload threads (default: the physical cores, at most 16) |
| `FLASHQWEN_CPU_ROWS` | prefill chunks up to this many tokens run offloaded layers on the CPU (default 56) |
| `FLASHQWEN_CPU_DIAG` | print CPU offload phase times and the RAM's read speed |
| `FLASHQWEN_NO_WARM` | do not read the engram table into RAM after load |
| `FLASHQWEN_WAIT_WARM` | wait for that read before running (benchmarks: rows read from the disk skew the first ~2,000 tokens) |
| `FLASHQWEN_SPEC_TIMES` | print where a speculative pass's time goes (syncs between the parts, so slower overall) |
| `FLASHQWEN_SPEC_HOST` | run the draft steps one by one from the CPU, as before the chained drafts (A/B) |
| `FLASHQWEN_FORCE_CC` | run as if the GPU had this compute capability (e.g. `75`) |

## Validating against llama.cpp

`tools/refdump` runs llama.cpp on a prompt and writes its tokens, logits and named intermediate tensors as `.npy`
files. `flashqwen validate` replays the tokens and reports, for each position, the logit difference, the KL
divergence and top-1 agreement, then the worst error of every traced tensor. The first layer that goes wrong
stands out.

```sh
refdump -m <model.gguf> -o dumps/jupiter -p "The three largest moons of Jupiter are" --kv f32 --seq
flashqwen validate <model.gguf> dumps/jupiter [--show linear_attn_out-0]
```

`--seq` decodes the prompt one token per call, which is the path FlashQwen takes. Without it the prompt runs as one
batch through llama.cpp's chunked tensor-core DeltaNet. llama.cpp's two modes differ from each other by about 4e-3
(relative) after the first layer and by a logit KL of up to 2e-2 over 7 tokens. FlashQwen stays within that range.

## How it is fast

A decoded token reads about 2.7 GB of weights. The RTX 3090's 936 GB/s puts the floor near 3 ms, and FlashQwen
takes about 5.85 ms (170 tok/s):

- The step runs as two CUDA graphs (about 750 kernels). The token position lives in device memory, so the graphs
  never change. The engram rows are gathered on the CPU between the two graphs.
- Matvec kernels specific to each weight format run on q8_1 activations, with threads per row chosen by shape. Q8_0
  is repacked at load so that every group is 16-byte aligned, and IQ4_XS decodes through a register lookup.
- Fusions:
  - Each hyper-connection mix runs in three kernels.
  - The router computes routing in its last block and quantizes the MoE input.
  - The shared expert runs as a ninth slot of the routed-expert kernels.
  - The MoE sum and the pending residual combine fold into the next norm.
  - The DeltaNet conv is the input projection's epilogue.
- Attention is split over the cells (flash decoding). Past 8,192 tokens it reads only the indexer's 2,048 selected
  blocks, picked by a parallel radix select, so its cost barely grows with the context.
- The 10.7 GB engram table is read into RAM in the background after load, so its 16 random rows per token come from
  memory, not disk.

With MTP drafts, one batched pass verifies the next token and its drafts (~9.5 ms for 3 tokens). It uses:

- matvec kernels over up to 8 token rows;
- one CUDA graph per pass kind;
- rollback by copying the recurrent state saved after each token instead of re-running;
- drafts from the first 64K vocabulary rows while the text keeps to them.

The prompt runs in chunks of up to 1024 tokens, with every projection as a matmul over the chunk:

- Quantized weights decode straight into int8 tensor-core MMAs (m16n8k32) against q8_1 activations. There is one
  kernel per format and tile width (8 to 128 tokens), split over K when the grid would not fill the GPU.
- The MoE groups the chunk's (token, slot) pairs by expert, so each expert's weights are read once per tile of its
  tokens.
- F32 and BF16 weights (router, indexer, engram projections) run as split-bf16 tensor-core MMAs (~2e-6 relative to
  f32).
- Attention runs as f16 tensor-core flash attention while every token sees its whole causal prefix (up to 8,192
  tokens), and over each token's selected cells beyond that.
- The causal convs run in parallel over the chunk, and the DeltaNet recurrence is a scan with its state in
  registers.

CPU offload, parallel streams and the image encoder are described in [PERFORMANCE.md](PERFORMANCE.md), and the
forward pass itself in [MODEL.md](MODEL.md).
