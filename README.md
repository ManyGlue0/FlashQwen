# FlashQwen

**A from-scratch inference engine for Qwen4-35B-A3B on NVIDIA GPUs.** A Rust host and hand-written CUDA kernels,
built for this one model: the Gated DeltaNet layers, Qwen Sparse Attention, the 256-expert MoE, the n-gram
embedding (engram) and the MTP head each get their own fused, specialized kernels.

> **Status: work in progress.** Single-stream generation is correct (it matches llama.cpp as closely as llama.cpp's
> own batched and single-token runs match each other) and fast on an RTX 3090 with UD-IQ4_XS: **about 5,000 tok/s
> of prompt processing** (2,048-token prompt; ~3,750 tok/s at 8,192, ~2,100 at 131,072) and **about 170 tok/s of
> decoding**, nearly flat with the context (152 tok/s at 128K); **~185–205 tok/s with MTP speculative decoding** on
> English and code (greedy or sampled). Up to ~210K tokens of context fit with the default q8 KV cache (~150K with
> the MTP head loaded), ~340K with q4 ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)). `serve` runs an
> OpenAI-compatible server with tool calls, structured output, prompt caching and image input (the mmproj vision
> encoder: 70 ms for a 640x480 image) and decodes up to 8 requests at once (`--parallel N`: ~230 tok/s in total
> with 2 streams, ~350 with 4, ~480 with 8). Smaller GPUs keep some MoE layers' experts in system RAM and run them
> on the CPU (`--offload`: ~107 tok/s on a 20 GB card, ~70 on 16 GB, ~59 on 14 GB). Built in the style of
> [InklingEngine](https://github.com/ManyGlue0/InklingEngine).

## Install

Release zips for Windows and Linux (x86-64) hold `flashqwen`, the `hfget` downloader and these docs; unzip and run
from that folder (`.\flashqwen.exe` on Windows, `./flashqwen` on Linux). Each zip has a `.sha256` file next to it.

- **GPU:** NVIDIA, compute capability 7.5 or newer (RTX 20xx, 30xx, 40xx, 50xx; T4, A10, A100, L4, L40, H100, B200).
  The whole model needs a 24 GB card; smaller ones keep part of it in system RAM (see
  [CPU offload](#smaller-gpus-cpu-offload)). One binary carries the kernels of every architecture from sm_75 to
  sm_120.
- **Driver:** a recent NVIDIA driver with CUDA 12.8 or newer (R570+). No CUDA toolkit is needed to run.
- **OS:** Windows 10/11, or Linux with glibc 2.34+ (Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9 or newer). WSL2
  works; keep the model on the Linux file system there (files under /mnt/c or /mnt/e load several times slower).
- **RAM:** the 10.7 GB engram table is read from system RAM every token, so 32 GB is comfortable; CPU offload needs
  more.
- **CPU:** CPU offload uses AVX2 when the CPU has it (a scalar fallback otherwise).

Tested on an RTX 3090 under Windows 11 and Ubuntu 24.04 (WSL2): the same logits on both. Turing's code paths
(no int8 / bf16 MMA, no flash attention) were checked by running the sm_75 build on the 3090 through the driver's
PTX compiler with `FLASHQWEN_FORCE_CC=75`.

## Commands

```sh
flashqwen serve    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf [--ctx N|auto] [--host H] [--port P] [--api-key KEY]   # OpenAI API at /v1
flashqwen generate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "The three largest moons of Jupiter are" 64 [--ctx N]
flashqwen generate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "<prompt with <|image_pad|>>" 64 --mmproj mmproj-BF16.gguf --image photo.jpg
flashqwen bench    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf [--prompt N] [--gen N] [--ctx N] [--profile]   # prefill and decode speed
flashqwen validate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf <refdump folder> [--batch]   # logits and per-layer tensors vs llama.cpp
flashqwen pcheck   Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf [--prompt N] [--gen N]   # batched prefill vs token-by-token steps
flashqwen parcheck Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --parallel N [--gen N]   # parallel streams vs single, speed
flashqwen inspect  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf                    # metadata, tensors, bytes per token
flashqwen tokenize Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf prompt.txt
flashqwen codectest Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf                   # GPU weight decoders vs CPU
flashqwen selftest                                                                # forward-pass kernels vs CPU
flashqwen kbench [CASE] | kbench mm [CASE]                                        # matvec / batched matmul kernel timings
flashqwen visioncheck mmproj-BF16.gguf <image> [--ref DIR] [--model M]             # image encoder timing, vs llama.cpp
```

`bench --prompt N` times the prefill of an N-token prose prompt; `validate --batch` runs the dump's tokens through
the batched prefill instead of single steps. `FLASHQWEN_UBATCH` sets the prefill chunk (default 1024 tokens;
halved automatically while its scratch does not fit).

Every command that loads the model takes `--ctx N` or `--ctx auto` (the longest context that fits in the free
VRAM) and the KV cache format of the sparse attention layers: `--kv f16|q8|q6|q4` (default q8), `--kv K:V` for
keys and values apart, or `--k K` / `--v V` alone. q8 and q6 measure as good as f16; q4 adds 0.3% perplexity.
When the model and context do not fit, some MoE layers keep their experts in system RAM (`--offload`, below).
`flashqwen kvcheck <model> <text file> [--prompt N] [--formats f16,q8,q6,q4]` compares the formats on a text (see
[docs/PERFORMANCE.md](docs/PERFORMANCE.md)).

## Server

`flashqwen serve <model>` serves the OpenAI API on http://127.0.0.1:8080/v1: `/v1/chat/completions` and
`/v1/completions` (streaming or not), `/v1/models` and `/health`.

- **Chat template.** The prompt is rendered natively; it matches the GGUF's Jinja template byte for byte. Text in
  messages that looks like a control token (`<|im_start|>`, `<think>`, ...) stays plain text, so a message cannot
  forge a turn.
- **Reasoning.** The answer's reasoning comes back as `reasoning_content`. `reasoning_effort` (top level or in
  `chat_template_kwargs`) takes the template's values `xhigh`, `high`, `low` and `off`; any other value means the
  default, `high`. `chat_template_kwargs.enable_thinking: false` means `off`, and `preserve_thinking: false` drops
  the reasoning of earlier turns.
- **Tool calls.** `tools` and `tool_calls` work in both directions. Call arguments are typed from the tool's JSON
  schema (a `"2"` stays a string where the schema says string and becomes a number where it says integer), and tool
  results are put in the order of the calls.
- **Structured output.** `response_format` `json_schema` or `json_object`. The reasoning stays free; the answer is
  constrained with llguidance.
- **Reasoning budget and loop guard.** `--reasoning-budget N` (or `thinking_token_budget` per request) closes the
  reasoning after N tokens and the model answers. The loop guard also closes reasoning that starts repeating itself
  word for word (`--no-loop-guard` turns it off).
- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`,
  `repeat_penalty`, `seed` and `stop`. The defaults are the model's recommendation (temperature 1, top_p 0.95,
  top_k 20); `--temp`, `--top-p`, `--top-k`, `--min-p` and the penalty flags change them.
- **Prompt cache.** A request that continues the previous conversation reuses the tokens already processed
  (`usage.prompt_tokens_details.cached_tokens`). After each prompt the server snapshots the recurrent state, so a
  re-rendered earlier answer only costs its own tokens.
- **Queue.** Requests run one at a time in arrival order (up to 16 admitted), or up to N at once with
  `--parallel N` (below).
- **Parallel requests.** `--parallel N` (1 to 8) splits the context into N streams of equal size, as InklingEngine
  does: `--ctx 131072 --parallel 2` gives each request up to 65,536 tokens. Each stream has its own recurrent state
  and prompt cache; a request goes to the free stream whose cache covers most of its prompt (else the one used
  least recently), so a conversation keeps finding its cache. The requests decoding share one batched pass per
  token, which reads the weights and experts once for all of them: ~230 tok/s in total with 2 requests, ~350 with
  4, ~480 with 8 (a request decoding alone runs the regular single-stream step, ~170 tok/s). A new request's prompt
  is prefilled between two decode steps, so the others pause for it. MTP drafts are off with `--parallel`
  (`--draft-n` must be 0). `--ctx auto` leaves room for every stream's state: 102K tokens a stream with 2, 46K
  with 4, 18K with 8 (q8 KV cache).
- **Images.** With `--mmproj mmproj-BF16.gguf`, user messages take image parts (`image_url`, or `input_image`) as
  base64 `data:` URLs in PNG, JPEG, WebP, GIF or BMP; remote URLs are refused, so the server never fetches anything.
  An image is resized to between 8 and 2,116 tokens of 32x32 pixels (`--image-min-tokens`, `--image-max-tokens`),
  encoded on the GPU (70 ms at 640x480, 0.94 s at the largest size) and placed with the model's M-RoPE positions.
  The prompt cache reuses an image only when its pixels match. The encoder takes 0.86 GB of VRAM, which `--ctx auto`
  gives up from the context (~78K tokens with q8 and the MTP head, ~135K with `--kv q4`).
- **Speculative decoding.** The model's MTP head drafts 2 tokens per pass (`--draft-n N`, 0 to 4; 0 turns it off
  and gives its 0.6 GB back to the context). Sampled requests keep their exact distribution (speculative sampling);
  structured output decodes without drafts.
- **Log.** Each finished request prints a line with prompt and cached tokens, prefill and decode speed, the share
  of drafts accepted, and the finish reason; `--silent` turns it off.
- **Security.** On 127.0.0.1 (the default) no key is needed, but only requests addressed to localhost are answered,
  which blocks DNS rebinding. Any other `--host` needs `--api-key KEY` (or `FLASHQWEN_API_KEY`), or
  `--insecure-no-auth` to serve without one. CORS is off unless `--cors` is given. Request bodies are limited in
  size and read time.

`flashqwen render <request.json>` prints the prompt the server would render for a chat request body.

## Smaller GPUs: CPU offload

The routed experts are 16 of the model's 20 GB, and a token reads only 8 of a layer's 256. When the model and the
context do not fit in the free VRAM, the experts of some MoE layers stay in system RAM (pinned) and run on the CPU
(AVX2, 8 threads): a layer then costs one read of ~14 MB per token from RAM instead of 416 MiB of VRAM. The router,
the shared expert and everything else stay on the GPU; the CPU's part runs from a host node inside the step's CUDA
graph. During prompt processing a chunk of more than 56 tokens copies each offloaded layer's experts to the GPU
over PCIe instead, overlapped with the layers before it.

- `--offload auto` (the default) moves only as many layers as needed, spread over the depth. With `--ctx auto` it
  plans for a 32K context, and the context then takes what is left; with `--ctx N` it plans for N.
- `--offload off`, `--offload all` or `--offload N` (layers) force it.
- Offloading turns MTP drafts off (the head's 0.6 GB go to the model) and does not combine with `--parallel`.
- The load checks the free system RAM: the offloaded experts, the 10.7 GB engram table and 2 GB of headroom must
  fit, or it stops with a message. On a 32 GB PC that allows up to ~23 layers (a 14 GB card).

| VRAM | layers on the CPU | experts in RAM | prompt (8K) | decode |
|--:|--:|--:|--:|--:|
| 24 GB | 0 | - | 3,490 tok/s | 164 tok/s |
| 20 GB | 6 | 2.6 GB | 3,390 tok/s | 108 tok/s |
| 18 GB | 11 | 4.8 GB | 3,310 tok/s | 82 tok/s |
| 16 GB | 16 | 7.0 GB | 2,910 tok/s | 69 tok/s |
| 14 GB | 21 | 9.2 GB | 2,400 tok/s | 59 tok/s |

RTX 3090 with its memory capped by `FLASHQWEN_VRAM_LIMIT=<GiB>`, Ryzen 9 5950X, dual-channel DDR4-3200, 32K
context. A real smaller card is also a slower GPU, but most of the added time is the CPU's part, bound by the RAM's
bandwidth. `FLASHQWEN_CPU_THREADS` sets the CPU threads (default: the physical cores, at most 8; more ran slower).

## How it is fast

A decoded token reads about 2.7 GB of weights; the RTX 3090's 936 GB/s puts the floor near 3 ms. FlashQwen is at
about 5.85 ms (170 tok/s):

- The step runs as two CUDA graphs (about 750 kernels), with the token position in device memory so the graphs
  never change; the engram rows are gathered on the CPU between the two.
- Weight-format specific matvec kernels on q8_1 activations (one kernel per format, threads per row chosen by
  shape); Q8_0 is repacked at load so every group is 16-byte aligned; IQ4_XS decodes through a register lookup.
- Fusions: each hyper-connection mix in three kernels; the router computes routing in its last block and quantizes
  the MoE input; the shared expert runs as a ninth slot of the routed-expert kernels; the MoE sum and the pending
  residual combine fold into the next norm; the DeltaNet conv is the input projection's epilogue.
- Attention is split over the cells (flash decoding) and, past 8,192 tokens, reads only the indexer's 2,048
  selected blocks, picked by a parallel radix select, so its cost barely grows with the context.
- The 10.7 GB engram table is read into RAM in the background after load (`FLASHQWEN_NO_WARM=1` leaves it to
  the OS cache), so its 16 random rows per token come from memory, not disk.

With MTP drafts, one batched pass verifies the next token and its drafts (~9.5 ms for 3 tokens): matvec kernels
over up to 8 token rows, CUDA graphs per pass kind, rollback by copying the recurrent state saved after each token
instead of re-running, and drafts from the first 64K vocabulary rows while the text keeps to them
([docs/PERFORMANCE.md](docs/PERFORMANCE.md#speculative-decoding-mtp)).

The prompt runs in chunks of up to 1024 tokens, every projection as a matmul over the chunk:

- Quantized weights decode straight into int8 tensor-core MMAs (m16n8k32) against q8_1 activations, one kernel per
  format and tile width (8 to 128 tokens), split over K when the grid would not fill the GPU.
- The MoE groups the chunk's (token, slot) pairs by expert, so each expert's weights are read once per tile of
  its tokens; the shared expert rides along as one more slot.
- F32 / BF16 weights (router, indexer, engram projections) run as split-bf16 tensor-core MMAs (~2e-6 relative to
  f32).
- Attention runs as f16 tensor-core flash attention while every token sees its whole causal prefix (prompts up to
  the indexer's top-k, 8,192 tokens), per token over its selected cells beyond.
- The causal convs run in parallel over the chunk; the DeltaNet recurrence is a scan with its state in registers;
  the hyper-connection mixes fuse the pending residual combine, the norm and the q8_1 quantization.

## Getting the model

The first target is Unsloth's `UD-IQ4_XS` ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)):
20.5 GB of weights that fit a 24 GB card, plus an 11.5 GB engram shard that stays in system RAM. The repository
includes `hfget`, a resumable parallel downloader:

```sh
cargo run --release -p hfget -- unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/ mmproj-BF16.gguf [--dir D] [--connections N]
```

It fetches byte ranges over several connections straight from the CDN, resumes an interrupted run, and checks each
file's SHA-256.

## Building from source

Needs Rust 1.85+ and the CUDA toolkit 12.8+ (`nvcc`; found through `CUDA_PATH`, `NVCC` or the `PATH`). On Windows,
`nvcc` needs Visual Studio's C++ compiler (the Build Tools are enough; the build finds `cl.exe` itself); on Linux,
gcc 14 or older.

```sh
cargo build --release                 # kernels for the GPUs in this machine only (about a minute)
cargo test --release                  # unit tests (tokenizer, chat template, server, codecs, CPU kernels)
target/release/flashqwen selftest     # every kernel against a CPU reference
```

`FLASHQWEN_CUDA_ARCHS=75,80,86,89,90,100,120` builds the portable binary the release zips carry (PTX for the
newest architecture is added for GPUs after it; about 8 minutes). `python tools/package.py <target>/release
<version> <windows-x64|linux-x64> dist` makes the zip and its `.sha256`.

## Validating against llama.cpp

`tools/refdump` runs llama.cpp on a prompt and writes its tokens, logits and named intermediate tensors as `.npy`
files; `flashqwen validate` replays the tokens and reports, per position, the logit difference, the KL divergence and
top-1 agreement, then the worst error of every traced tensor (the first layer that goes wrong stands out).

```sh
refdump -m <model.gguf> -o dumps/jupiter -p "The three largest moons of Jupiter are" --kv f32 --seq
flashqwen validate <model.gguf> dumps/jupiter [--show linear_attn_out-0]
```

`--seq` decodes the prompt one token per call, the path FlashQwen takes (without it the prompt runs as one batch,
through llama.cpp's chunked tensor-core DeltaNet). The two llama.cpp modes differ from each other by about 4e-3
(relative) after the first layer and by a logit KL of up to 2e-2 over 7 tokens; FlashQwen sits within that band.

## Documentation

- [docs/MODEL.md](docs/MODEL.md): the forward pass the kernels implement (hyper-connections, Gated DeltaNet, Qwen
  Sparse Attention, the n-gram engram, MoE, MTP) and the bytes each decoded token reads.
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): speed by context length, speculative decoding, the image encoder, and
  the KV cache formats: memory, context that fits, quality against f16 and speed.

## License

MIT; see [LICENSE](LICENSE) and [NOTICE](NOTICE). FlashQwen is an independent project, not affiliated with or
endorsed by the Qwen team or Alibaba Cloud.
