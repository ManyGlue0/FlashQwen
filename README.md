# FlashQwen

**Fast inference for Qwen models on NVIDIA GPUs.** It serves an OpenAI-compatible API with reasoning, tool calls
and image input.

> FlashQwen is an independent project, not affiliated with or endorsed by the Qwen team or Alibaba Cloud.

## At a glance

RTX 3090 (24 GB), Qwen4-35B-A3B `UD-IQ4_XS`, Windows 11:

| | llama.cpp (b13083) | **FlashQwen** |
|---|--:|--:|
| Decode | 110 tok/s | **169 tok/s** |
| Prompt processing, 2K / 8K tokens | 2,661 / 2,830 tok/s | **4,887 / 3,641 tok/s** |
| Decode at 128K tokens of context | 81 tok/s | **150 tok/s** |
| Decode at 256K tokens of context | 68 tok/s | **126 tok/s** |
| With MTP speculative decoding | | **185–205 tok/s** |
| 4 parallel requests | | **358 tok/s** in total |

Both engines were measured on the same PC and in the same session: llama.cpp's official CUDA build with
`llama-bench -fa 1`, and `flashqwen bench` with MTP off. The KV cache is q8 in both, except FlashQwen at 256K,
which uses q6 to stay entirely on the GPU. q6 measures as good as f16 ([details](docs/PERFORMANCE.md)).

Context on one 24 GB card: 200K tokens with the default q8 KV cache, 256K with `--kv q6` and 340K with `--kv q4`.
The model itself supports up to 1M.

## Quick start

**1. Get FlashQwen.** Download the zip for Windows or Linux from the
[latest release](https://github.com/ManyGlue0/FlashQwen/releases/latest) and unzip it. You only need an NVIDIA
driver (R570 or newer). The zip has GPU code for every supported generation. You can also
[build it from source](#build-from-source).

**2. Get the model.** The zip includes `hfget`, a fast resumable downloader:

```sh
hfget unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/ mmproj-BF16.gguf --dir models
```

That is 20.5 GB of weights for the GPU, an 11.5 GB file that stays in system RAM, and the image encoder
(`mmproj-BF16.gguf`, optional).

**3. Run it.** Open a terminal in the unzipped folder (`.\flashqwen.exe` on Windows, `./flashqwen` on Linux):

```sh
# OpenAI-compatible server at http://127.0.0.1:8080/v1: point any OpenAI client or chat UI at it
flashqwen serve models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj models/mmproj-BF16.gguf

# a one-off generation in the terminal
flashqwen generate models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "The three largest moons of Jupiter are" 64

# how fast is it on your GPU?
flashqwen bench models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

## Supported models

| model | quant | from |
|---|---|---|
| Qwen4-35B-A3B | `UD-IQ4_XS` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

More quants and Qwen models are on the way.

## Requirements

- **GPU:** NVIDIA RTX 20xx or newer (compute capability 7.5+: RTX 20/30/40/50, T4, A10, A100, L4, L40, H100,
  B200). The whole model needs 24 GB. Smaller cards work with [CPU offload](#smaller-gpus).
- **OS:** Windows 10/11, or Linux with glibc 2.34+ (Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9 or newer). On WSL2,
  keep the model on the Linux file system: files under /mnt/c load several times slower.
- **RAM:** 32 GB. Part of the model (the 10.7 GB n-gram table) is read from system RAM.

## Server

`flashqwen serve` speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), streaming or
not:

- reasoning (`reasoning_content`, `reasoning_effort`), tool calls and structured output (`response_format`)
- image input with `--mmproj` (base64 `data:` URLs)
- prompt caching, so a conversation only processes its new tokens
- speculative decoding with the model's MTP head, on by default
- up to 8 requests at once with `--parallel N`
- `--ctx auto` uses the longest context that fits; `--kv q4` fits more

Only localhost can reach it by default. Any other `--host` needs `--api-key KEY`. All options are in
[docs/SERVER.md](docs/SERVER.md).

## Smaller GPUs

When the model doesn't fit in VRAM, FlashQwen keeps part of the experts in system RAM and runs them on the CPU.
This happens automatically (`--offload auto`). Measured on the 3090 with its memory capped, a Ryzen 9 5950X and
DDR4-3200:

| VRAM | prompt (8K) | decode |
|--:|--:|--:|
| 24 GB | 3,490 tok/s | 164 tok/s |
| 20 GB | 3,390 tok/s | 108 tok/s |
| 18 GB | 3,310 tok/s | 82 tok/s |
| 16 GB | 2,910 tok/s | 69 tok/s |
| 14 GB | 2,400 tok/s | 59 tok/s |

The CPU part needs free RAM: a 14 GB card is about the limit on a 32 GB PC. Details are in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md#cpu-offload).

## Build from source

Install the [CUDA Toolkit 12.8+](https://developer.nvidia.com/cuda-downloads) and [Rust](https://rustup.rs). On
Windows, also install the Visual Studio C++ Build Tools. Then:

```sh
git clone https://github.com/ManyGlue0/FlashQwen
cd FlashQwen
cargo install --locked --path crates/flashqwen-cli   # puts `flashqwen` in ~/.cargo/bin
cargo install --locked --path tools/hfget            # and `hfget`
```

The build compiles the kernels for the GPUs in your machine only (about a minute). More in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Documentation

- [docs/SERVER.md](docs/SERVER.md): every server and command-line option
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): speed by context length, speculative decoding, parallel requests,
  CPU offload, KV cache formats
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): building, testing, validating against llama.cpp, how it is fast
- [docs/MODEL.md](docs/MODEL.md): the Qwen4-35B-A3B forward pass

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
