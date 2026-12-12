# FlashQwen

**Fast inference for Qwen models on NVIDIA GPUs.** It serves an OpenAI-compatible API with reasoning, tool calls
and image input.

> FlashQwen is an independent project, not affiliated with or endorsed by the Qwen team or Alibaba Cloud.

![FlashQwen answering a coding question through its OpenAI-compatible server at 209 tok/s](docs/screenshot.png)

## At a glance

RTX 3090 (24 GB), Qwen4-35B-A3B `UD-IQ4_XS`, Windows 11:

| | llama.cpp (b13083) | **FlashQwen** |
|---|--:|--:|
| Decode | 110 tok/s | **188 tok/s** |
| Prompt processing, 2K / 8K tokens | 2,661 / 2,830 tok/s | **5,190 / 3,760 tok/s** |
| Decode at 128K tokens of context | 81 tok/s | **166 tok/s** |
| Decode at 256K tokens of context | 68 tok/s | **132 tok/s** |
| With MTP speculative decoding | | **240–250 tok/s** |
| 4 parallel requests | | **409 tok/s** in total |

Both engines were measured on the same PC: llama.cpp's official CUDA build with `llama-bench -fa 1`, and
`flashqwen bench` with MTP off (the MTP row: greedy chat answers of 1,000 tokens). The KV cache is q8 in both,
except FlashQwen at 256K, which uses q6 to stay entirely on the GPU. q6 measures as good as f16
([details](docs/PERFORMANCE.md)).

Context on one 24 GB card (`--ctx auto`, with the desktop holding 2 GB of VRAM): 270K tokens with the default q6 KV
cache, 209K with `--kv q8` and 360K with `--kv q4`. With speculative decoding on (the default for `serve`) the MTP head
takes its share: 180K, 152K and 250K, or about 7% more with `--draft-window 32768`. The model itself supports up to
1M.

## Quick start

**1. Get FlashQwen.** Download the zip for Windows or Linux from the
[latest release](https://github.com/ManyGlue0/FlashQwen/releases/latest) and unzip it. You only need an NVIDIA
driver (R570 or newer). The zip has GPU code for every supported generation. You can also
[build it from source](#build-from-source).

**2. Get the model.** Open a terminal in the unzipped folder. The zip includes `hfget`, a fast resumable
downloader (`.\hfget.exe` on Windows, `./hfget` on Linux):

```sh
hfget unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/ mmproj-BF16.gguf --dir models
```

That is 20.2 GB of weights for the GPU, an 11.5 GB file that stays in system RAM, and the image encoder
(`mmproj-BF16.gguf`, optional).

**3. Run it.** In the same folder (`.\flashqwen.exe` on Windows, `./flashqwen` on Linux):

```sh
# OpenAI-compatible server at http://127.0.0.1:8080/v1: point any OpenAI client or chat UI at it
flashqwen serve models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj models/mmproj-BF16.gguf

# a one-off generation in the terminal
flashqwen generate models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "The three largest moons of Jupiter are" 64

# how fast is it on your GPU?
flashqwen bench models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --prompt 2048
```

## Supported models

**Qwen4-35B-A3B**, every Unsloth quant from `UD-IQ1_S` to `UD-Q6_K_XL`
([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)). To use another quant, put its
folder name in place of `UD-IQ4_XS` in the commands above. Measured on the RTX 3090 (prompt 2K / decode):

| quant | download | on a 24 GB GPU | llama.cpp | **FlashQwen** |
|---|--:|---|--:|--:|
| `UD-IQ1_S` | 21 GB | all on the GPU | 2,243 / 110 tok/s | **4,826 / 210 tok/s** |
| `UD-IQ2_M` | 27 GB | all on the GPU | 2,848 / 111 tok/s | **4,851 / 187 tok/s** |
| `UD-IQ4_XS` | 32 GB | all on the GPU | 2,797 / 113 tok/s | **5,190 / 188 tok/s** |
| `UD-Q4_K_XL` | 36 GB | 4 of 40 layers' experts on the CPU | 1,054 / 75 tok/s | **4,443 / 113 tok/s** |
| `UD-Q5_K_M` | 42 GB | 7 on the CPU | 658 / 61 tok/s | **4,119 / 83 tok/s** |
| `UD-Q6_K_XL` | 52 GB | 11 on the CPU | 512 / 51 tok/s | **2,984 / 59 tok/s** |

The quants in between work too. Up to `UD-Q4_K_S` the model fits entirely on a 24 GB card. Bigger ones keep part
of the experts in system RAM ([CPU offload](#smaller-gpus), automatic); llama.cpp was given as few CPU layers as
it could fit (8, 12 and 16). `Q8_0`, `UD-Q8_K_XL` and `BF16` are not supported. More Qwen models are on the way.

## Requirements

- **GPU:** NVIDIA RTX 20xx or newer (compute capability 7.5+: RTX 20/30/40/50, T4, A10, A100, L4, L40, H100,
  B200). The whole model needs 24 GB. Smaller cards work with [CPU offload](#smaller-gpus).
- **OS:** Windows 10/11, or Linux with glibc 2.34+ (Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9 or newer). On WSL2,
  keep the model on the Linux file system: files under /mnt/c load several times slower.
- **RAM:** 32 GB. Part of the model (the n-gram table: 11.5 GB up to `UD-Q4_K_XL`, 15.4 GB for Q5, 21.8 GB for Q6) is
  read from system RAM.
- **Disk:** keep the model on an SSD. Every token reads the n-gram table at random, and a hard disk makes decoding
  many times slower until the table is cached in RAM.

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
DDR4-3200, with the desktop and other apps holding 2 GB of VRAM:

| VRAM | prompt (8K) | decode |
|--:|--:|--:|
| 24 GB | 3,538 tok/s | 175 tok/s |
| 20 GB | 3,529 tok/s | 106 tok/s |
| 18 GB | 3,433 tok/s | 82 tok/s |
| 16 GB | 3,018 tok/s | 64 tok/s |
| 14 GB | 2,378 tok/s | 53 tok/s |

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

## Credits

- [InklingEngine](https://github.com/ManyGlue0/InklingEngine) (MIT): FlashQwen started from its GGUF reader, CUDA
  runtime layer, build script and other host and kernel code.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT): the correctness reference FlashQwen's logits are
  checked against, the GGUF format and quantization layouts, and the IQ codebook tables.
- [Qwen](https://huggingface.co/Qwen) for the model, and [Unsloth](https://huggingface.co/unsloth) for the GGUF
  quantizations.
- [llguidance](https://github.com/guidance-ai/llguidance) (MIT) for structured output.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
