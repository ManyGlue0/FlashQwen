# FlashQwen

**A from-scratch inference engine for Qwen4-35B-A3B on NVIDIA GPUs.** A Rust host and hand-written CUDA kernels,
built for this one model: the Gated DeltaNet layers, Qwen Sparse Attention, the 256-expert MoE, the n-gram
embedding (engram) and the MTP head each get their own fused, specialized kernels.

> **Status: early work in progress.** The first forward pass is written (a plain f32 reference path, one token at
> a time) and is being validated against llama.cpp; it is not fast yet. Built in the style of
> [InklingEngine](https://github.com/ManyGlue0/InklingEngine).

## Commands

```sh
flashqwen generate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "The three largest moons of Jupiter are" 64 [--ctx N]
flashqwen validate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf <refdump folder>   # logits and per-layer tensors vs llama.cpp
flashqwen inspect  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf                    # metadata, tensors, bytes per token
flashqwen tokenize Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf prompt.txt
flashqwen codectest Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf                   # GPU weight decoders vs CPU
flashqwen selftest                                                                # forward-pass kernels vs CPU
```

Planned: `bench` and `serve` (OpenAI-compatible, with the vision projector).

## Getting the model

The first target is Unsloth's `UD-IQ4_XS` ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)):
20.5 GB of weights that fit a 24 GB card, plus an 11.5 GB engram shard that stays in system RAM. The repository
includes `hfget`, a resumable parallel downloader:

```sh
cargo run --release -p hfget -- unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/ mmproj-BF16.gguf [--dir D] [--connections N]
```

It fetches byte ranges over several connections straight from the CDN, resumes an interrupted run, and checks each
file's SHA-256.

## Documentation

- [docs/MODEL.md](docs/MODEL.md): the forward pass the kernels implement (hyper-connections, Gated DeltaNet, Qwen
  Sparse Attention, the n-gram engram, MoE, MTP) and the bytes each decoded token reads.

## License

MIT; see [LICENSE](LICENSE) and [NOTICE](NOTICE). FlashQwen is an independent project, not affiliated with or
endorsed by the Qwen team or Alibaba Cloud.
