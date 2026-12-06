# FlashQwen

**A from-scratch inference engine for Qwen4-35B-A3B on NVIDIA GPUs.** A Rust host and hand-written CUDA kernels,
built for this one model: the Gated DeltaNet layers, Qwen Sparse Attention, the 256-expert MoE, the n-gram
embedding (engram) and the MTP head each get their own fused, specialized kernels.

> **Status: early work in progress.** Nothing runs the model yet. Built in the style of
> [InklingEngine](https://github.com/ManyGlue0/InklingEngine).

## Planned commands

```sh
flashqwen generate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "The three largest moons of Jupiter are" 64
flashqwen bench    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --fill 0,8k,32k
flashqwen serve    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj mmproj-BF16.gguf
```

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
