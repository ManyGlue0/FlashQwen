# FlashQwen

**A from-scratch inference engine for Qwen4-35B-A3B on NVIDIA GPUs.** A Rust host and hand-written CUDA kernels,
built for this one model: the Gated DeltaNet layers, Qwen Sparse Attention, the 256-expert MoE, the n-gram
embedding (engram) and the MTP head each get their own fused, specialized kernels.

> **Status: work in progress.** Single-stream generation is correct (it matches llama.cpp as closely as llama.cpp's
> own batched and single-token runs match each other) and fast on an RTX 3090 with UD-IQ4_XS: **about 4,900 tok/s
> of prompt processing** (2,048-token prompt; ~3,800 tok/s at 8,192) and **about 165 tok/s of decoding**, steady
> over thousands of tokens of context. `serve` comes next. Built in the style of
> [InklingEngine](https://github.com/ManyGlue0/InklingEngine).

## Commands

```sh
flashqwen generate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "The three largest moons of Jupiter are" 64 [--ctx N]
flashqwen bench    Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf [--prompt N] [--gen N] [--ctx N] [--profile]   # prefill and decode speed
flashqwen validate Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf <refdump folder> [--batch]   # logits and per-layer tensors vs llama.cpp
flashqwen pcheck   Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf [--prompt N] [--gen N]   # batched prefill vs token-by-token steps
flashqwen inspect  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf                    # metadata, tensors, bytes per token
flashqwen tokenize Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf prompt.txt
flashqwen codectest Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf                   # GPU weight decoders vs CPU
flashqwen selftest                                                                # forward-pass kernels vs CPU
flashqwen kbench [CASE] | kbench mm [CASE]                                        # matvec / batched matmul kernel timings
```

`bench --prompt N` times the prefill of an N-token prose prompt; `validate --batch` runs the dump's tokens through
the batched prefill instead of single steps. `FLASHQWEN_UBATCH` sets the prefill chunk (default 1024 tokens;
halved automatically while its scratch does not fit).

Planned: `serve` (OpenAI-compatible, with the vision projector).

## How it is fast

A decoded token reads about 2.7 GB of weights; the RTX 3090's 936 GB/s puts the floor near 3 ms. FlashQwen is at
about 5.9 ms:

- The step runs as two CUDA graphs (about 750 kernels), with the token position in device memory so the graphs
  never change; the engram rows are gathered on the CPU between the two.
- Weight-format specific matvec kernels on q8_1 activations (one kernel per format, threads per row chosen by
  shape); Q8_0 is repacked at load so every group is 16-byte aligned; IQ4_XS decodes through a register lookup.
- Fusions: each hyper-connection mix in three kernels; the router computes routing in its last block and quantizes
  the MoE input; the shared expert runs as a ninth slot of the routed-expert kernels; the MoE sum and the pending
  residual combine fold into the next norm; the DeltaNet conv is the input projection's epilogue.
- Attention is split over the cells (flash decoding), so its cost barely grows with the context.
- The 10.7 GB engram table is read into RAM in the background after load (`FLASHQWEN_NO_WARM=1` leaves it to
  the OS cache), so its 16 random rows per token come from memory, not disk.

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

## License

MIT; see [LICENSE](LICENSE) and [NOTICE](NOTICE). FlashQwen is an independent project, not affiliated with or
endorsed by the Qwen team or Alibaba Cloud.
