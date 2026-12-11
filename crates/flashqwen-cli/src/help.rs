//! The help pages: a short overview (`flashqwen`, `--help`), one page per command (`flashqwen <command> --help`,
//! `flashqwen help <command>`) and the developer tools (`flashqwen help dev`).

const MODEL: &str = "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";

pub fn main_page() -> String {
    format!(
        "\
FlashQwen {ver} - fast Qwen inference on NVIDIA GPUs

Usage: flashqwen <command> <model.gguf> [options]

Commands:
  serve      Run an OpenAI-compatible server at http://127.0.0.1:8080/v1
  generate   Continue a prompt in the terminal
  bench      Measure prompt and decode speed on your GPU

Examples:
  flashqwen serve    <model.gguf>
  flashqwen generate <model.gguf> \"The three largest moons of Jupiter are\"
  flashqwen bench    <model.gguf> --prompt 2048

<model.gguf> is the model's first file, for example
  {MODEL}

More help:
  flashqwen <command> --help   options of a command
  flashqwen help dev           developer tools (validation, kernel tests)
",
        ver = env!("CARGO_PKG_VERSION")
    )
}

/// Options shared by every command that loads the model.
const MEMORY: &str = "\
Memory:
  --ctx N|auto         context length in tokens
  --kv TYPE            KV cache format: f16, q8, q6 (default) or q4; smaller fits more context
  --offload MODE       auto (default), off, all or a number of layers: experts kept in system
                       RAM and run on the CPU when the model does not fit in VRAM
";

pub fn command_page(cmd: &str) -> Option<String> {
    Some(match cmd {
        "serve" => format!(
            "\
Usage: flashqwen serve <model.gguf> [options]

Runs an OpenAI-compatible API (chat/completions, completions, models) at
http://127.0.0.1:8080/v1. Point any OpenAI client or chat UI at it.

Common:
  --mmproj FILE        image encoder (mmproj-BF16.gguf), enables image input
  --parallel N         answer up to N requests at once, 1 to 8 (default 1)
  --port P             port (default 8080)

{MEMORY}  --draft-n N          speculative tokens per step, 0 to 4 (default 2, 0 turns it off)
  --draft-window N     the draft head sees only the last N tokens: ~9% more context

Network (by default only this PC can connect):
  --host H             address to listen on, e.g. 0.0.0.0 for the local network
  --api-key KEY        required with any other --host (or set FLASHQWEN_API_KEY)
  --insecure-no-auth   allow another --host without a key
  --cors               allow browser apps from other sites
  --model-id NAME      model name shown by /v1/models

Default sampling (each request can override it):
  --temp T             --top-p P   --top-k K   --min-p P
  --presence-penalty P --repeat-penalty R   --repeat-last-n N
  --reasoning-budget N stop reasoning after N tokens
  --no-loop-guard      don't cut reasoning that repeats itself

Other:
  --image-min-tokens N, --image-max-tokens N   tokens per image (default 8 to 2116)
  --silent             don't print a line per request

Example:
  flashqwen serve <model.gguf> --mmproj models/mmproj-BF16.gguf

All details: docs/SERVER.md
"
        ),
        "generate" => format!(
            "\
Usage: flashqwen generate <model.gguf> <prompt> [max_tokens] [options]

Continues the prompt (greedy) and prints the text; max_tokens defaults to 64.
For chat, use serve.

Options:
  --mmproj FILE        image encoder; each <|image_pad|> in the prompt takes the next --image
  --image FILE         an image (repeatable)

{MEMORY}  --draft-n N          speculative tokens per step, 0 to 4 (default 2, 0 turns it off)
  --draft-window N     the draft head sees only the last N tokens: ~9% more context

Example:
  flashqwen generate <model.gguf> \"The three largest moons of Jupiter are\" 64
"
        ),
        "bench" => format!(
            "\
Usage: flashqwen bench <model.gguf> [options]

Measures prompt processing and decode speed.

Options:
  --prompt N           prompt length in tokens (default: one short sentence)
  --gen N              tokens to decode (default 64)
  --profile            time every GPU kernel of a few decode steps

{MEMORY}
Example:
  flashqwen bench <model.gguf> --prompt 2048
"
        ),
        "dev" => "\
Developer tools (see docs/DEVELOPMENT.md):

Checks against llama.cpp (dumps from tools/refdump):
  validate <model> <dump-dir> [--batch] [--show NAME]   logits and traced tensors
  visioncheck <mmproj> <image> [--ref DIR] [--model M]   image encoder

Self-consistency:
  selftest                              every kernel against a CPU reference
  codectest <model> [--part]            GPU weight decoders against the CPU ones
  pcheck <model> [--prompt N]           batched prefill against single steps
  kvcheck <model> <text file>           perplexity and KL of each KV cache format
  mtpcheck <model> [--gen N]            how often the MTP drafts match
  parcheck <model> --parallel N         parallel streams against single ones
  bitcheck <model> <text file>          output fingerprints, to diff two builds

Kernel timings:
  kbench [CASE | formats]               decode matvec kernels
  kbench mm [CASE | formats]            prefill matmul kernels

Model and prompt:
  inspect <model> [--all] [--part]      metadata and tensors
  tokenize <model> <file> [--special]   token ids of a text file
  render <request.json>                 the prompt serve builds for a chat request
  vraminfo | smoke                      GPU memory, a minimal CUDA test

A split model opens from any of its parts; all parts must be in the same folder.
"
        .to_string(),
        _ => return None,
    })
}
