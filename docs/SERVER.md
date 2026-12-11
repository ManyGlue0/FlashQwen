# Server and options

`flashqwen serve <model>` serves the OpenAI API on http://127.0.0.1:8080/v1: `/v1/chat/completions` and
`/v1/completions` (streaming or not), `/v1/models` and `/health`. Point any OpenAI client or chat UI at it.

```sh
flashqwen serve <model.gguf> [--ctx N|auto] [--host H] [--port P] [--api-key KEY] [--mmproj mmproj-BF16.gguf] [--parallel N]
```

## Context, KV cache and memory

Every command that loads the model takes these:

- `--ctx N` or `--ctx auto`: `auto` takes the longest context that fits in the free VRAM.
- `--kv f16|q8|q6|q4`: the KV cache format of the attention layers (default q6). `--kv K:V` sets keys and values
  apart, and `--k K` or `--v V` sets one of them. q8 and q6 measure as good as f16, and q4 adds 0.3% perplexity
  ([PERFORMANCE.md](PERFORMANCE.md#kv-cache-formats)).
- `--offload auto|off|all|N`: how many MoE layers keep their experts in system RAM when the model and context do
  not fit (default `auto`). See [CPU offload](PERFORMANCE.md#cpu-offload).

## Requests

- **Chat template.** The prompt is rendered natively and matches the GGUF's Jinja template byte for byte. Text in
  messages that looks like a control token (`<|im_start|>`, `<think>`, ...) stays plain text, so a message cannot
  forge a turn. `flashqwen render <request.json>` prints the prompt the server would render for a request body.
- **Reasoning.** The reasoning comes back as `reasoning_content`. `reasoning_effort` (top level or in
  `chat_template_kwargs`) takes the template's values `xhigh`, `high`, `low` and `off`. Any other value means the
  default, `high`. `chat_template_kwargs.enable_thinking: false` means `off`, and `preserve_thinking: false` drops
  the reasoning of earlier turns.
- **Reasoning budget and loop guard.** `--reasoning-budget N` (or `thinking_token_budget` per request) closes the
  reasoning after N tokens, and the model then answers. The loop guard also closes reasoning that starts repeating
  itself word for word (`--no-loop-guard` turns it off).
- **Tool calls.** `tools` and `tool_calls` work in both directions. Call arguments are typed from the tool's JSON
  schema: a `"2"` stays a string where the schema says string and becomes a number where it says integer.
- **Structured output.** `response_format` takes `json_schema` or `json_object`. The reasoning stays free, and the
  answer is constrained with llguidance.
- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`,
  `repeat_penalty`, `seed` and `stop`. The defaults are the model's recommendation (temperature 1, top_p 0.95,
  top_k 20). `--temp`, `--top-p`, `--top-k`, `--min-p` and the penalty flags change them.
- **Prompt cache.** A request that continues the previous conversation reuses the tokens already processed
  (`usage.prompt_tokens_details.cached_tokens`).
- **Log.** Each finished request prints one line: prompt and cached tokens, prefill and decode speed, drafts
  accepted and the finish reason. `--silent` turns it off.

## Images

With `--mmproj mmproj-BF16.gguf`, user messages take image parts (`image_url` or `input_image`) as base64 `data:`
URLs in PNG, JPEG, WebP, GIF or BMP. Remote URLs are refused, so the server never fetches anything. An image takes
between 8 and 2,116 tokens (`--image-min-tokens`, `--image-max-tokens`) and is encoded on the GPU in 70 ms at
640x480. The encoder takes 0.86 GB of VRAM, which `--ctx auto` takes from the context.

`generate` takes images too: put `<|image_pad|>` in the prompt and pass `--mmproj` and `--image photo.jpg`.

## Speculative decoding

The model's MTP head drafts 2 tokens per pass (`--draft-n N`, 0 to 4). `0` turns it off and gives its 0.6 GB of
VRAM back to the context. Sampled requests keep their exact distribution, and structured output decodes without
drafts. Drafts are off with `--parallel` and with CPU offload.

`--draft-window N` (a multiple of 4096, from 16384) keeps the head's own cache to the last N tokens, a fixed size
instead of a share of every position: about 7% more context with `--ctx auto`. The answers stay the same (every
draft is checked); only how many drafts are accepted can change, slightly, past N tokens.

## Parallel requests

By default requests run one at a time in arrival order (up to 16 queued). `--parallel N` (1 to 8) decodes up to
N at once and splits the context into N equal streams: `--ctx 131072 --parallel 2` gives each request up to
65,536 tokens. Each stream has its own prompt cache, and a request goes to the free stream whose cache covers most
of its prompt. Total speed: ~230 tok/s with 2 requests, ~350 with 4 and ~480 with 8. A new request's prompt is
processed between two decode steps, so the others pause for it.

## Security

On 127.0.0.1 (the default) no key is needed, but only requests addressed to localhost are answered, which blocks
DNS rebinding. Any other `--host` needs `--api-key KEY` (or `FLASHQWEN_API_KEY`), or `--insecure-no-auth` to serve
without one. CORS is off unless `--cors` is given. Request bodies are limited in size and read time.
