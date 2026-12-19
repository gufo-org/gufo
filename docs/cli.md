# Command line

The `gufo` command serves models over HTTP, runs them in the terminal, and
measures and checks your setup. This page covers the commands and the options
you'll reach for most; `gufo <command> --help` lists every option.

## Commands

| Command | What it does |
| --- | --- |
| `gufo serve` | Starts the [OpenAI-compatible server](server.md) for one model. |
| `gufo chat` | Holds a conversation with a text model in the terminal. |
| `gufo prompt` | Answers one prompt and exits; reads standard input when piped. |
| `gufo transcribe` | Transcribes an audio file, or live audio with `--live`. |
| `gufo speak` | Synthesizes speech, or answers in speech with models that support it. |
| `gufo video` | Generates a video with [MiniMax H3](models/minimax-h3.md). |
| `gufo decide` | Answers decision requests from a file or standard input. |
| `gufo bench` | Measures prefill and decode speed of a model. |
| `gufo eval` | Grades a running server on a fixed set of questions. |
| `gufo diagnose` | Checks drivers, permissions and memory; see [troubleshooting](troubleshooting.md). |
| `gufo extension` | Builds and manages [extension modules](extensions.md#modules). |
| `gufo model` | Downloads and manages the [model weights](models/README.md#model-files) extensions offer. |

Every command accepts `--help` and `--version`. Unknown options and invalid
combinations are errors, never silently ignored.

## Serving

```text
gufo serve [server options] <modality> [model options]
```

| Modality | Serves | Endpoints |
| --- | --- | --- |
| `llm` (default) | Text models | `/v1/chat/completions`, `/v1/responses`, `/v1/completions` |
| `embedding` | Embedding models | `/v1/embeddings` |
| `asr` | Speech recognition | `/v1/audio/transcriptions` |
| `tts` | Speech synthesis | `/v1/audio/speech` |
| `image` | Image generation and editing | `/v1/images/generations`, `/v1/images/edits` |
| `video` | Video generation | `/v1/videos` |
| `decision` | Decision models | `/v1/systemone` |
| `rerank` | Reranking models | `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` |
| `audio-generation` | Music and sound effects (experimental) | `/v1/audio/music`, `/v1/audio/sound-effects` |
| `frame-postprocess` | Upscaling and frame interpolation (experimental) | `/v1/images/upscale`, `/v1/videos/upscale`, `/v1/videos/interpolate` |
| `object-generation` | 3D objects (experimental) | `/v1/3d/generations` |

One process serves one model. To offer several models under one URL, put
them behind [llama-swap](server.md#llama-swap).

These server options work with every modality:

| Option | Default | Use |
| --- | --- | --- |
| `--host`, `-i` | `127.0.0.1` | Address to listen on. Use `0.0.0.0` inside a container, or `::` for IPv6 and IPv4. |
| `--port`, `-p` | `8080` | Port to listen on. |
| `--max-connections` | 16 | HTTP connections serving a request; more are refused. Idle kept-alive connections are closed to admit new ones. |
| `--max-request-bytes` | 128 MiB | Largest request body. The images of a chat request may read 3/4 of it, at least 20 MiB. |
| `--cors-origin` | `*` | `Access-Control-Allow-Origin`: `*`, `none` (omit CORS headers), or `scheme://host[:port]`. |
| `--log-level` | `info` | `error`, `warn`, `info` or `debug`; `-v` means `debug`. |
| `--served-model-name` | per model | The model ID clients send. Repeat it to accept aliases. |

> **Warning:** Anyone who can reach the port can use the model. Read
> [exposure](server.md#exposure) before listening on anything but localhost.

## Text models

`serve llm`, `chat` and `prompt` share these options.

**Model and memory**

- `--model`, `-m`: the GGUF file. For sharded files, pass the first shard.
  An extension's provider can also accept a model directory.
- `--context`, `-c`: tokens per request. The default is the model's native
  context; lower it to fit more sessions in memory.
- `--sessions`, `-j` (server only): requests that compute at the same time,
  1 by default. Each session reserves memory for a full context. With Qwen3.8
  Flash-Next and Qwen3.8 27B on Linux, more sessions than fit at full context
  share the memory of those that do: a request runs when its prompt and the
  first 8,192 generated tokens fit, and waits otherwise. `/props` reports the
  longest prompt as `max_prompt_tokens`.

**Text LoRA adapters**

For a text provider that supports GGUF LoRA, pass `--lora PATH` for scale 1 or `--lora-scaled PATH:SCALE` to `serve llm`, `prompt`, `chat` or `bench`. Repeat either flag or supply a CSV row. Quote fields containing commas and double embedded quotes. For example, pass the row as one shell argument with `--lora-scaled '"a,b.gguf:0.5",c.gguf:1'`. A scaled field ends at its last colon, so Windows drive letters are preserved. IDs start at zero in argument order. Add `--lora-init-without-apply` to register every file with a zero default scale. A configured file requires a capable runner even at zero scale. Each factor pair may have rank 1 to 512. Registration keeps a factor tensor in FP32 on the device if any value overflows F16 or if a value that would round to zero has magnitude greater than 2^-11 times the tensor’s largest magnitude. When a tensor fits, Gufo rounds every F32 value to the nearest F16 value (ties to even). Adapted output can differ slightly from using FP32 factors. F16 files are stored exactly. In prefill, dense pairs above rank 4 use F16 matrix products with float32 accumulation when both factors are stored as F16. Routed expert down pairs use the same arithmetic when the base projection groups rows by expert for its F16 matrix kernels. Other expert updates and embeddings keep float32 arithmetic. FP32 inputs wider than 2,048 at ranks below 16, and effective multipliers (scale × alpha / rank) outside 2^-80 to 2^24, are the exceptions and keep float32 arithmetic. F16 inputs are used as they are. FP32 inputs and the intermediate rank vector are rounded to F16 after power-of-two scaling. On synthetic data this moved the update by about 3e-4 of its size (relative L2 error). [Qwen3.8 27B](models/qwen3.8-27b.md#text-adapters) accepts attention, recurrent and FFN projections on its Q4 and Q8 targets. Inkling 2 Mini accepts token embedding, attention output and routed expert down factors. [DeepSeek V4.1 Flash](internal/models/deepseek-v4.1-flash/README.md#text-adapters) accepts attention output, shared and routed expert down, and Engram projection factors. [Qwen3.8 Flash-Next](models/qwen3.8-flash-next.md#text-adapters) and [Qwen4-35B-A3B](internal/models/qwen4-35b-a3b/README.md#text-adapters) accept attention Q/K/V and output, GDN QKV, gate and output, and shared-expert gate, up and down factors. Qwen4 uses a single fused GDN QKV and gate pair and also accepts routed expert down factors. Their MTP heads and the DFlash2 drafter keep their original weights.

**Text steering vectors**

A **steering vector** changes a text model's behavior at run time without new weights. Pass a llama.cpp control-vector GGUF (`direction.N` F32 tensors of the model's hidden width) to the same commands with `--steering-ablation PATH:SCALE` or `--steering-addition PATH:SCALE`. Ablation removes each layer's direction from that layer's writes to the residual stream; with an abliteration (refusal) direction at scale 1 it reproduces the abliterated model. Addition adds the scaled vector to each layer's output write; on Qwen3.8-27B this matches llama.cpp `--control-vector`, while the other engines place it differently (see [steering internals](internal/steering.md#placement)). Both flags take CSV rows like `--lora-scaled` and share its ID sequence, so requests select a vector by ID in the same `lora` list. Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B and Inkling-2-Mini support them; see [steering internals](internal/steering.md).

Adapter-configured commands use the shared text runner. Native benchmark depth, prefill validation and concurrency, and prompt image attachments, require the native driver. For stock comparisons through the shared benchmark, add `--lora-init-without-apply` to a configured file. Alone, the flag registers nothing and keeps the native driver. With an adapter file configured, the shared benchmark supports single-axis workloads. With only `-n` it uses a one-token seed prompt, and with only `-p` it generates one token to measure prefill. A rate without a timed interval is shown as `n/a`; a context-capped workload reports the actual token counts and fails.

**Sampling**

Each value is a default; requests can override it.

| Option | Effect |
| --- | --- |
| `--temperature` | Randomness. 0 is greedy: always the most likely token. |
| `--top-p`, `--top-k`, `--min-p` | Keep only likely tokens: by probability mass, by count, or relative to the best token. |
| `--min-keep` | Keep at least this many tokens after those filters. |
| `--seed` | Repeatable sampling. |
| `--repeat-penalty`, `--repeat-last-n` | Discourage tokens from the last N, to stop loops. |
| `--frequency-penalty`, `--presence-penalty` | Discourage tokens by how often, or whether, they were used. |
| `--max-tokens`, `-n` | Most tokens to generate. The server's default is until the model stops or the context is full. |

**Reasoning**

- `--think on|off|auto`: whether the model thinks before answering. `auto`
  uses the model's default.
- `--reasoning-effort`: `auto`, `minimal`, `low`, `medium`, `high`, `xhigh`
  or `max`. Effort is an instruction to the model, not a token limit.
- `--reasoning-budget N` (server only): stop thinking after N tokens.
- `--preserve-thinking on|off|auto`: keep earlier turns' reasoning in the
  conversation, at the cost of context.

**Speculative decoding**

A smaller **draft** proposes tokens and the model checks them in one pass.
Greedy output is identical to decoding without a draft; sampled output follows
the same distribution.

- `--speculative`: `off`, or the mode a model offers: `dflash2`
  ([Qwen3.8 27B](models/qwen3.8-27b.md),
  [Qwen3.8 Flash-Next](models/qwen3.8-flash-next.md),
  [Inkling 2 Mini](models/inkling-2-mini.md)), `mtp`
  ([Qwen3.8 Flash-Next](models/qwen3.8-flash-next.md); DFlash2 is faster), `dspark`
  ([DeepSeek V4.1 Flash](models/deepseek-v4.1-flash.md)).
- `--dflash-model`, `--mtp-model`, `--dspark-model`: the draft file. Without
  `--speculative`, `--dspark-model` selects `dspark`, else `--dflash-model`
  selects `dflash2`.
- `--draft-tokens`, `--min-draft-tokens`, `--draft-policy`: deprecated and
  ignored; they will be removed. Each model sets how many tokens it proposes.

**Server scheduling and limits**

| Option | Default | Use |
| --- | --- | --- |
| `--prefill-chunk` | ignored | Deprecated and ignored; it will be removed. A prompt beside decoding requests is split by layers, so they keep decoding. |
| `--max-pending` | 16 | Requests waiting for a session. `0` turns the queue off: when every session is busy, a request gets `429` at once, so a router can fail over. |
| `--max-pending-per-client` | `--max-pending` | Waiting requests per client IP. At most `--max-pending`; `0` lets a client run only on a free session. Behind a reverse proxy on the same host, the client is the address the proxy appends to `X-Forwarded-For`; a local forwarder that passes the header through unchanged, such as `ssh -L` or socat, lets clients choose it. |
| `--request-timeout-ms` | off | Cancel a request after this long, waiting included. |
| `--stall-timeout-ms` | off | Exit as `device_lost` when generation stops progressing, so a supervisor restarts the server. At least 60000. |
| `--max-output-bytes` | 1 MiB | Largest response. |

**Cache**

`--cache-ram-bytes` and `--cache-disk DIR` control how much finished work is
kept for later requests; the [cache page](cache.md) explains both.

**Diagnostics**

`--trace FILE` (server only) writes every request, the prompt as the model saw
it and every reply to a JSON Lines file. Use it to find out why a client got
broken output, then delete the file: it holds whole conversations.

## Other modalities

- **Embeddings:** `gufo serve embedding --model DIR`; see
  [EmbeddingGemma 2](models/embeddinggemma-2.md).
- **Speech:** `gufo serve asr` and `gufo serve tts` load one checkpoint
  each; see [Qwen3-ASR](models/qwen3-asr.md) and
  [Qwen3-TTS](models/qwen3-tts.md). `gufo transcribe` and `gufo speak` run
  the same models without a server. Models with an audio projector accept
  `--mmproj`.
- **Images:** `gufo serve image --model DIR`; see
  [Qwen-Image-2.1](models/qwen-image-2.1.md). Register LoRA adapters with
  `--lora NAME=PATH`; requests select them by name
  ([LoRA adapters](models/qwen-image-2.1.md#lora-adapters)).
- **Video:** `gufo serve video` and `gufo video`; see
  [MiniMax H3](models/minimax-h3.md).
- **Reranking:** `gufo serve rerank --model DIR` scores documents against a
  query; see [Qwen3-Reranker 0.6B](models/qwen3-reranker-0.6b.md). Models from
  extensions may add their own options.
- **Decisions:** `gufo serve decision --model PATH` answers at
  `POST /v1/systemone`, and `gufo decide --model PATH --request request.json`
  (or `--jsonl` on standard input) answers without HTTP. `--context` limits
  the whole prompt, 8192 tokens by default. The model defines the request and
  response shapes.

## Measuring

`gufo bench` loads a model and reports prefill and decode speed, as llama.cpp's
`llama-bench` does:

```sh
gufo bench --model "$MODEL" --n-prompt 2048 --n-gen 128
```

`gufo eval` sends a pinned set of questions to a running server and grades the
answers, to check that a setup gives correct results as well as fast ones.

When a request fails before an HTTP status arrives, the report sets that
question's `execution.status` to `transport_error` and `execution.error_code`
to one of: `request_timeout`, `invalid_request`, `resolve_failed`,
`connect_failed`, `proxy_unsupported`, `proxy_failed`, `tls_failed`,
`certificate_invalid`, `tls_roots_unavailable`, `transfer_failed`,
`response_incomplete`, `protocol_error`, `response_too_large` or
`internal_error`. Redirects are not followed.

`gufo eval` uses [proxies and certificates](#proxies-and-certificates) as the
other commands do.

## Cleaning model files

`gufo model clean` lists what in the [model directory](models/README.md#model-files)
no installed model needs: unused files, partial downloads and leftovers of
interrupted installs. It deletes nothing until you add `--delete`, and even then
it leaves to you any entry `gufo model` did not write, such as weights you
copied there. Hidden entries are neither listed nor deleted.

```sh
gufo model clean                               # list
gufo model clean --keep qwen3-asr              # also list every other installed model
gufo model clean --keep qwen3-asr --delete     # delete what that lists
```

`--keep ID` takes an installed model or one an extension offers; repeat it for
each model. An ID that is neither makes the command fail without deleting
anything.

> **Warning:** `--delete` with `--keep` removes every installed model you did
> not name. The [scheduled NixOS sync](install/nix.md#scheduled-models-on-nixos)
> does the same with `clean = true;`. Give it its own model directory if people
> or other tools install models there.

## Proxies and certificates

`gufo eval`, `gufo model` and `gufo extension` read proxies as curl does:
`http_proxy` for `http://` servers (`HTTP_PROXY` is ignored except on Windows,
where variable names ignore case), `https_proxy` or `HTTPS_PROXY` for
`https://` servers, then `all_proxy` or `ALL_PROXY`, and skip hosts listed in
`no_proxy` or `NO_PROXY`. `http://` and SOCKS5 proxies work: `socks5://`
resolves names locally and `socks5h://` leaves that to the proxy. SOCKS4 and
HTTPS proxies fail with `proxy_unsupported`. The server fetches image URLs
without a proxy.

HTTPS servers are verified against `NIX_SSL_CERT_FILE` when it is set,
otherwise `SSL_CERT_FILE` or `SSL_CERT_DIR`, otherwise the system's
certificates.
