# Server

`gufo serve` exposes a model over HTTP with the OpenAI API, so existing clients and SDKs work by changing their base URL. It also speaks Anthropic Messages and the llama-server routes that tools such as llama-swap rely on.

## Start a server

```sh
gufo serve --port 8080 llm --model "$MODEL" --served-model-name qwen
curl -s http://127.0.0.1:8080/ready
```

While the model loads, every route answers 503 with `Retry-After: 1`; `/ready`
returns 200 once requests can run. Point a client at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="qwen", messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

Gufo ignores API keys. Supported fields behave as documented here; fields Gufo
can't honor return 400 instead of being silently dropped. The
[server reference](internal/server.md) lists every field.

## Endpoints

| Route | Use |
| --- | --- |
| `POST /v1/chat/completions` | Chat, streaming, images, tools and structured output. The main API. |
| `POST /v1/responses` | The Responses API: text, images, function tools, streaming. |
| `POST /v1/messages` | Anthropic Messages: text, images, thinking and custom tools. |
| `POST /v1/completions`, `/completion` | Plain text completion from one prompt. |
| `POST /v1/chat/completions/input_tokens`, `/v1/responses/input_tokens`, `/v1/messages/count_tokens` | Count a prompt's tokens without running it. |
| `POST /tokenize` | Get token IDs for raw text. |
| `GET /lora-adapters`, `POST /lora-adapters` | List registered text adapters or replace their defaults with an array such as `[{"id":0,"scale":0.5}]`. |
| `GET /v1/models` | The served model, its context length and whether it accepts images. |
| `GET /health`, `GET /ready` | Liveness and readiness. |
| `GET /metrics`, `/slots`, `/props` | Prometheus metrics and llama-server status. |

OpenAI text requests can override those defaults with `"lora":[{"id":0,"scale":0}]`. This selects stock for the request. `--lora-init-without-apply` starts every registered adapter at scale zero. A POST replaces all defaults atomically and sets omitted IDs to zero. A malformed entry, duplicate or unknown ID, or scale whose effective multiplier cannot be represented returns HTTP 400. A rejected POST preserves the previous defaults. Omitted, null or empty lists inherit the defaults at admission, including for streams. [Text adapters](internal/server.md#text-adapters)
Other modalities have their own routes; see [other model services](#other-model-services).

## Chat Completions

Chat Completions accepts the common fields: `messages`, `max_tokens` or
`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop` (up to four
strings), `stream`, `stream_options.include_usage`, `tools`, `tool_choice`,
`response_format` and `logprobs`, plus llama.cpp's `top_k`, `min_p` and
repetition penalties.

`system` and `developer` messages can appear anywhere in the conversation, as
agent clients such as Codex send them. Responses stream as
`chat.completion.chunk` events, and the last chunk carries llama.cpp-style
`timings`: `prompt_n` tokens newly processed and `cache_n` tokens reused from
the [cache](cache.md). Set `return_progress: true` to receive prefill progress
while a long prompt is processed.

## Responses and Messages

The Responses API takes the whole conversation in every request: Gufo stores
nothing, so `store` and `background` must be false and `previous_response_id`
isn't supported. Replay earlier output items, including `function_call` and
`reasoning` items, as they came back. Hosted tools such as `web_search` are
skipped so the function tools still reach the model.

Anthropic Messages supports `thinking` blocks, custom tools and images. Replay
`thinking` blocks unchanged so the next turn reuses the cached prompt. Server
tools such as `web_search` are rejected.

## Reasoning controls

Models that think before answering have a default; `--think` and
`--reasoning-effort` change it for the server, and a request changes it for
itself:

| Control | Chat Completions | Responses | Messages |
| --- | --- | --- | --- |
| Thinking off | `reasoning_effort: "none"` or `chat_template_kwargs.enable_thinking: false` | `reasoning.effort: "none"` | `thinking.type: "disabled"` |
| Effort | `reasoning_effort` | `reasoning.effort` | `output_config.effort` |
| Token budget | `reasoning_budget_tokens` | `reasoning_budget_tokens` | `thinking.budget_tokens` |

Effort is one of `minimal`, `low`, `medium`, `high`, `xhigh` and `max`; it is an
instruction to the model, not a limit. Some models can't switch thinking off
(Inkling 2 Mini): for them, thinking off selects the lowest effort, and a short
thought may still come back. The budget forces the end of reasoning
after that many tokens; `--reasoning-budget` sets the server default.

Reasoning comes back separately from the answer: as `reasoning_content` in
Chat Completions, `reasoning` items in Responses and `thinking` blocks in
Messages. Keep the effort the same across a conversation: it's part of the
prompt, so changing it means processing the whole conversation again. Models
that think again after part of an answer return the thoughts and the answer
text in order ([Inkling 2 Mini](models/inkling-2-mini.md#thinking)).

## Tools and structured output

Function tools follow the Chat Completions or Responses shape. With
`tool_choice: "auto"` the model chooses between a call and an answer;
`"required"` or a named function forces a call, and Gufo constrains decoding so
the call is well formed. `strict: true` on a function also constrains its
arguments to the schema. Gufo never runs tools: calls are returned to your
client.

`response_format` (Chat) or `text.format` (Responses) set to `json_object` or
`json_schema` constrains the answer to JSON, in every decoding mode and with
streaming. The official SDK's `parse()` helpers work. Most of JSON Schema is
supported, including `$ref`, `anyOf`, string formats and patterns; unsupported
keywords return 400. Always parse the result: a token limit or stop sequence can
cut the JSON short.

## Images

Vision models accept images as `image_url` parts in Chat Completions,
`input_image` in Responses and `image` blocks in Messages, also inside tool
results. Send PNG, JPEG or WebP as a data URL or a public HTTPS URL; Gufo
refuses private and loopback addresses. Arithmetic-coded and lossless JPEG
files are rejected; see [image inputs](internal/server.md).

All images in a request share 20 MiB of encoded data and 15 seconds of
downloading, and each can have up to 32 megapixels. There's no fixed number of
images, but their tokens must fit the context. `detail` (`low`, `high`,
`original` or `auto`) trades detail for tokens where the model supports it; see
the model's page.

## Embeddings

`gufo serve embedding` answers `POST /v1/embeddings`, and llama.cpp's
`POST /embeddings` for clients that use it. Inputs, limits and task prefixes
are on the [EmbeddingGemma 2](models/embeddinggemma-2.md) page.

## Videos

Video generation is asynchronous, as in the OpenAI video API:

1. `POST /v1/videos` creates a job and returns its `id`.
2. `GET /v1/videos/{id}` reports its status and progress.
3. `GET /v1/videos/{id}/content` downloads the finished MP4, with range requests.
4. `DELETE /v1/videos/{id}` cancels the job and deletes its files.

Jobs and finished videos survive a restart until `--ttl` expires them. Request
fields and limits are on the [MiniMax H3](models/minimax-h3.md) page.

## Other model services

| Command | Routes | Model page |
| --- | --- | --- |
| `gufo serve asr` | `POST /v1/audio/transcriptions`, WebSocket `/v1/realtime` | [Qwen3-ASR](models/qwen3-asr.md) |
| `gufo serve tts` | `POST /v1/audio/speech`, `GET /v1/audio/voices`, WebSocket `/v1/audio/speech/stream` | [Qwen3-TTS](models/qwen3-tts.md) |
| `gufo serve image` | `POST /v1/images/generations`, `POST /v1/images/edits`, A1111 `/sdapi/v1/txt2img` and `/sdapi/v1/img2img` | [Qwen-Image-2.1](models/qwen-image-2.1.md) |
| `gufo serve decision` | `POST /v1/systemone` | Defined by the model |
| `gufo serve rerank` | `POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` | [Qwen3-Reranker 0.6B](models/qwen3-reranker-0.6b.md) |
| `gufo serve audio-generation` | `POST /v1/audio/music`, `/v1/audio/sound-effects` | Experimental |
| `gufo serve frame-postprocess` | `POST /v1/images/upscale`, `/v1/videos/upscale`, `/v1/videos/interpolate` | Experimental |
| `gufo serve object-generation` | `POST /v1/3d/generations` | Experimental |

**Experimental** routes serve extension models and may change in any release. All but image
upscaling create [jobs](#videos) that a restart drops; `Prefer: wait` holds the request until the
job ends. `GET /v1/models` lists the fields each model accepts, and any other field is 400 ([reference](internal/server.md#experimental-media-routes)).

## Model names

`GET /v1/models` lists the IDs the server answers to. Repeat
`--served-model-name` to add aliases; the first is the primary name. A request
for any other model returns 404, or 400 `invalid_model` on audio and video
routes.

## Errors

Errors use the OpenAI error object:

```json
{"error": {"message": "Unsupported field: logit_bias", "type": "invalid_request_error",
           "param": "logit_bias", "code": "unsupported_parameter"}}
```

| Status | Meaning |
| --- | --- |
| 400 | Invalid request or unsupported field |
| 404 | Unknown model or object |
| 413 | Request or prompt too large |
| 429 | Queue full; retry later |
| 503 | Model loading, or the GPU was lost (`device_lost`) |

A stream that fails after it started ends with an error event instead.

## Health and restarts

`/health` says the process is alive and `/ready` that the model can serve; neither does GPU work.

When the GPU driver resets, the process can't recover. Gufo answers 503
`device_lost`, logs `event=device_lost`, and exits with status 75. Run it under
a supervisor that restarts on failure, such as systemd's `Restart=on-failure` or
a container restart policy. `--stall-timeout-ms` turns a hung GPU, which fails
nothing, into the same exit.

## Metrics

`/metrics` exports llama-server's Prometheus counters: tokens processed and
generated, cached prompt tokens, speeds, queue depth and speculative
acceptance. `gufo_request_queue_seconds` and
`gufo_time_to_first_token_seconds` are histograms of the wait before a session
admits a request, equal to `queue_ms` in the request log, and of the time to
the first generated token. `/slots` shows what each session is doing,
`/props` which model, build and settings are running, and
`POST /apply-template` the prompt a chat request becomes.
See the [GPUStack Grafana setup](../examples/gpustack/README.md) for model dashboards and [troubleshooting](troubleshooting.md) for logs.

`gufo serve embedding`, `asr` and `rerank` answer `/metrics` with `gufo_embedding_*`,
`gufo_asr_*` or `gufo_rerank_*` families instead: outcomes, latency, queue wait, requests
in flight and work done of calls that reach the service ([internals](internal/server.md)).

## llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) starts Gufo on demand
and puts several models behind one URL. Use `/ready` as its check:

```yaml
models:
  gufo-model:
    aliases: [gufo-fast]
    cmd: >
      /path/to/gufo serve --host 127.0.0.1 --port ${PORT} llm
      --model /path/to/model.gguf
      --served-model-name gufo-model --served-model-name gufo-fast
    checkEndpoint: /ready
```

Pass one `--served-model-name` per llama-swap name or alias, or set
llama-swap's `useModelName`. Raise `healthCheckTimeout` for large models,
because loading and reading the disk cache take a while.

## Exposure

> **Warning:** Gufo has no authentication. Anyone who can reach the port can
> run the model and read its metrics. It listens on `127.0.0.1` by default;
> before changing `--host`, put a reverse proxy with TLS and access control in
> front.

Gufo never logs prompts or replies, and never runs tool calls, commands or
generated code. Only the opt-in [`--trace`](troubleshooting.md#content-trace)
file records content.

Gufo keeps HTTP/1.1 connections open for sequential requests, so a reverse proxy
can reuse upstream connections. An HTTP/1.0 request or `Connection: close` closes
the connection after its response. An idle connection closes after 5 seconds,
after 100 requests, or earlier when a new client needs its slot, so a pooled client
should retry a request that fails on a reused connection before any response arrives.
