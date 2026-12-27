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

Gufo ignores API keys. Text routes refuse generation options they can't honor
with 400 instead of dropping them, except that Chat Completions ignores options
of the other text routes, such as [`reasoning`, `include`](text.md#chat-completions),
`store` and `previous_response_id`. The other routes ignore fields they don't
know, as llama.cpp and vLLM do, except the [media jobs](media.md#media-jobs),
which refuse them.
[Two machines](../two-machines/README.md) can serve one model.

## Reference

- [Clients](clients.md): SDKs, Open WebUI and coding agents such as OpenCode,
  Pi and Codex.
- [Text API](text.md): Chat Completions, Responses, Messages, reasoning,
  images in prompts, completions and token counts.
- [Tools and structured output](tools.md): function calls, JSON answers and
  the schemas Gufo supports.
- [Images, video and media jobs](media.md): image generation, the
  Automatic1111 API, video jobs and experimental media routes.
- [Speech API](audio.md): transcription, live audio, voice conversations and
  speech synthesis.
- [Embeddings and reranking](retrieval.md): vectors and relevance scores.
- [Health, limits and metrics](operations.md): readiness, GPU failures,
  request limits, Prometheus metrics and status routes.

## Endpoints

Each `gufo serve` modality runs one model in its own process and answers its
own routes. To put several models behind one URL, run one process per model
behind [llama-swap](#llama-swap):

![A client reaches one gufo serve process per model, directly or through llama-swap, which routes each request by its model name.](../figures/server-processes.svg)

*Figure 1. One model per process; llama-swap picks the process from the request's model name.*


| Command | Routes | Reference |
| --- | --- | --- |
| `gufo serve llm` | `POST /v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/completions`, `/completion`, token counts, `/tokenize`, `/apply-template`, `/lora-adapters` | [Text API](text.md) |
| `gufo serve embedding` | `POST /v1/embeddings`, `/embeddings` | [Embeddings](retrieval.md#embeddings) |
| `gufo serve rerank` | `POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` | [Reranking](retrieval.md#reranking) |
| `gufo serve asr` | `POST /v1/audio/transcriptions`, WebSocket `/v1/realtime`, `GET /voice` | [Transcription](audio.md#transcription) |
| `gufo serve tts` | `POST /v1/audio/speech`, `GET /v1/audio/voices`, WebSocket `/v1/audio/speech/stream` | [Speech synthesis](audio.md#speech-synthesis) |
| `gufo serve image` | `POST /v1/images/generations`, `/v1/images/edits`, Automatic1111 `/sdapi/v1/*` | [Images](media.md#images) |
| `gufo serve video` | `POST /v1/videos`, `GET`/`DELETE /v1/videos/{id}` | [Video jobs](media.md#video-jobs) |
| `gufo serve decision` | `POST /v1/systemone` | [Decisions](audio.md#decisions) |
| `gufo serve audio-generation`, `frame-postprocess`, `object-generation` | Music, sound effects, upscaling, interpolation, 3D | [Media jobs](media.md#media-jobs), experimental |

Every server answers `GET /health`, `GET /ready` and `GET /v1/models`; text,
embedding, ASR, TTS and rerank servers also answer `GET /metrics`. See
[health, limits and metrics](operations.md).

## Model names

`GET /v1/models` lists the IDs the server answers to, with the text model's
`context_length` and whether it accepts images. Image support follows the
loaded projector, not the model name. Repeat `--served-model-name` to add
aliases; the first is the primary name. A missing or empty `model` selects it
on text, embedding and rerank routes. A request for any other model returns
404, or 400 `invalid_model` on transcription, speech and `/v1/videos`.

## Errors

Errors use the OpenAI error object:

```json
{"error": {"message": "request field 'logit_bias' is not supported",
           "type": "invalid_request_error", "code": "unsupported_sampling"}}
```

| Status | Meaning |
| --- | --- |
| 400 | Invalid request, unsupported field, or a prompt longer than the context |
| 404 | Unknown model or object |
| 409 | Incompatible state, such as a job not finished yet |
| 413 | Request body too large |
| 429 | Queue full; retry later |
| 499 | The client disconnected |
| 503 | Model loading, not enough memory (`insufficient_memory`), or the GPU was lost (`device_lost`) |
| 507 | The prompt can never fit in memory (`insufficient_memory_permanent`) |

A stream that fails after it started ends with an error event instead.
Generation that reaches its token limit or the context ends normally, with a
`length` finish reason.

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

- Pass one `--served-model-name` per llama-swap name or alias, or set
  llama-swap's `useModelName`.
- While Gufo loads, llama-swap v269 and later show its load stage, and each
  stage restarts `healthCheckTimeout`. Set it to cover the longest stage,
  usually loading the weights or reading the disk cache.
- To load a model without generating, request
  `/upstream/gufo-model/ready` through llama-swap. Its Load button and
  `hooks.onStartup.preload` work too.
- llama-swap counts open requests to decide that a server is idle. A video
  or media job runs after its `POST` has answered, with no request open, so
  stopping that server loses the job. These servers report `jobs_queued`
  and `jobs_running` in `/health` and `/ready`; see
  [health and readiness](operations.md#health-and-readiness).

## Exposure

> **Warning:** Gufo has no authentication. Anyone who can reach the port can
> run the model and read its metrics. It listens on `127.0.0.1` by default;
> before changing `--host`, put a reverse proxy with TLS and access control in
> front.

`--host` takes a numeric IPv4 or IPv6 address; `::` accepts both. Answers
allow any CORS origin, so browser clients work.

Gufo never logs prompts or replies, and never runs tool calls, commands or
generated code. Only the opt-in [`--trace`](../troubleshooting.md#content-trace)
file records content.

Gufo keeps HTTP/1.1 connections open for sequential requests, so a reverse proxy
can reuse upstream connections. `Connection: close`, or an HTTP/1.0 request without
`Connection: keep-alive`, closes the connection after its response. An idle connection closes after 5 seconds,
after 100 requests, or earlier when a new client needs its slot, so a pooled client
should retry a request that fails on a reused connection before any response arrives.
