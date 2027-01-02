# Server reference

The complete contract of `gufo serve`: execution and queues, every endpoint and
field, errors, lifecycle, metrics and logs. The user-facing guide is
[server](../server/README.md); this page holds the detail behind it. Supported fields
behave as documented here, and unsupported ones return explicit errors. Gufo
doesn't reproduce OpenAI-hosted storage, billing, organization or account
behavior.

Reference protocols:

- https://developers.openai.com/api/reference/resources/responses/methods/create/
- https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/
- https://developers.openai.com/api/reference/resources/models/methods/list/
- https://platform.claude.com/docs/en/api/handling-stop-reasons
- https://developers.openai.com/api/docs/guides/streaming-responses

## Implementation

The C++20 runtime serves bounded HTTP/1.1 requests with one connection worker
per connection and a separate inference scheduler. The CLI keeps HTTP/1.1
connections open for sequential requests, bounded by 20 seconds of idle time and
100 requests. The idle limit is longer than the clients' own (5 seconds in
httpx, 15 in aiohttp), so they drop an idle connection before the server closes
it; HTTP/1.0 requests and `Connection: close` close after the
response, and embedded callers retain close-per-response by default. A
connection waiting for its next request does not count toward
`--max-connections`: at the limit the server closes the one idle longest to
admit a new client. A health poll is the one request answered instead of
refused at the limit; see the liveness contract under Lifecycle and limits. A
stream that ends without its final chunk closes its
connection. Request
heads are parsed in Rust by httparse as RFC 9112 defines
them: a token method, single spaces in the request line, an origin-form target
without control bytes in UTF-8, HTTP/1.0 or HTTP/1.1, and header fields without
control bytes. A bare LF ends a line, and one empty line before the request line
is ignored. Chunked bodies are decoded by hyper and held to the request size
limit while they are read (413 past it). Other heads, transfer codings other
than `chunked`, `Content-Length` beside `Transfer-Encoding`, and
`Content-Length` values that are not decimal digits or disagree get 400; more than 100 header fields, llama-server's limit too, get
431. Multipart form bodies, which the ASR, image-edit and video APIs take, are
parsed in Rust as RFC 7578 defines them: a `boundary` of 1 to 70 RFC 2046
characters, the last one not a space; parameters as RFC 9110 writes them
(quoted strings with escapes, case-insensitive names, each at most once, at
most 16 per header field), tolerating spaces around `=` and
parameters without a value; exactly one `form-data` `Content-Disposition` with
a `name` per part; part header lines ending in CRLF, at most 16 KiB and 16
fields per part; the first boundary at the start of the body, a delimiter only
where optional spaces and tabs and CRLF follow it (or `--` followed by
padding and CRLF or EOF for the close delimiter). An epilogue after the final
CRLF is ignored. Each API sets its field limit (ASR 12, image 32, video 16
beside up to 12 `references`) and whether names must be unique (ASR and video,
except `references`). Chat Completions, Responses and Messages stream with Server-Sent
Events; closing the socket cancels the request in the scheduler. JSON parsing
rejects duplicate keys, invalid numbers and nesting beyond 128 containers.
Python may serve development tools and conformance tests, never requests.

One `gufo` executable holds every built model graph, tokenizer and HIP kernel;
`chat` and `prompt` drive the same scheduler without HTTP, `video` runs the H3
route the video worker uses, and `transcribe` the ASR route. Commands and
options are in the [command line](../cli/README.md).

## Model execution

### HIP execution

Qwen HTTP requests share one immutable `QwenGpuModel` containing the mapped
weights and tokenizer. Each request leases a preallocated `QwenGpuExecutor`
with independent KV, recurrent, graph, activation, and logit state.
`--sessions N` controls the bounded execution session pool, not the number of
remembered conversations. Checkpoints have separate entry and memory limits;
see [KV cache](cache.md#limits). The scheduler batches ready
requests when the model runner supports their execution mode.

Text serving defaults match llama.cpp for context and generation length:

| Setting | Default |
| --- | --- |
| `--context` | `0`: native context from model metadata, per session |
| `--enable-yarn` | Off; Flash-Next requires it for `--context` above 262144 |
| `--max-tokens` | `-1`: until EOS or remaining context is exhausted |
| `--sessions` | `1` |
| Thinking / reasoning effort | Enabled; Qwen `xhigh`, DeepSeek `high` |

Qwen chat prompts are bounded by the session context, not a fixed size: the
rendered template may use up to 128 bytes per context token (at least 1 MiB).

Clients can set a positive `max_tokens` / `max_completion_tokens` (Chat
Completions) or `max_output_tokens` (Responses). These include reasoning tokens.
Omitting the field uses the server default. A response cannot exceed remaining
context; exhaustion reports `length` or `incomplete`, without discarding earlier
conversation tokens. Reduce `--context` or `--sessions` if their state exceeds
available memory.

Text sampling follows each model's recommended defaults in `serve`, `prompt`
and `chat`, so these commands sample unless `--temperature 0` selects greedy
decoding. Model providers supply the defaults for the effective thinking mode.
Explicit server or command-line settings override them, and explicit request
values override both. Null request values inherit where supported; explicit
zero values, including `top_p: 0`, are preserved. Provider defaults never
replace a request's output grammar.
The startup sampling log reports server defaults; requests can override each
setting independently, including when changing thinking mode.

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash | 1.0 | 1.0 | 0 | 0 |
| Qwen3.8 27B / Flash-Next, thinking | 1.0 | 0.95 | 20 | 0 |
| Qwen3.8 27B / Flash-Next, thinking off | 0.7 | 0.8 | 20 | 1.5 |

Min-p and frequency penalty default to zero; repetition penalty is 1.0.
AR and DFlash2/MTP/DSpark use the same target defaults.
Use `--temperature 0` or request `"temperature": 0` for greedy
output; `bench` remains greedy by default. Audio and image generation retain
their own settings.
Use `--think off` or request `"reasoning_effort": "none"` to disable thinking.
DeepSeek maps `minimal`/`low` to `low`, `medium`/`high`/`xhigh` to `high`,
and `max` to `max`.
The [functional suite](../../tests/functional/README.md) with
`--suite sampling-defaults --sampling-preset qwen38` (or
`deepseek41`, or `provider` for a model with its own defaults) compares omitted
and explicit settings, including C2 replay.

Sources: [Qwen27B](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices),
[DeepSeek thinking defaults](https://api-docs.deepseek.com/guides/thinking_mode).
Neutral penalties and disabled unspecified filters are Gufo defaults.

```sh
nix build

./result/bin/gufo serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 1 \
  llm \
  --model models/qwen.gguf \
  --context 4096
```

Cancellation preserves successfully executed state for continuation; failed
model operations invalidate mutable state. Model replacement is transactional,
so active requests retain their original model until their lease ends.
Generation responses include:

```text
Server-Timing: ttft;dur=<milliseconds>, inter_token;dur=<milliseconds>
```

When `stream_options.include_usage` is enabled, the terminal Chat Completions
usage chunk also includes a namespaced `usage.gufo` object. It reports
privacy-safe scheduler and stage metrics used by
`tools/serving/gufo-serving-bench.py`: queue, prefill, decode, TTFT and ITL timing;
actual prefill work; cache use; logical concurrency; physical execution width;
and the executed plan. Prompts, generated text, local paths, request IDs, and
token IDs are excluded. `tools/serving/gufo-interface-bench.py` reads the same
metrics to separate connection, framing and token-arrival cost from generation.

With `--dspark-model <support.gguf>`, DeepSeek V4.1 Flash selects DSpark
automatically unless `--speculative off` is explicit. Greedy requests use
point-mass proposals; sampled requests draw bounded proposals with exact
rejection and residual correction, which preserves the target distribution.
See the [DeepSeek V4.1 Flash notes](models/deepseek-v4.1-flash/README.md).

Qwen3.8-Flash-Next uses the same scheduler, with independent recurrent, KV,
indexer, sampling and MTP state per session. Prefix snapshots retain complete
state; `--cache-disk` adds restart-safe reuse. MTP draft length adapts within the
configured ceiling. Sampled MTP proposals use p/q acceptance and residual
correction; greedy verification follows target argmax. Draft and verification
work can batch across ready requests. See the
[Flash-Next benchmark and quality contract](models/qwen3.8-flash-next/BENCHMARKS.md).
Flash-Next's native context is 262144. `--context` above it requires
`--enable-yarn`, which enables YaRN up to factor context / 262144; the
server refuses to start without the flag, and the flag is an error at or below
262144. A session keeps the native rotation while it holds at most 262144
tokens and takes the smallest whole factor covering its positions past that,
re-rotating its cached keys when the factor changes; see the
[measurements](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323981940),
the
[opt-in proposal](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323982386),
the
[accuracy check](https://github.com/gufo-org/gufo/pull/350#issuecomment-6234093998)
and [Qwen3.8 Flash-Next](../models/qwen3.8-flash-next.md) for the memory
cost.

Each model chooses its prefill chunk. Every text runner declares a scheduling
profile: beside decoders, the host keeps the profile's pass width and splits
each pass by layers, with a decode round between groups (one group runs it
unsplit). A lone request keeps the profile's pass width while another session
is free, so a request arriving during it waits for one such pass, and the
model's own, possibly wider, pass when every session is taken. `--prefill-chunk`
is deprecated: it is accepted, ignored with a `event=deprecated_option`
warning, and will be removed at the next breaking release.

Qwen image requests reuse decoded and resized RGB pixels using a fast lookup
hash and exact encoded-byte comparison under the preprocessing version and
whether the `low` dimension bound applies. `high`, `original`, and `auto` share
entries. Each loaded Qwen runner retains up to 128 MiB of encoded bytes and
resized pixel vectors combined, evicting least-recently-used images; entry
metadata is also bounded. `cache_prompt: false` bypasses this reuse as well as
continuation reuse.
Requests share immutable buffers, so eviction does not invalidate an in-flight
request. This CPU cache is separate from the snapshot budget below and is not
written to disk. A resized 1920×1080 screenshot takes about 6 MiB of RGB storage,
plus its encoded bytes. The compressible test screenshots fit 21 entries in
this budget; larger encoded files reduce that count. Warm history still pays
for prompt rendering, tokenization and the existing pixel/position identity
hash; a new screenshot still needs vision encoding and prefill. Debug logs
expose `event=image_cache` with whether reuse is enabled, entries, retained
pixel/encoded bytes, hits, misses and evictions.

`--cache-ram-bytes 0` (the default) selects an automatic snapshot budget capped
at 32 GiB and half the available host RAM after model/state allocation, respecting
container limits. Available RAM is `MemAvailable` minus the memory it counts
in CMA pages: `CmaFree` and the page cache the rest of the CMA area may hold
(at most `Active(file)` plus `Inactive(file)`). CMA pages, such as the
kernel's KHO scratch area on Ubuntu 26.04, only hold movable pages, not GPU
allocations, and reclaiming their page cache frees only CMA pages. The area is
`CmaTotal`, but KHO scratch is outside it, so the process takes the most
`CmaFree` it has seen as the area's size: page cache that fills the scratch
before Gufo sees it free still counts as available (`gufo-org/gufo#2096`).
27B also checks HIP free memory. A positive value sets a byte cap that may
exceed the automatic budget, up to `MemAvailable` minus the larger of those
CMA pages and a 4 GiB host reserve (within a container, its limit minus
4 GiB). The OS keeps its reserve in the CMA pages, which the cache cannot pin,
so the two are not subtracted together. The
startup line reports both as `automatic_bytes` and `max_bytes`.
`--cache-ram-reserve-bytes N` replaces the 4 GiB reserve with `N` everywhere it
applies: the explicit-cap ceiling, the shortfall that makes the cache release
memory and refuse new work, and the refusal message. With it set, the
automatic budget is that ceiling instead of half the available RAM, and the
32 GiB cap does not apply. The free-page growth floor uses the larger of 4 GiB
and `N`, so a smaller reserve never lets page creation force compaction.
The pinned disk staging buffer comes out of that ceiling, and `max_bytes`
excludes it.
The 128 checkpoint records are independent of `--sessions`; more than one can
belong to a conversation.
Qwen27B and Qwen3.8-Flash-Next pin pages for up to about 89% of its budget as captures
need them, about 1 GiB at a time, and keeps them; the rest covers cache metadata as
it grows. The first step runs at startup and later ones on a background thread
ahead of need. Each takes about 200 ms while the host has free pages and longer
when the kernel must reclaim page cache. Segments use ordinary pages that are
registered with HIP: `hipHostMalloc` asks for high-order pages, and compacting
host memory for them stalled decode for seconds when most RAM belonged to the GPU.
Growth stops early while the host would keep less than 4 GiB available. The pages hold checkpoint state and KV rows, partial
tails and idle-session spill; there is no separate spill option.
Under pressure, optional copies give way before another conversation's last useful checkpoint.

`--cache-ram-bytes off` keeps no RAM cache. The server retains and captures no
checkpoint in RAM and pins no cache memory, except up to 512 MiB of backing that
Qwen and Flash-Next use for captures when `--cache-disk` is set. Each session
still reuses its own live state, and `--cache-disk` keeps working. See
[the cache reference](cache.md#limits) for what off keeps and drops.

Qwen27B uses component-cache slots in both AR and DFlash2 modes. A checkpoint
includes target KV and recurrent state, image-prefix identity, sampled frontier
and pending output tokens. DFlash2 also retains its independently positioned
ring KV, pending target features and draft controller state. Completed prefill
steps can be retained after cancellation. MTP is unsupported on Qwen27B.

Prompt reuse is enabled by default; how the cache finds, retains and
evicts that state is described in [the KV cache](../cache.md).
`cache_prompt: false` on
`/v1/chat/completions`, `/v1/responses`, `/v1/completions` or `/completion`
bypasses memory and disk lookup for that request; the result can still
populate the cache. `null` keeps the default, `true`. DeepSeek and Qwen tool
requests retain a checkpoint before the assistant-generation suffix, including
when a client drops the interrupted assistant and appends `"."` after a tool result. DeepSeek
also accounts for tokenization changes where adjacent user/tool turns join.
Qwen requests retain this checkpoint with thinking enabled or disabled.
Warm continuations preserve the reused frontier before prefill and save the
new stable boundary too. A second full-prompt checkpoint enables exact retries
without prefill; all copies share the same snapshot-memory budget.
Exact live continuations reuse generated tokens. The server reports cached
and newly processed tokens separately; resuming from the checkpoint processes
the short suffix. System instructions, tool definitions and image identities
must match the retained prefix.

`cache_persist: false` on the same endpoints keeps the request's own
checkpoints off [`--cache-disk`](cache.md#the-disk-tier): they stay in RAM
and leave with RAM eviction or a restart. The request can still restore disk
checkpoints that other requests wrote, and a later request without the flag
that sends the same prefix can write its own. `null` keeps the default, `true`.
Each response echoes the value it applied as a top-level `cache_persist`
boolean, `true` by default, so a client can confirm that the server honoured
the flag. Streams carry it on the finishing chunk and the usage chunk (Chat and
text completions) or on the final `response` object (Responses), never on a
content delta.

`cache_capture: false` on the same endpoints reuses checkpoints without
capturing any; see [the cache reference](cache.md). `null` keeps the default,
`true`. A non-boolean returns 400: `invalid_cache_capture` on Chat and
Responses, `invalid_request` on the text completion endpoints, as for
`cache_persist`.

Qwen image identity is checked only for images consumed before each checkpoint.
Appending an image reuses the preceding text/image state in RAM or on disk;
changing, removing or moving an earlier image invalidates checkpoints after it.
New images get a checkpoint before assistant framing so later turns do not
encode or prefill them again.
With `preserve_thinking=false`, a new user turn removes reasoning from the
preceding tool cycle. Gufo retains the state before that cycle and processes
its changed suffix again.

A loaded Qwen vision sidecar is prepared while the model loads, before the RAM
cache is sized and before readiness: Gufo hashes the complete sidecar for image
cache identities and uploads the encoder weights, so neither happens in the
first image request and admission's free device memory already excludes them.
The weights stay resident even if no image arrives, including a sidecar
auto-discovered as `mmproj-BF16.gguf` in the model's directory or its parent.
The startup line `event=vision_prepared` reports `resident_bytes`,
`identity_ms` and `upload_ms`. Startup fails if the upload does not fit. Image
encoding scratch is still allocated per image.

`SIGINT` and `SIGTERM` cancel active requests and drain accepted disk writes
before exiting. An answer that was finished before is still written, for at
most 2 s. `--cache-disk DIR` defaults to 8 GiB retained on disk.

`--cache-disk-bytes` counts every file the cache manages,
including temporary files of unfinished writes and files a crash left
unreferenced. Restarting with a lower budget removes those first, then the
oldest checkpoints by creation order, until the directory fits; use history does not
survive a restart. One server owns the directory: a second one fails
at startup, after loading its model but before committing its RAM budget, with
an ownership error naming the directory. The lock does not wait: a restarted
server fails if its predecessor is still draining disk writes when the new one
finishes loading its model.
`--cache-disk-max-age` retires checkpoints not stored or restored within the
limit, at startup and while idle; see the
[cache reference](cache.md#component-cache-budgets).
Do not share a directory with another model server; the component cache removes
their checkpoint and temporary files too, including writes in progress.
The server ignores `--cache-disk-staging-bytes` and logs
`event=option_ignored`. Writes and restores stream each checkpoint through an
internal 8 MiB pinned buffer of 1 MiB pieces: writes move one piece at a time,
restores read and check eight pieces in parallel while copying others out.
Remove the option from Qwen27B and Flash-Next command lines.

For DeepSeek, `--cache-disk-staging-bytes 0` (the default) selects the
smaller of one eighth of available host RAM after model/session loading
(including cgroup limits) and the disk budget. This bounds queued
captures/writes and each disk read separately; it allocates nothing upfront.
Live model state and retained RAM snapshots have separate budgets.
Snapshots that exceed either limit are skipped with their required size and
available budget logged; live conversation reuse remains available. Existing
files that exceed the current staging limit are preserved subject to disk LRU
eviction and can be reused after restarting with sufficient staging.
Qwen27B streams large checkpoints through the same fixed 8 MiB staging buffer;
`--cache-disk-bytes` still needs to fit the retained checkpoints.

For a focused cancellation check, run
`python3 tests/functional/continuation.py --output /tmp/cache-check.json`
against a private server named `cache-test` on port 5815.
It checks interruption during reasoning and visible output, with and without
reasoning replay, and greedy/seeded sampling. Use
`--tools --discard-assistant` to exercise interrupted agent tool turns; add
`--prefix-repetitions 5500` for a roughly 50K-token prefix.
For persistence, enable `--cache-disk` before the check, restart the same server,
and add `--restore /tmp/cache-check.json`.
Use `--image /path/to/image.png` for Qwen image conversations.
Add `--append-image` to introduce the image after a cached text turn, and
`--reasoning-effort high` to check a specific thinking effort.
Each case continues for a third turn; repeat `--case NAME` to select only the
cases needed for a change.
The check requires exact snapshot and matched-history replay in memory. After a
restart, sampled output may vary when a disk restore re-prefills a gap; greedy
and zero-prefill restores still require equality. The report separates successful
validation (`status`) from observed assistant-message equality (`exact`) and its
requirement (`exact_required`). The SDK conversation suite checks cache bypass.

### Hardware compute queues

The gfx1151 command processor keeps eight compute queues mapped at once,
counted across every process on the device. Past that total the firmware
scheduler time-slices them even when all of them are empty: the GPU then
reports a busy engine at its top shader clock and draws about 26 W above idle
for as long as the processes live. Queues are claimed on a process's first HIP
dispatch and never released — neither `hipStreamDestroy` nor `hipDeviceReset`
gives one back — so the count is fixed at startup, and the first dispatch costs
two queues whatever the configuration. Four HIP processes is therefore the
ceiling on one device, gufo or otherwise.

Each server reads the queues already in use from
`/sys/class/kfd/kfd/proc/*/queues/*/type`, which is world-readable and so
includes processes gufo does not own. The limit is per GPU, so it leaves out
queues on a second GPU that the build has no kernels for. It then exports `GPU_MAX_HW_QUEUES` before
loading a model and logs a `queue_budget` event. That event is INFO-tier and
follows `--log-level` like the rest of the startup diagnostics; the
`queue_budget_exceeded` warning below is WARN-tier:

| Server | `GPU_MAX_HW_QUEUES` | Resident compute queues |
| --- | ---: | ---: |
| `serve llm` | 2 | 3 |
| `serve tts` | 1 | 2 |
| `serve asr` | 1 | 2 |
| `serve image`, `serve video`, `serve embedding` | runtime default | up to 5 |

Text and audio caps are measured to cost no throughput: `serve llm` is flat from
the runtime default down to a single queue at one and at four concurrent
requests, and both audio servers are flat within run-to-run noise. Image,
video, and embedding are unmeasured, so they keep the runtime default
unless the device is too busy to hold it.

A speech provider that overlaps work across streams can replace the audio cap
with `"serving": {"hardware_queues": N}` in its `extension.json`, for example
a TTS model that decodes audio on a second stream while it generates the next
patch. The server probes the model's provider before the first HIP dispatch
and uses that cap in place of 1. Providers that declare nothing keep 1.

The cap is only ever lowered to fit the free slots, never raised to fill them,
so a server's throughput does not depend on the order the servers started. A
`GPU_MAX_HW_QUEUES` set by the operator is always left alone, but it is still
checked: a cap of N resolves to at most N + 1 resident queues, so a value that
will not fit is reported even though it is honoured. When a server cannot fit,
it logs a `queue_budget_exceeded` warning and starts anyway.

### Reasoning controls

`--think auto` uses the model's default. Qwen27B and Flash-Next match the
official Jinja: thinking enabled, `xhigh` effort, prior reasoning preserved.
Use `--think off` or `chat_template_kwargs.enable_thinking=false` for direct
answers. DeepSeek defaults to thinking with `high` effort. Quality comparisons
must use the same reasoning mode and effort.

`--reasoning-budget N` caps reasoning at N tokens on Chat, Responses and
Messages requests, as in llama.cpp: `-1` (the default) is unlimited and `0`
ends reasoning at once. Chat and Responses override it per request with
`reasoning_budget_tokens` (`-1` keeps the server default), and Messages with
`thinking.budget_tokens` when `thinking.type` is `enabled`. Tokens are counted
from the reasoning start, including the newline after Qwen's `<think>`. Once
the budget is spent and the last token completes its UTF-8 character, the
model's reasoning end is forced: `\n</think>` for Qwen, `</think>` for DeepSeek.
For an ASCII Qwen response that reaches the cap, N generated reasoning tokens
precede `</think>`. A natural end can use fewer tokens, and completing a UTF-8
character can require more. A Qwen `<tool_call>` also ends reasoning. The budget
covers the initial reasoning phase. Later `<think>` spellings remain literal
answer or tool-argument data, consistent with Gufo's response framing.

Chat and Responses also accept llama.cpp's older `thinking_budget_tokens`
spelling for existing clients; a non-null `reasoning_budget_tokens` takes
precedence. Request budgets must fit a signed 32-bit integer; Messages budgets
must also be positive. The server does not automatically reserve part of
`max_tokens` for the answer: clients must set a smaller reasoning budget when
they need that room.

Keep `reasoning_effort` (Chat) or `output_config.effort` (Messages) consistent
across turns while thinking is enabled: Qwen and DeepSeek render the effort
instruction into the prompt, so changing it changes the prompt prefix and can
force a full conversation prefill.

`POST /v1/chat/completions` accepts top-level `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and Pi/llama.cpp-style
`chat_template_kwargs`:

```json
{
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high",
    "preserve_thinking": false
  }
}
```

Pi's native DeepSeek request shape is also accepted:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

`thinking.type` accepts `enabled` or `disabled`. DeepSeek also accepts
`thinking_mode` (`thinking`, `chat`, or `auto`) in `chat_template_kwargs`.
Conflicting controls return `invalid_reasoning`. In template kwargs,
`enable_thinking=false` suppresses the configured effort, matching Qwen's
Jinja; a non-off top-level `reasoning_effort` explicitly enables reasoning.
Generated reasoning is returned as `reasoning_content` in ordinary and
streaming Chat Completions responses. Per-model effort mappings and history
policies are documented in the model cards under `docs/models/`.

The server uses compiled model-specific formatters and validates recognized
artifact template hashes during model loading. It does not accept custom Jinja
or claim to enforce a reasoning-token budget.

Diagnostic telemetry is limited to status, token counts, timing, and
cancellation state. It must not contain prompt text, model paths, machine
identity, request IDs, or token IDs.

Pass the supported GGUF or safetensors directory through `--model`, with the
matching projector or speculative sidecar where needed. Loaders validate
tensor inventory, dimensions, quantization and tokenizer metadata. Model
artifacts supply weights and metadata; executable kernels and templates are
compiled into Gufo. See [model cards](../models/README.md) for concrete paths
and supported modes.

## Process and State Ownership

HTTP workers submit requests through the `gufo-text-backend` crate. The text
scheduler owns request state and serializes model execution. Model runners own
weights, tokenization, prefill/decode, speculative verification and complete
cache snapshots. HTTP handlers do not implement model kernels.

## Endpoint Set

### Text endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models` | List loaded model aliases and capabilities |
| `POST` | `/v1/responses` | Text/images, structured output, optional SSE streaming |
| `POST` | `/v1/chat/completions` | Main chat, streaming, image and tool API |
| `POST` | `/v1/completions` | Optional legacy text completion adapter |
| `GET` | `/health` | Process liveness and GPU context (aliases: `/v1/health`, `/healthz`, `/`) |
| `GET` | `/ready` | Model and backend readiness (aliases: `/v1/ready`, `/readyz`) |
| `GET` | `/metrics` | Prometheus-format operational metrics (text LLM, embedding, ASR, TTS and rerank serving) |

### Other model services

| Method | Path | Condition |
| --- | --- | --- |
| `POST` | `/v1/embeddings` | EmbeddingGemma 2 serving is configured with `gufo serve embedding`.  A text server answers 501, and other servers answer 404 |
| `POST` | `/embeddings`, `/embedding` | llama.cpp's non-OpenAI embeddings form, on the same `gufo serve embedding` process; other servers answer 404 |
| `POST` | `/v1/audio/transcriptions` | An STT implementation is compiled and loaded |
| `POST` | `/v1/audio/speech` | A TTS implementation is compiled and loaded |
| `GET` | `/v1/realtime` | `serve asr`: transcription sessions, and spoken conversations for models that hear and speak |
| `GET` | `/voice` | `serve asr` with a conversational model: a browser client of `/v1/realtime` |
| `POST` | `/v1/systemone` | A decision model is configured with `gufo serve decision` |
| `POST` | `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` | A reranking model is configured with `gufo serve rerank`. A text server answers 501, and other servers answer 404 |
| `POST` | `/v1/images/generations` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/images/edits` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/sdapi/v1/txt2img`, `/sdapi/v1/img2img` | Image serving is configured; the [A1111 image API](#a1111-image-api). A text server answers 501 |
| `GET` | `/sdapi/v1/loras` | Image serving is configured; lists `--lora` adapters. A text server answers 501 |
| `GET` | `/sdapi/v1/options`, `/sdapi/v1/sd-models`, `/sdapi/v1/samplers`, `/sdapi/v1/schedulers`, `/sdapi/v1/upscalers`, `/sdapi/v1/latent-upscale-modes`, `/sdapi/v1/progress` | Image serving is configured; A1111 discovery |
| `POST` | `/sdapi/v1/options` | Image serving is configured; accepts the loaded `sd_model_checkpoint` |
| `POST` | `/v1/videos` | A validated operator-supplied MiniMax H3 checkpoint is configured |
| `GET` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |
| `GET` | `/v1/videos/{id}/content` | The requested MiniMax H3 job completed |
| `DELETE` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |

As in llama.cpp, vLLM, TEI and Ollama, these routes ignore request fields they
do not know, so a client that adds one still works. Known fields whose behavior
a route cannot provide, such as transcription timestamps or video
reference-image conditioning, are refused with 400 rather than dropped.

Use `gufo serve image --model SNAPSHOT_DIR` for
[Qwen-Image-2.1](../models/qwen-image-2.1.md). Generation accepts JSON;
editing accepts multipart PNG/JPEG references. Both return base64 PNG data
and work through llama-swap's image routes. LoRA adapters registered with
`--lora NAME=PATH` are selected per request with the `loras` field; see
[LoRA adapters](../models/qwen-image-2.1.md#lora-adapters). Flat
`negative_prompt`, `guidance_scale` and `strength` fields (and a base64 `image`
start image on generations) select classifier-free guidance and image to image
on both routes. A `mask` upload on edits (transparent pixels repaint) selects
inpainting; it counts toward the uploads' bytes and pixels. Below full strength
or with a mask, the first image of an edit is the start image and further
images stay references; a provider that does not
declare the `guidance`, `image_to_image` or `inpainting` capability refuses
them with 400, and a request that does not fit into free device memory returns
503. See
[Settings](../models/qwen-image-2.1.md#settings).

Qwen3-TTS serving is enabled with a dedicated model process. All three 12Hz
1.7B variants are supported; the variant is detected from the checkpoint's
`tts_model_type` and determines both the advertised model id and the request
fields that are required:

```sh
./result/bin/gufo serve --port 8080 tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

Start ASR separately with `gufo serve asr --model DIR`. Both speech
commands accept `--model`, `--context`, and `--served-model-name`, plus the
shared HTTP options. Context defaults are 4096 for TTS and 1024 per chunk
for ASR. Route separate model processes through llama-swap when one public
API URL should offer both synthesis and transcription.

| Variant | Model id | Voices | Additional required fields |
| --- | --- | --- | --- |
| CustomVoice | `qwen3-tts-12hz-1.7b-customvoice` | `talker_config.spk_id` names | `voice` |
| VoiceDesign | `qwen3-tts-12hz-1.7b-voice-design` | `voice-design` | `instructions` |
| Base | `qwen3-tts-12hz-1.7b-base` | `voice-clone` | `reference_audio`, plus `reference_text` unless `voice_clone_mode` is `speaker_embedding_only` |

`GET /v1/audio/voices` lists the advertised voices. CustomVoice exposes the
speaker names in `talker_config.spk_id`, while VoiceDesign and Base expose a
single placeholder name because their timbre comes from `instructions` or
`reference_audio` per request.

A Base checkpoint can additionally advertise operator-registered named voices,
so clients select a speaker by name instead of uploading a reference clip on
every request:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav
```

`--voice NAME=PATH` is repeatable. The reference transcript comes from
`--voice-text NAME=<transcript or path>`, which is also repeatable and may
appear before or after its matching `--voice`:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/persist/models/audio/clear-english-voice.txt
```

A `--voice-text` value that names an existing file is read for its contents;
anything else is used as the transcript itself. Resolution order is
`--voice-text`, then a `.txt` sidecar beside the WAV
(`clear-english-voice.txt` for the example above), and with neither the preset
falls back to `speaker_embedding_only` cloning, which needs no transcript.

`--voice-lang NAME=LANGUAGE` binds a language to a voice. It supplies the
default when a request omits `language`, so a caller naming an Italian voice
does not have to repeat it -- without this the request would fall back to the
global `english` default and synthesize the voice in the wrong language. An
explicit request `language` still wins, so a voice can be driven in another
language deliberately.

A transcript that does not match its reference audio is worse than no
transcript: synthesis runs to the `max_new_tokens` cap, so a short input can
return several minutes of unusable audio. Preset names join
`voice-clone` in `/v1/audio/voices`, and a request naming a preset must not
also send `reference_audio`, `reference_text`, or `voice_clone_mode` --- the
preset already supplies them. Presets require a checkpoint that supports
reference presets (such as Qwen3-TTS Base); CustomVoice selects a trained
embedding and VoiceDesign is driven by `instructions`, so neither has anything
to apply them to. A request that omits `voice` gets the model's declared
default voice (such as `voice-clone`), falling back to the first name in
`/v1/audio/voices`; a preset is never chosen implicitly.

`POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`,
`speed`, `language`, `instructions`, `seed`, `max_new_tokens`, `greedy`,
`stream_format`, talker `temperature`/`top_k`/`top_p`/`repetition_penalty`, and
predictor `subtalker_dosample`/`subtalker_temperature`/`subtalker_top_k`/`subtalker_top_p`.
Checkpoints that support reference conditioning additionally accept
`reference_audio`, `reference_text`, `voice_clone_mode`.
Unknown fields are ignored. `response_format` supports buffered `wav` and
streaming `pcm`; `stream_format: "sse"` emits OpenAI audio events with base64
PCM. `speed` supports `1.0` only; input is capped at 16384 UTF-8 bytes and
`max_new_tokens` at 8192 (default 3000). Output is mono 16-bit PCM at the
model's output sample rate (24 kHz for Qwen3-TTS).

`GET /v1/audio/speech/stream` upgrades to the vLLM-Omni incremental-text
WebSocket protocol. [TTS streaming examples](../models/qwen3-tts.md#sampling)
cover per-session configuration, audio events and optional sentence/clause
segmentation. Without segmentation, a streamed utterance on a concurrent
runner that reports `SupportsTextStreaming()` passes the text deltas to one
running synthesis (`SynthesisRequest::next_text`) instead of waiting for
`input.done`; behind the one-at-a-time gate that wait would hold every other
request. Qwen3-TTS then uses the dual-track prompt, cuts the text only where
no token can span the cut and projects each text token alone, so the codes do
not depend on how the text arrived (they differ from the HTTP prompt's). A
Base clone with a transcript adds one text token, the transcript's first, to
every reference codec row (12.5 per second), as upstream does. It holds no
slot until the text covers those rows, and a text that ends before that runs
like an HTTP request. A slot waiting for text sits out of the batch. Live
requests leave one slot for the rest and have their own queue bound;
`--max-connections` still bounds live sessions together with every other
connection. The session's
16384-byte utterance cap bounds the queued text. Qwen3-TTS fails a live
request that gets no text for 10 seconds (before its first word, while
queued or while its slot waits), whose slot has waited 10 minutes in total
(`TextWait::kTotalLimit`; a long text at fewer than about two tokens per
second can reach it), or whose speech ends (EOS or
`max_new_tokens`) before text it has received; the synthesis thread then
reports the error itself and closes the socket (1011). Otherwise output
streaming does not change model prompt construction.
HTTP/1.1 streams use chunked transfer encoding; failed generation omits the
terminal chunk so clients can detect truncated audio. SSE also reports an error
event, while WebSocket speech reports an error without `audio.done`.

Qwen3-ASR serving uses its own model process:

```sh
./result/bin/gufo serve asr \
  --model /var/llms/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/<revision>
```

`POST /v1/audio/transcriptions` accepts OpenAI-compatible multipart fields
`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, and
`max_tokens`, and `stream`. The native route is deterministic (`temperature=0`)
and supports `json`, `text`, `verbose_json` and `diarized_json`. `stream=true` with JSON emits
OpenAI transcript delta/done events. Long uploads are split within model
capacity; `max_tokens` applies per chunk. A request without `max_tokens`
(OpenAI clients omit it) gets the provider's `DefaultNewTokens()`, 256 by
default, as do realtime transcription turns; `max_tokens` is bounded by the provider's `MaximumNewTokens()`, 512 by
default. A provider whose default is zero or above its maximum fails to load.
With `response_format=verbose_json`, pass `timestamp_granularities[]=word` or
`timestamp_granularities[]=segment` to select one kind of timing. Repeat the
field to request both. Omitting it keeps all available timings. The server
only returns rows the provider supplies. It still checks all timestamps
and reports incomplete alignment even when you select just one kind.
Other response formats reject this option. Logprobs (`include[]`) are
unsupported. Gufo ignores unknown fields.
Serve decodes the `file` (WAV, FLAC, MP3, Ogg Vorbis or Opus, WebM Vorbis or
Opus, M4A/MP4 AAC, ALAC or Opus, raw AAC; up to 8 channels, 192 kHz and the
provider's `MaximumAudioSeconds()`, 30 minutes by default) and passes every provider
mono audio at its `InputSampleRate()`, so extensions take the same formats as
Qwen3-ASR. The upload is resampled once, straight from its own rate. At the
default 16 kHz the provider gets `pcm16k`. At any other rate, from 8 to 192 kHz,
it gets a mono float32 WAV in `wav`. A 48 kHz upload sent to a 24 kHz provider
thus keeps its 8–12 kHz band, which a 16 kHz step would remove. A `file`
that cannot be decoded returns 400 `invalid_audio_input` before the provider
runs. A provider can report the same error with `invalid_audio`. If it
rejects a prompt, language or other request field with `invalid_request`,
the server returns 400 `invalid_transcription_request`. An open stream sends
the corresponding code in an error event. Other provider failures return
500 `transcription_failed`.
A longer `MaximumAudioSeconds()` doesn't raise the request body limit or the
CLI's 256 MiB file limit.

The default 128 MiB request body limit covers an hour of 16 kHz mono
PCM16 WAV (about 115 MB) or 128 kbit/s MP3 (about 58 MB). An hour of
24 kHz mono PCM16 WAV takes about 173 MB. Allow space for the multipart
fields as well as the recording. Larger requests get 413
`payload_too_large` before decoding. To raise the limit to 256 MiB, pass
the server option before the modality.

```sh
./result/bin/gufo serve --max-request-bytes 268435456 asr --model <model-dir>
```

Use `response_format=diarized_json` for speaker-labelled segments. Each
`transcript.text.segment` has a string `id`, a `speaker`, `text` and `start`
and `end` times in seconds. Overlaps are preserved. When the provider gives
speaker activity separately from aligned words, each labelled word gets its
own segment. Unlabelled speech stays in the full transcript. The response
reports `speaker_count`, the distinct labels on the returned segments.
This counts attributed speakers only. The `diarization_status` is `complete`
when all reported speech rows have labels, `partial` for missing labels or
unaligned words in the word fallback, and `unavailable` when no transcript
text could be attributed. Silence with no rows has no status. A complete
set of labels can still accompany an incomplete decoding. Provider
`alignment_status` and `unaligned_words` are preserved when present.
Usage measures audio duration in seconds.
With `stream=true`, the server sends text deltas, then the validated segment
events after decoding and finally `transcript.text.done` with the full result.

`verbose_json`, the streamed `transcript.text.done` event and
`gufo transcribe --format json` (schema `gufo.transcription.v1`, whatever the
provider) carry the provider's typed result:

- `segments` and `words`: start and end seconds from the beginning of the
  input, the text (`text` for a segment, `word` for a word) and an optional
  anonymous `speaker`. Overlapping speakers stay separate rows. Each segment
  also has an integer `id`, its position in `segments`, as in OpenAI's
  `verbose_json`.
  `segment_timestamp_source` and `word_timestamp_source` name the origin of
  the times: `native`, `forced_alignment` or `chunk_bounds`. A provider
  without timing returns `segments: []` and no `words`.
- `incomplete`, `alignment_status`, `unaligned_words` and
  `timestamp_failure_reason` when decoding or alignment did not finish.
- `inference_provenance`: the provider's evidence of the backend and device
  that ran the audio encoder and the text decoder, whether that execution was
  verified, and whether it could have fallen back to the CPU. A selected
  backend alone is not evidence.
- `generated_tokens` when the provider reports an exact count without token
  IDs, and `raw_model_text`, the provider's non-empty
  `TranscriptionResult::decoded`, only when the provider opts in with
  `report_raw_model_text`. Qwen3-ASR doesn't: its decoder output holds an
  internal language prefix.

The host never invents times or speakers. It clamps a bound at most 1 s
outside the audio to its start or end, which absorbs frame and chunk rounding.
Any other non-finite, negative, reversed or out-of-range bound, an empty
speaker or a missing timestamp source keeps the transcript but drops every
time: `segments` is empty, `words` is absent, `incomplete` is `true` and
`timestamp_failure_reason` names the first rejected row. When streaming, an
error event replaces `transcript.text.done` if the final text revises a
streamed prefix. Deltas stay provisional until the done event. The
`X-Gufo-ASR-Backend` header, buffered or streamed, and the CLI's `backend` come from the provider's `BackendName()`, `native-hip` by default.

`GET /v1/realtime?intent=transcription` upgrades to OpenAI's manual-commit
transcription WebSocket interface. [ASR streaming examples](../models/qwen3-asr.md#streaming-a-file)
describe PCM format, append/commit/clear, event IDs and limits. WebSockets use
the same connection limits as HTTP. Messages are
bounded to 4 MiB, queued input to 8 MiB/128 messages, and unconsumed output to
a five-second socket timeout. Native generation observes close/disconnect;
no per-server streaming flag or extra model is required.

Models with live transcription stream text deltas while audio is still being
appended, when the session has no prompt and no language or English; the
stream receives that language (`LiveTranscriptionOptions`). Other sessions
transcribe each buffer after its commit. Committed 24 kHz buffers, here and
in a conversation's input transcription, reach the provider at its
`InputSampleRate()` as uploads do; live streams get the 24 kHz audio. Also, `turn_detection: {"type": "server_vad"}` lets the server find
turns (`input_audio_buffer.speech_started`/`speech_stopped`, then the
commit). Without `intent`, models that hear and speak hold an OpenAI Realtime
conversation on the same path: audio and text input, streamed text and 24 kHz
speech replies, function tools, `response.cancel`, interruption by user
speech and `conversation.item.truncate`. With
`audio.input.transcription` (whose `model`, when present, is the served model
ID or one of its aliases), the served model transcribes each committed audio
buffer before any reply, sending
`conversation.item.input_audio_transcription.delta` and `.completed`, or
`.failed`; a reply waits for its transcript. Spoken `conversation.item.create`
messages are not transcribed. `output_modalities` with both `"audio"` and
`"text"` speaks, as `["audio"]` does. A named `audio.output.voice` must be one
the conversation lists (`VoiceConversation::voices()`), and
`conversation.item.delete` removes any system message item, or the latest
item when it is a user message that nothing followed and the conversation
implements `DeleteUserTurn`; other requests get an error event. System
message items (`role: "system"`, `input_text` parts) join the session's
instructions in order until deleted; while the user speaks they apply once
the turn closes. With `item_features().system_messages` they are messages
instead, as described below. `response.create` takes `metadata` (echoed in
`response.created` and `response.done`) and, when the conversation supports
response options, `instructions` for that reply, `tool_choice` `none` or
`tools: []` (the session's tools may be repeated), and `conversation: "none"`
with an empty `input` for an out-of-band reply that leaves the conversation
unchanged. `tool_choice` `none` also applies to a session. The handshake selects the
`realtime` subprotocol a client offers. `GET /voice`, served when the model
holds conversations, is a browser client for it. Event-level behavior is
documented by the model's provider (for example the LFM3-Audio extension).

A [continuous duplex](../server/audio.md#continuous-duplex) provider
selects `kListening` or `kReplyReady` throughout the connection in
`VoiceConversation::duplex_state()`. The default `kTurnBased` keeps
manual commits and ordinary turn detection. The host advertises
`duplex_unit_samples()` on open. The provider owns and bounds partial
audio. The 120-second limit applies per append here, subject to the
smaller WebSocket message limit and any provider limit.

The worker passes validated input to `AppendAudio` and invokes `Respond`
on `kReplyReady`. Set `Reply::turn` to `kContinues` to keep the current
response open, `kEnded` to finish normally or `kYielded` to cancel playback
when the model gives the floor back. Calls returned with a yield are still
published, and so are calls from a `Respond` that returned before it saw a
cancel. Only a reply that reports `cancelled`, `incomplete` or an error drops
its calls. Keep tool call IDs unique throughout the session. Gufo checks only
pending calls. Cancellation leaves published calls pending.
`AddToolOutput` receives the original ID and result on
the worker, including when results arrive out of order.

The reader continues to queue input during inference. Duplex cancellations
share the queue byte limit and take priority over waiting audio. The worker
calls `Interrupt` between provider calls, including after an append before
it streams a reply. Bound work inside `AppendAudio` as it cannot poll
for cancellation. Clients should flush playback immediately.

User messages, system messages and continuous tool results reach
`VoiceConversation::AddItem` with their ID. The default forwards text to
`AddUserText` or `AddToolOutput`. Turn-based tool results still arrive
together through `AddToolOutputs`. `item_features()` is read once on open and
sent as [`item_features`](../server/audio.md#pictures-system-messages-and-consumed-items)
in the session, beside `duplex`; clients see it when one feature is true.

- `images`: `AddItem` also gets pictures, as the encoded file with a detail of
  low, high or auto. Gufo checks the data URL, its media type and its base64,
  at most 3 MiB per message, but doesn't decode the file.
- `system_messages`: a system item goes to `AddItem` and `Configure` isn't
  called. In a turn-based conversation it can't arrive while the user speaks.
- `consumed`: the worker calls `TakeConsumedItems` after each event, before it
  starts a reply, and after each `Respond`. It sends
  `conversation.item.consumed` once per accepted item and ignores other IDs. An
  ID can't be reused while its item is unread.

`AddItem` is the only place to refuse an item, so check it completely there,
including whether there is room. An accepted item waits until the model reads
it, also across `Interrupt` and `ClearAudio`.

`POST /v1/systemone` (`gufo serve decision`) answers one JSON decision
request with the loaded model; a `model` field, when present, must name it.
Malformed JSON and requests the model rejects return 400; an input that the
runner reports as longer than its context (`DecisionInputTooLongError`) returns
400 `context_length_exceeded`, as on the other routes. Requests are serialized
over the one loaded model. A runner may take several that wait together
(`DecisionRunner::MaxBatch`), in the order of their arrival; this changes no
answer. A request whose client disconnects while it waits for its turn never
reaches the model and is recorded as 499 `cancelled`; a runner whose
`MaxBatch()` is 1 may also stop a running request through
`DecisionRunner::DecideCancellable`, recorded the same way. Runners that ignore
the check, and batches, finish once started. A `DecisionCancelledError` while
the client is still connected is a failure, 500 `decision_failed`.

The MiniMax H3 subset follows the asynchronous OpenAI-style video resource
shape and is versioned independently as `gufo.video-api.v1`. Its frozen
presets and numerical qualification are documented in the
[H3 upstream contract](models/minimax-h3/QUALITY.md).
Create requests accept both `application/json` and OpenAI-client-compatible
`multipart/form-data`; duplicate form fields other than `references`, malformed
boundaries and unsupported media types fail explicitly.
`src/protocol/video_request` decodes the body and the video route in
`src/serving/api/router` checks the output format; it asks the C++ provider
about the preset, its parameters, the keyframes and the references.
Optional `first_frame` and `last_frame` anchors condition generation on a
keyframe, alone or together: a base64 PNG, JPEG or WebP data URL in JSON, or a
file part in multipart. Remote URLs are not fetched. With an anchor, `size`
sets the pixel budget and the first keyframe (or a lone last one) sets the
aspect ratio, so the video follows the keyframe's shape instead of being
squeezed into `size`; the job telemetry reports the generated canvas. A
keyframe outside 1:4 to 4:1 fails the job. An anchor that is not a
data URL or upload, is empty, exceeds 20 MiB, or does not decode returns 400
`invalid_frame_image`. `input_reference` is not supported and returns 400
`unsupported_input_reference`. See
[keyframe conditioning](models/minimax-h3/README.md#cli-and-server).
`references` is an ordered list of up to 12 images, videos and sounds: an array
of base64 data URLs in JSON, or repeated file parts in multipart. The content,
not the name or the media type, decides what a file is. Each may have 20 MiB,
and all together must fit in `--max-request-bytes`. The model checks the files
before the job is queued: a count, length or combination outside its limits, a
file that does not decode, a keyframe beside them, or a server without the
Ref2VA transformer returns 400 `invalid_references`. See
[reference conditioning](models/minimax-h3/README.md#reference-conditioning).
`gufo.aspect_ratio` (`"9:16"`, from 1:4 to 4:1) reshapes the canvas of `size`
within its pixel budget; beside a keyframe it returns 400
`invalid_aspect_ratio`.
H3 accepts `seconds` as a JSON number or string (including multipart), at
`512x512`, `1344x768` or `960x544`; the last one selects `turbo-960x544`, and
every Turbo preset answers 400 `invalid_preset` on a server without a LoRA.
`gufo.steps` (2 to 100) replaces the preset's number of denoising steps.
Durations from 4 to 15 seconds are converted to 24-fps frames
and rounded up to the official VAE grid (`17n + 5`), as upstream does: 4 → 107
frames, 5 → 124, 10 → 243, 15 → 362. An explicit `gufo.frames` must match the
aligned duration.
Without `seconds` (or with `null`), the video is as long as the sound of its
references, as upstream: exactly one of them must have sound, a video's
soundtrack included, of 4 to 15 seconds. The job then reports that length as
its `seconds`. Otherwise the request returns 400 `invalid_references`, or
`missing_required_parameter` when it has no references.
The one-second/22-frame diagnostic extension remains available.
The prompt, its references and the video may take 262,144 rows together. HTTP
request bodies remain bounded by `--max-request-bytes`; a prompt that exceeds
the rows fails the asynchronous job before prompt-encoder weights or
activations are allocated.
The bounded worker retains prompt text only in volatile queued or active
request memory, persists only its SHA-256 digest, and wipes both source and
active string storage after transfer and completion. Completed MP4s are probed
for H.264/AAC codec, geometry, rates, duration, and A/V synchronization before
atomic publication.

## A1111 image API

`gufo serve image` also speaks the AUTOMATIC1111 Stable Diffusion WebUI API
(`/sdapi/v1/*`) in the dialect of stable-diffusion.cpp's server
(`examples/server/routes_sdapi.cpp`), so A1111 clients such as Open WebUI
(image engine "Automatic1111"), SillyTavern ("Stable Diffusion WebUI") and
llama-swap setups written for sd.cpp work unchanged. It is a separate API
layer (`src/serving/api/router/src/sdapi.rs`) with its own schema, responses and errors;
it shares only the image service (`src/serving/vision/image_service`) with its
generation loop, the image inputs and adapters (`painter.rs`) and the request
decoder (`src/protocol/image_request`, with separate `openai.rs` and `sdapi.rs`
modules) with the OpenAI routes (`images.rs`).
Neither API reads the other's
fields: `cfg_scale` or `lora` on `/v1/images/*`, and `guidance_scale`,
`loras` or `size` on `/sdapi/v1/*`, are unknown fields and ignored.

`txt2img` and `img2img` take JSON. Defaults are the model's, not A1111's
processing defaults; `null` counts as omitted.

| Field | Behavior |
| --- | --- |
| `prompt` | Required; empty answers `400 {"error": "prompt required"}`. `<lora:...>` tags stay literal text |
| `negative_prompt` | Default `""`; forwarded |
| `cfg_scale` | Forwarded as given (A1111 clients send 7), 0 to 100. Omitted uses the model default (1, unguided, for Qwen-Image-2.1 and Turbo, so a negative prompt alone has no effect) |
| `steps` | 2 to 100; omitted uses `--steps-default`, else the checkpoint default (40; Turbo accepts only 8) |
| `seed` | Integer; negative or omitted is random. Batch images use consecutive seeds |
| `width`, `height` | Positive; multiples of 32, at most 4096 per side and 4.5 megapixels. `txt2img` default 1024 × 1024 |
| `batch_size` | Image count, 1 to 10 (default 1). `n_iter` is ignored |
| `lora` | Adapter list; see below |
| `init_images` | `img2img` only, required: the first entry, as base64 or a base64 data URL; URLs are not fetched |
| `denoising_strength` | `img2img` only: clamped to 0.01–1; omitted or negative is 0.75, as in sd.cpp and A1111. Ignored by `txt2img` |
| `mask` | `img2img` only: inpainting mask of the init image, as base64 or a base64 data URL, at its size. White (by luma) repaints, the rest is kept; init image and mask share the 32-megapixel budget; 400 if no pixel is repainted or the model does not declare `inpainting` |
| `inpainting_mask_invert` | `img2img` with `mask`: 1 repaints black instead, 0 (default) white |
| `sampler_name`, `scheduler`, `clip_skip`, `enable_hr`, `hr_*`, `alwayson_scripts`, `mask_blur`, `inpainting_fill`, `inpaint_full_res`, other fields | Ignored |

Without `width` and `height`, `img2img` uses the init image's size on the
32-pixel grid, scaled down to the size limits; one given side keeps its aspect
ratio. As in stable-diffusion.cpp, `steps` is the schedule length and
`denoising_strength` selects how much of it runs (the last `steps × strength`
steps), without A1111's step-count rewrite.

The response is `{"images": [base64 PNG, ...], "parameters": <request echo>,
"info": "<JSON string>"}`. `info` follows sd.cpp's `prepare_info_field`:
`prompt`, `negative_prompt`, `seed`, `cfg_scale`, `width`, `height`, `steps`,
`sampler_name` (`Euler`), `version` (`gufo`), `denoising_strength` for
`img2img`, and the per-image arrays `infotexts` (A1111 parameter text),
`all_prompts`, `all_negative_prompts`, `all_seeds` and `generation_info`
(`seed`, `steps_run`, `loras`, `total_ms`). An omitted `cfg_scale` reports the
scale the runner applied (`ImageMetrics::guidance_scale`), or `null` if the
runner does not report it; an omitted `steps` reports `--steps-default` if
set, else `null` below full strength, where the schedule length is not visible
to the host.

`lora` follows sd.cpp: `[{"path": ..., "multiplier": 1, "is_high_noise":
false}]`, where `path` is a `path` from `GET /sdapi/v1/loras`. An array
(including `[]`) replaces the `--lora-default` set; omitted or a non-array
value keeps it. Non-object entries are skipped; repeated paths sum their
multipliers. An unknown path answers `400 {"error": "invalid lora path:
..."}` and a missing one `lora.path required`. `is_high_noise` entries select
the second stage of two-stage models; single-stage Qwen-Image validates and
skips them. Gufo's bounds apply: at most 16 adapters and summed multipliers at
most 10 in magnitude.

Errors are `{"error": message}`: 400 for invalid requests, 405 for the wrong
method, 404 for other `/sdapi/v1/` paths, 503 when the request does not fit
into free GPU memory and 500 for generation failures. A 503 because the GPU was
lost adds `"status": "device_lost"`.

Discovery answers what A1111 clients read before generating:
`GET /sdapi/v1/options` returns `{"samples_format": "png",
"sd_model_checkpoint": <served model>}`; `POST` accepts the served model or an
alias as `sd_model_checkpoint` (400 otherwise) and ignores other settings.
`sd-models` lists the served model (`title`, `model_name`, `filename`, with
`hash`, `sha256` and `config` null). `samplers`, `schedulers` and `upscalers`
list the single choice each (`Euler`, `default`, `None`) and
`latent-upscale-modes` is empty. `progress` reports no step progress or
preview: `state.job_count` counts generations running or waiting, so clients
that wait for an idle server do not wait forever.

Deliberate differences from stable-diffusion.cpp: no `sd_cpp_extra_args`,
`<lora:...>` tags, `extra_images`, highres fix, ADetailer, previews or
interrupt; masks repaint latent blocks (see the model's settings) without
`mask_blur`; samplers, schedulers and `clip_skip` are ignored; an omitted
`cfg_scale` is the model's default instead of sd.cpp's engine-wide 7; URL init
images are never fetched (A1111's `api_enable_requests` setting has no
equivalent); `img2img` requires `init_images`; wrong field types answer 400
instead of 500; batch and adapter bounds are Gufo's.

## Embeddings

EmbeddingGemma 2 (`google/embeddinggemma-2`) serves text, image, video and audio embeddings from its own model process.  It is a 768-dimension, BF16, 8192-token-context encoder:

```sh
./result/bin/gufo serve --port 8080 embedding --model /persist/models/embeddinggemma-2
```

`--model` must name an EmbeddingGemma 2 checkpoint directory, and `--served-model-name` overrides the default model ID `embeddinggemma-2`.  The process refuses to start on any other directory and in a build without the HIP backend.  There is no `--sessions` or `--context` option, because requests share one encoder.  Requests that wait for the device share batches of up to 8,192 tokens, except that a request with an image, video or audio runs in a batch of its own.  When the device is free, the oldest waiting request runs one batch for itself and the requests behind it.  The batch takes whole requests in arrival order until the next one does not fit or has an image, video or audio.  A lone request runs at once.  A request that fits in one batch never spans two.  A request larger than one batch is split, and after each of its batches it goes behind the requests that arrived meanwhile, so a short request waits for at most one batch of a long one.  Route this process through llama-swap when one public URL should offer embeddings alongside text, speech, or images.

`POST /v1/embeddings` follows the OpenAI request shape:

```json
{
  "model": "embeddinggemma-2",
  "input": ["task: search result | query: how do I cook rice?",
            "title: none | text: Rinse the rice, then simmer it covered."],
  "encoding_format": "float",
  "dimensions": 256
}
```

The response holds one embedding per input in request order:

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, "..."]},
    {"object": "embedding", "index": 1, "embedding": [0.0098, 0.0311, "..."]}
  ],
  "model": "embeddinggemma-2",
  "usage": {"prompt_tokens": 41, "total_tokens": 41}
}
```

- `input` is required.  It is a string or an array of 1 to 2048 strings or typed content objects.  The server rejects empty strings.  Token-array input, meaning integers or arrays of integers, is not supported and returns 400 `unsupported_input`, so send text.
- `model` is optional, and an empty name selects the served model.  Any other name must equal the served model ID, or the request returns 404 `model_not_found`.
- `encoding_format` is `float` by default or `base64`.  Base64 carries the little-endian float32 bytes of the vector, as OpenAI's SDKs expect.  The server writes floats with enough digits to round-trip a float32 exactly.
- `dimensions` is optional and must be 128, 256, 512, or 768, which is the default.  Any other value returns 400 `invalid_dimensions`.  A smaller value keeps the leading components of the normalized vector, which is Matryoshka truncation, and renormalizes them to unit length.
- `user` is accepted and ignored when it is a string, and a non-string `user` returns 400 `invalid_parameter_type`.
- `prompt_name` is optional; see task prefixes below.
- `video_options` optionally selects video FPS, frame cap, overflow strategy, timestamps and the per-frame vision budget (`max_soft_tokens`: 70, 140, 280, 560 or 1120; 140 is the default); see [video inputs](models/embeddinggemma-2/README.md#video).
- `mm_processor_kwargs` is optional, as in vLLM.  Its only key, `max_soft_tokens`, selects the image budget of the checkpoint's `Gemma4ImageProcessor` for every image of the request: 70, 140, 280 (the default), 560, or 1120 soft tokens.  Absent, null or empty `mm_processor_kwargs` keeps the default. Any other key or value returns 400 `invalid_mm_processor_kwargs`, and a non-object returns 400 `invalid_parameter_type`. Video frames keep their separate budget, `video_options.max_soft_tokens`. The 32-image request cap is a server resource limit across all inputs, independent of the selected budget; see [image limits and memory](models/embeddinggemma-2/README.md#images).
- `truncate` is optional and `false` by default; see the token limit below.  A non-boolean `truncate` returns 400 `invalid_parameter_type`.  As in llama.cpp, TEI and vLLM, the server ignores members it does not know.
- As in llama.cpp, `embd_normalize` and `content` are accepted here too; see the native route below.  A request with `content` and no `input` gets the native response.
- Every vector is mean-pooled and L2-normalized, so the dot product of two vectors is their cosine similarity.
- Each input may hold at most 8192 tokens, counting the `<bos>` and `<eos>` markers the tokenizer adds.  By default the server refuses longer inputs instead of truncating them, with 400 `context_length_exceeded`, and the message names the input index.  With `"truncate": true` it keeps the first 8190 tokens of each longer input between the markers instead; only `--max-request-bytes` then limits a text input's length.  An input with images, video or audio is truncated only when all of its media tokens fit in the kept tokens; otherwise it is still refused.  `usage.prompt_tokens` and `usage.total_tokens` count every token embedded for every input, markers included.
- Errors use the standard error object.  Other 400 codes are `too_many_videos`, `invalid_video_input`, `invalid_video_options`, `too_many_audio`, `invalid_audio_input`, `too_many_images`, `invalid_image_input`, `parse_error`, `invalid_request_body`, `missing_input`, `empty_input`, `too_many_inputs`, `invalid_encoding_format`, `invalid_mm_processor_kwargs`, and `invalid_parameter_type`.  A client disconnect returns 499 `cancelled`, and a request whose client disconnects before its next batch does not use the device again.  A failed encode returns 500 `embedding_failed` to every request with inputs in the failed batch.  A service that is not ready returns 503 `embedding_service_unavailable`.  A GPU failure that the device probe confirms returns 503 `device_lost` and shuts the server down as described under [Lifecycle and limits](#lifecycle-and-limits).  The usual `--max-request-bytes` and request logging apply.

Typed items follow llama.cpp's form: `{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}},{"type":"text","text":"\n"}]}`. Each item produces one vector in the same space as text. Text parts retain their order and whitespace. PNG, JPEG and WebP use the existing image reader, including public-HTTPS checks and the shared 20 MiB / 15-second budget. Embeddings accept at most 32 images per request, 32 megapixels per image, and 32,768 pixels on either side. Image soft tokens and their markers count toward context and usage. A request with images runs in its own device batch, in arrival order, and its soft tokens count toward the 8,192-token batch. The first image request loads the vision weights in that batch. See [image embeddings](models/embeddinggemma-2/README.md#images) for exact preprocessing and index migration. Audio uses typed `input_audio` parts with raw base64, audio data URLs or public HTTPS URLs; WAV, FLAC, MP3 and Ogg are supported. Up to 32 clips of 30 seconds each share the image read budget. Actual subsampled audio tokens and their boundary markers count toward context and usage. See [audio embeddings](models/embeddinggemma-2/README.md#audio) for decoding, preprocessing, bounds and examples. Video uses typed `input_video` parts with raw base64, video data URLs or public HTTPS URLs, producing one jointly encoded vector per input. MP4/MOV and WebM/Matroska share the same media read budget. Defaults sample 1 FPS, uniformly capped at 32 frames with 140 soft tokens per frame; a request holds at most 64 selected frames and 8,960 video soft tokens. See [video embeddings](models/embeddinggemma-2/README.md#video) for `video_options`, timestamp framing, audio-track treatment and decoding limits.

**llama.cpp's `POST /embeddings`.** Clients written for llama-server's non-OpenAI route, such as Frigate 0.18's semantic search, can use `POST /embeddings` (or its older alias `POST /embedding`) on the same process.  It shares the model, tokenization, image reader, pooling, limits and errors of `/v1/embeddings`, and differs in two ways:

- The input is `input`, or llama.cpp's older `content` when `input` is absent.  Besides strings and typed content objects, an item may be `{"prompt_string": "...", "multimodal_data": ["<base64>", ...]}`: each `<__media__>` marker in the string stands for the next base64 file, in place.  As in llama.cpp, a file that starts like WAV, MP3 or FLAC is audio, as is Ogg here; anything else must be a PNG, JPEG or WebP image.  The number of markers must equal the number of files, or the request returns 400 `invalid_multimodal_data`.  Gufo always uses llama.cpp's default marker; it serves no `/props`, and clients such as Frigate fall back to that marker when `/props` is missing.
- The response is llama.cpp's bare array, one item per input in request order, with the pooled vector nested in a one-element list and no `model` or `usage`:

  ```json
  [{"index": 0, "embedding": [[0.0123, -0.0456, "..."]]}]
  ```

On both routes, `embd_normalize` is accepted only as `2`, the Euclidean default that every EmbeddingGemma 2 vector already has; other values return 400 `unsupported_embd_normalize`.  As in llama.cpp, the native form validates `encoding_format` but always returns floats.  `dimensions`, `mm_processor_kwargs`, `prompt_name`, `truncate` and `user` behave as on `/v1/embeddings`.  Token arrays and per-token (`--pooling none`) output stay unsupported, and unknown members are ignored.

**Task prefixes.** EmbeddingGemma 2 was trained with short task prefixes, and by default the server does not add them, so clients must.  Queries use `task: search result | query: {text}`, and documents use `title: none | text: {text}`, or `title: {title} | text: {text}` when a title is known.  Omitting the prefixes still works but lowers retrieval quality.  Embed a query and its documents with matching conventions.  A client that cannot change its input can send `"prompt_name"` with a name from the checkpoint's `config_sentence_transformers.json` `prompts` (for example `query` or `document`), and `--default-prompt-name NAME` applies one to requests that name none.  As the model card advises, the default skips inputs without text, so images and audio alone embed unprefixed; a requested `prompt_name` prefixes every input, as in sentence-transformers.  An empty `prompt_name` applies none, even with a default.  An unknown name returns 400 `invalid_prompt_name`, and an unknown `--default-prompt-name` fails startup.  `usage` counts the prompt's tokens.

## Internal Request Model

Text endpoints use `ChatRequest` and `SamplingConfig` at the
[model boundary](../../src/serving/text/backend/include/gufo/text_model.h).
Chat messages retain roles, reasoning, tool calls and image content until the
model's tokenizer and template turn them into model input. The scheduler owns
request limits, cancellation, cache accounting and completion state.

## OpenAI input token counts

`POST /v1/chat/completions/input_tokens` and
`POST /v1/responses/input_tokens` accept the same request body and model
selection as their respective generation endpoints and return:

```json
{"object":"response.input_tokens","input_tokens":123}
```

Responses follows OpenAI's input-token-count response shape; Chat Completions
uses the equivalent llama-server extension. Counts include the model's chat
template, system/instructions, tools and tool history, reasoning settings,
structured-output instructions and supported image tokens. They describe the
complete prompt, independent of any cached prefix, and agree with Chat
`usage.prompt_tokens` or Responses `usage.input_tokens` for the same request.

Counting does not schedule inference, prefill or generation, and does not
update the continuation cache or generation metrics. It can count prompts
larger than the execution context so clients can decide how much to trim.
Image inputs still undergo the usual image loading and validation and may
populate the CPU image-preprocessing cache. Generation options, including the
`lora` selection, are validated as usual, but `stream: true` is accepted and
still returns one JSON count response. Output-token limits are not added to
`input_tokens`. Malformed requests return 400, a model that is not served returns 404, and a
backend without prompt-count support returns 501. As with generation, Responses
clients must supply the complete conversation; server-side history is not
resolved by these endpoints.

## Responses API Subset

`POST /v1/responses` accepts `model`, `input` as text or message arrays,
`instructions`, `max_output_tokens`, `stream`, `reasoning.effort`,
`text.format`, `tools`, `tool_choice`, `parallel_tool_calls`, `include`,
`top_logprobs`, and the shared
sampling controls. Message content supports
`input_text` and `input_image` with an `image_url` (HTTPS or a data URL).
Image uploads accept PNG, JPEG and WebP. JPEG excludes arithmetic coding,
lossless JPEG and DNL markers, which are rejected with 400. Base64 data URLs also accept
`image/jpg`, mixed-case media types/`base64`, and parameters such as `name=`.
Clients supply the complete conversation, including prior Gufo `output` items
when retaining reasoning. Replay `function_call` items with their `call_id`,
then supply `function_call_output` items using the same ID. Function tools use
the flat `{type:"function",name,parameters,strict}` shape. The Responses API
also defines hosted tool types (`web_search`, `file_search`, `code_interpreter`,
`mcp`, ...) that only OpenAI can execute; they are accepted and skipped so
the function tools still reach the model. A `namespace` entry is not hosted:
it groups client-executed function tools for organization only, and its
functions are flattened into the function list. Their `function_call` items
keep the plain `name` and add the owning `namespace`, so clients can route
them. Function names that collide across namespaces or with top-level
functions are rejected. Mid-conversation `system` and `developer` message
items are accepted as in Chat Completions. Standard Responses request fields
with
no native effect are accepted and ignored so conforming clients interoperate
(for example Codex): `reasoning.summary`, `reasoning.context`,
`text.verbosity`, `client_metadata` and `prompt_cache_key`.
`include: ["message.output_text.logprobs"]` enables generated-token scores;
other string entries in `include` are accepted without native effect.
`store` and `background` must be false when present; server-side conversations
and `previous_response_id` remain unsupported.

Function-call output accepts either a text string or an array of `input_text`
and `input_image` parts. Images stay inside the corresponding tool result;
image-only output and interleaved text/images are supported. Historical
`custom_tool_call` items and their `custom_tool_call_output` use the same
association and output parts; the custom call's free-form `input` is retained
as literal tool-history data. This does not enable custom-tool generation.
Chat Completions also accepts `image_url` parts in `role:"tool"` content.
Existing text-string outputs keep their prompt representation. Images remain
unsupported in assistant/system/developer messages. Image resolution is
model-owned: `detail` accepts `auto`, `low`, `high` and `original`. For Qwen
models, `low` scales the image down to fit within 512 × 512 pixels and keeps its
aspect ratio, so it uses at most 256 merged image tokens. The model's
65,536-pixel minimum still applies, so a very small or very narrow image can be
enlarged, but `low` never uses more pixels than `auto`. The other values behave
as `auto` and use the model's full resolution range. A `low` request and an
`auto` request for the same image share the cached prefix when both resize it to
the same size. Otherwise they share only the prompt text before the image. File
IDs and `input_file` parts remain unsupported.

Responses report `incomplete` with reason `max_output_tokens` when generation
hits its limit. Otherwise they report `completed`. `stream: true` sends typed
SSE events with consecutive `sequence_number` values: lifecycle, output items,
text/reasoning deltas and terminal status. Local reasoning is exposed as
`reasoning` items with `summary_text`; visible answers use `output_text`.
Disconnects cancel generation through the same scheduler as Chat Completions.

The official [OpenAI Python SDK](https://github.com/openai/openai-python) is
included in `nix develop`. Use the model name from `/v1/models`
(for example, `qwen` with `--served-model-name qwen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for event in client.responses.create(
    model="qwen", input="Hello", store=False, stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.failed":
        raise RuntimeError(event.response.error.message)
```

The other compatibility routes are deliberately limited:

| Route | Supported request | Output limit |
| --- | --- | --- |
| `/v1/completions` | One prompt string, buffered or SSE completion | `max_tokens` |
| `/v1/messages` | Text, image, thinking and tool blocks, optional text system instructions and custom tools; buffered or SSE | `max_tokens` |
| `/completion` | One prompt string, non-streaming completion | `n_predict` |

All four routes validate the loaded model, positive integer limits and shared
sampling controls. `/completion` rejects streaming; all reject multiple
candidates. Streamed Messages send Anthropic SSE events: `message_start`,
`content_block_start`/`content_block_delta`/`content_block_stop` for
`thinking` (`thinking_delta`), `text` (`text_delta`) and `tool_use`
(`input_json_delta`) blocks, then `message_delta` with `stop_reason` and the
complete usage, and `message_stop`. `message_start` reports zero usage because
prompt accounting is final only at the end. A failure after the headers sends
an `error` event. A prompt that does not fit the context is refused with 400
`context_length_exceeded`; Messages words it as Anthropic does, `prompt is too
long: N tokens > M maximum`, where M is the context minus the one position
generation needs; clients such as Claude Code answer that message by
compacting the conversation. Responses and Messages honor the server's thinking defaults.
Messages accepts `thinking.type` (`enabled`, `adaptive` or `disabled`);
`adaptive` keeps the server's thinking default. With `enabled`,
`budget_tokens` caps the reasoning (see Reasoning controls), and the answer
follows. The effort stays the server's unless `output_config.effort`
sets it. Reasoning is returned as a `thinking` block
before the `text` block, with an empty `signature`, for every accepted
`thinking.display` (`summarized`, `omitted` or `updates`). Replay assistant
`thinking` blocks unchanged so later turns reuse the cached prompt.
`output_config.effort` (`low`, `medium`, `high`, `xhigh` or `max`) sets the
reasoning effort used while thinking is on; it never enables thinking. Other
`output_config` members are rejected. Messages maps custom `tools`
(`input_schema`) and `tool_choice` (`auto`, `any`, `tool`, `none`, with
`disable_parallel_tool_use`) onto the Chat tool path, so framing, schema
constraints and cache reuse match Chat Completions. Calls are returned as
`tool_use` blocks with `stop_reason: "tool_use"`; replay them unchanged with
the following `tool_result` blocks. Server tools such as `web_search` are
rejected. Messages accepts `image` blocks in user turns and in `tool_result`
content, with a `base64` source (PNG, JPEG or WebP) or an HTTPS `url` source,
under the same limits and model requirements as Chat Completions images;
images in assistant turns, `file` sources and `document` blocks are rejected.
Completions routes accept `stop`;
Messages accepts `stop_sequences`. Responses has no stop-sequence field.
`POST /v1/messages/count_tokens` accepts the same text, images, system, thinking and
tool history as Messages and returns `{"input_tokens": N}` after rendering the
model's chat template. `max_tokens` is optional; `stream: true` is rejected.
The count includes cached prompt tokens and does not generate, prefill or
change the conversation cache. Prompts may exceed the configured execution
context so clients can size them before trimming; generation still enforces
the context limit. Images use the same resizing and visual token expansion as
generation, without running the vision encoder; the matching projector must
be loaded. Models without image support reject image counts with 400.
Backends without chat counting support return 501. `/infill` still returns 501 because
suffix-conditioned infill is not implemented.

Raw Completions accepts `stream: true` and
`stream_options: {"include_usage": true}`. The final usage event reports prompt,
cached and completion token counts before the `[DONE]` sentinel. Local benchmark
clients can set `ignore_eos: true` to generate exactly `max_tokens`; context
capacity remains the hard limit. Chat Completions, Responses, Messages and
`/completion` reject `ignore_eos`: Raw Completions owns the fixed-length
contract. `GET /v1/models` reports that configured limit as `context_length` on
the loaded text model.

`ignore_eos` measures decode past the model's stop tokens, which speculative
backends do not accelerate: verification ends its accepted run at every EOS it
emits, so each crossing clips the draft window. Expect decode near the
autoregressive rate in that region, not the rate the same model reaches on an
ordinary continuation.

## Chat Completions Adapter

`POST /v1/chat/completions` accepts the common compatibility subset:

- `model`: optional. A missing or empty name selects the primary served ID,
  as in llama-server; another name returns 404 `model_not_found`
- `messages`: `system` and `developer` messages may appear at any position.
  Agent clients such as Codex send them mid-conversation after context
  compaction or when session settings change. DeepSeek renders them in place.
  Qwen's template accepts only one leading system turn, so Qwen models hoist
  them into it in their original relative order. That changes the prompt head:
  the request that introduces such a message is prefilled again, and later
  requests that keep it reuse the whole prompt
- `max_tokens` or `max_completion_tokens`
- `temperature`
- `top_p`
- `seed`
- `stop`: null, one string, or an array of up to four strings
- `stream`
- `stream_options.include_usage`
- `return_progress` (see [Prompt progress](#prompt-progress))
- `tools` and `tool_choice` when supported. Function tools accept the nested
  Chat Completions shape and the flat Responses-style `{type,name,parameters}`
  shape. Missing or null `parameters` become `{}`. `parametersJsonSchema` is
  accepted as an alias for `parameters`. Flat definitions retain all function
  fields, including `strict`. A function name holds 1-64 printable ASCII
  characters and may use any of them except a space, `<`, `>`, `"` and `\`,
  which frame a rendered call; dotted and namespaced names such as
  `github.create_issue` are accepted. OpenAI itself documents a narrower set
  for this field, so a name outside `[A-Za-z0-9_-]` is portable to gufo but not
  to every OpenAI-compatible service. Historical names in assistant
  `tool_calls` and Responses `function_call` items are preserved verbatim,
  including Unicode and names absent from the current tools. This does not
  authorize new calls to them. History still requires a non-empty string name and
  JSON-object arguments; embedded NUL names are unsupported. Malformed history
  and invalid declarations return 400 before generation.
- shared top-k, min-p, repeat, frequency and presence sampling controls

Streaming objects use `chat.completion.chunk` and end with the compatibility
sentinel expected by common clients.

### Prompt progress

Streaming `/v1/chat/completions`, `/v1/completions` and `/v1/responses` requests accept
llama-server's `return_progress: true`. Before the first token, the stream
carries chunks with an empty delta (Chat) or empty text (Completions) and a
top-level `prompt_progress` object:

```json
{"prompt_progress": {"total": 4096, "cache": 1024, "processed": 2048, "time_ms": 850}}
```

`processed` includes cached tokens; a full cache hit reports `processed == total`.
`time_ms` measures prompt-processing wall time. Updates follow prefill chunks;
a slow client receives only the newest pending update. Responses uses
`response.in_progress` events. Omitted, false or null disables progress;
other non-boolean values return 400. Buffered requests ignore the flag.
Disabled progress adds no progress queue updates or consumer wakeups.

The adapter must not implement a second inference path. It converts messages
into the same prompt and sampling structures used by `/v1/responses`.

Frequency and presence penalties count every committed token generated in the
current request, excluding its prompt. Repetition penalties use `repeat_last_n`
and may include prompt tokens. Setting that window to zero disables only the
repetition penalty. Speculative rejection discards tentative counts; seeded
sampling replay retains independent request histories.

API ranges: temperature `[0, 2]`, top-p/min-p `[0, 1]`, frequency/presence
penalties `[-2, 2]`. Top-p zero keeps the highest-probability token (or
`min_keep` tokens). Setting temperature to zero retains configured penalties;
omitted controls keep their model/CLI defaults.

Tool calls are emitted only for declared functions when `tool_choice` allows
calling tools. With `auto`, ordinary text and reasoning remain allowed; once a
call starts, decoding constrains its name and argument format. As in llama.cpp,
a DeepSeek call block ends the output: parallel calls share one block, and no
text follows it. Other DeepSeek output, including client call markup written in
place of a native call, is returned as content. Non-strict tools
keep optional arguments optional. Open nested objects retain native syntax and
declared requirements/types, including nested fields; unsupported schema
keywords remain guidance. Unsupported property-admitting rules, including
conditional branches, leave those objects open without discarding declared
requirements. Union and untyped arguments keep the native syntax, as in
llama.cpp: when the union admits strings the value is raw text, and its typed
alternatives (such as `null` or an object) are tried before the string, so Qwen
cannot return the literal string `"null"` for a string/null union.
A model with a native call syntax (Qwen, DeepSeek) never switches to a JSON
envelope, whatever the schema, strict flag or tool choice: as in llama.cpp
`common/parsers/qwen3-coder.cpp` and `deepseek.cpp`, every call uses the chat
template's syntax and no instruction is added to the prompt. Native tags enforce
what they can carry. A string parameter whose `pattern` cannot be enforced is
raw text; other values follow the supported parts of their schema, or any JSON
value of their types when nothing can be enforced. Qwen tags carry no type, so
Qwen generates declared parameters only; DeepSeek's `string` flag also carries
wildcard fields. A value that must contain the native closing tag cannot be
written natively. Only runners without a native syntax use the JSON envelope.
Historical calls render typed argument values with the chat template's
`tojson` spelling (`", "` and `": "` separators, raw UTF-8), as llama.cpp's
Jinja runtime does. Cache reuse requires identical tokens; normalizing an
assistant's formatting can require replaying that suffix.
Constrained JSON keys follow schema order, with additional
keys last. Impossible strict schemas are rejected before generation.
`tool_choice: "required"` and named choices constrain decoding to a declared
call, with the same argument syntax as `auto`. Where
the backend cannot constrain sampling, an unmet `required` choice still returns
`tool_choice_unsatisfied` (HTTP 502, or an SSE error after streaming starts).
Stops and token limits terminate normally. Responses streams may retain a partial
call with `status: "incomplete"`; clients must execute only completed calls.
With no tools or `tool_choice:"none"`, tool markers are ordinary text and do
not interrupt reasoning or delay streaming. Once the history holds a call, a
request that allows none (no tools, as Open WebUI sends to end a tool loop, or
`tool_choice:"none"`) keeps its prompt, but the grammar bans the selected
dialect's call marker from the answer: a model primed by the earlier calls
answers in text instead of returning raw call markup as content. Reasoning may
still mention the marker. Where the runner's grammar close extends the
parser's (Inkling's text block framing after `<|end_message|>`), the banned
answer is a thought followed by one text block, so a call block cannot pass as
reasoning, open the turn or follow the answer.

Stop sequences match accepted output bytes, including reasoning and tool
markup, before streaming or response parsing. Partial prefixes are buffered;
matched sequences and subsequent text are excluded. OpenAI reports
`finish_reason: "stop"`; Messages reports `stop_reason: "stop_sequence"` and
the matched `stop_sequence`. EOS and length limits flush unmatched prefixes.
Interrupted tool calls are omitted; complete preceding calls are retained.
Usage includes the token completing the match. Each request has independent
matching state, including speculative batches; caches retain only correctly
labelled executed model state. Stops must be nonempty, at most 4 KiB each and
16 KiB combined. Messages allows up to 64 sequences.

Nullable Chat Completions defaults retain server settings, including sampling
and token limits. `logprobs: false`, empty `logit_bias`,
`response_format: {"type":"text"}` and `modalities: ["text"]` are accepted.
Token biases and audio output remain unsupported and return explicit errors.

### Generated-token log probabilities

Chat Completions accepts `logprobs: true` and an optional `top_logprobs`
integer from 0 to 20 (default 0). Each choice returns `logprobs.content`,
with `token`, `logprob`, UTF-8 `bytes`, and `top_logprobs` for each generated
token. Streaming choices carry the same metadata beside `delta`.

Raw Completions accepts an integer `logprobs` from 0 to 20. Its choices
return parallel `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset`
arrays. Offsets count Unicode characters and continue across streaming chunks.
When a stop sequence matches, scored tokens can belong to the hidden stop text;
their offsets then lie past the returned text.
Zero requests only the selected token. Omitted/null settings disable collection;
Chat also accepts `false`. Positive Chat `top_logprobs` requires `logprobs: true`.

Responses accepts `include: ["message.output_text.logprobs"]` with optional
`top_logprobs` from 0 to 20 (omitted/null defaults to 0). It returns scores on
each `output_text` content part and on streaming `response.output_text.delta`
and `response.output_text.done` events. Content parts include UTF-8 `bytes`;
text events carry `token`, `logprob`, and `top_logprobs`. Without the include
entry, collection stays disabled even when `top_logprobs` is set.

Responses scores only tokens contributing to visible output text. Reasoning,
tool arguments, hidden framing, and terminal stop tokens receive no text
scores. A token spanning visible text and hidden framing is reported once,
with its original token spelling, on the first text span it contributes to.
Tokens sharing a split UTF-8 character are retained together when that
character is emitted. Buffered results and completed streaming content parts
carry the same scores.

```json
{"model":"gufo","input":"Hello","include":["message.output_text.logprobs"],"top_logprobs":3}
```

The formats and candidate ordering follow [vLLM v0.32.0](https://github.com/vllm-project/vllm/tree/v0.32.0).
Values use the target
model's raw full-vocabulary log-softmax, before temperature, penalties,
constraints, or sampling filters. Speculative tokens use their target verifier
rows, including residual corrections. Values below -9999 are serialized as
-9999. Chat and Completions metadata includes sampled stop/control tokens even
when their text is hidden, so concatenating metadata tokens need not reproduce
visible content.
Existing usage accounting is unchanged.

Collection adds vocabulary transfers and CPU reduction only when requested.
Metadata counts toward streaming buffer limits but not `--max-output-bytes`,
which bounds generated text; `max_tokens` bounds its size. Prompt logprobs,
full-vocabulary output and token-ID extensions are not supported. For example:

```json
{"model":"gufo","messages":[{"role":"user","content":"Hello"}],"logprobs":true,"top_logprobs":3}
```

A buffered Chat choice contains metadata like this (with `top_logprobs: 0`):

```json
{"index":0,"message":{"role":"assistant","content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.5,"bytes":[72,105],"top_logprobs":[]}]},"finish_reason":"length"}
```

For streaming Completions:

```json
{"model":"gufo","prompt":"Hello","logprobs":3,"stream":true}
```

Each SSE payload's choice carries the arrays alongside its text, for example
with `logprobs: 0`:

```json
{"index":0,"text":"Hi","logprobs":{"tokens":["Hi"],"token_logprobs":[-0.5],"top_logprobs":[{"Hi":-0.5}],"text_offset":[0]},"finish_reason":null}
```

llama.cpp sampler fields that gufo does not implement (`mirostat`,
`mirostat_tau`, `mirostat_eta`, `typical_p`, `tfs_z`, `dynatemp_range`,
`dynatemp_exponent`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`,
`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` and
`dry_sequence_breakers`) are ignored when absent, `null` or set to a value that
leaves llama.cpp's sampler chain unchanged: `mirostat <= 0`,
`typical_p >= 1`, `dynatemp_range <= 0`, `top_n_sigma <= 0`, XTC with a
clamped probability of 0 or a clamped threshold above 0.5, DRY with
`dry_multiplier` or `dry_penalty_last_n` 0. `tfs_z` (llama.cpp no longer
has TFS), the Mirostat rates and `dynatemp_exponent` take any number. A value
that would activate one of these samplers returns `unsupported_sampling`; a
non-numeric value, a `dry_allowed_length` or `dry_penalty_last_n` outside
`[0, 2147483647]` or an empty `dry_sequence_breakers` returns
`invalid_sampling`.

### Structured output

Chat Completions accepts `response_format: {"type":"json_object"}` or
`{"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":…}}`.
Responses uses `text: {"format":{"type":"json_schema","name":"Reply","strict":true,"schema":…}}`.
The official SDK supports typed parsing and streaming through
`client.chat.completions.parse/stream(response_format=Model)` and
`client.responses.parse/stream(text_format=Model)`.

Constraints apply before target sampling in AR, DFlash2, MTP and DSpark, including
streaming, images and concurrent requests. Reasoning stays separate from JSON
and counts toward the output budget. Changing the schema changes the cache prefix.

Every schema and tool grammar uses one token vocabulary per loaded model.
Gufo prepares it automatically while the model loads, before readiness, and
every constrained request reuses it. This moves a one-time CPU cost from the
first constrained request to startup (Flash-Next: 248,320 tokens, about 30 ms).
The vocabulary stays resident even if no request is constrained. The startup
line `event=structured_output_prepared` reports `vocabulary_tokens`, `prepare_ms`
and `rss_delta_kib`. Runners without structured output skip preparation and
retain ordinary text serving; vocabulary build errors still fail startup.
Grammars and their masks are unchanged.

`</think>` ends reasoning before constrained JSON. Native tools also accept an
unquoted function header as the boundary when the model omits `</think>`.
Bare marker mentions and quoted examples remain reasoning; markers inside
arguments remain data. Buffered and streamed Chat Completions and Responses
use the same boundaries.

Parse the returned content: leading whitespace is valid JSON, and stops or token
limits can leave it incomplete. `finish_reason: "stop"` includes matched stop
sequences and does not guarantee complete JSON. Token limits return `"length"`
in Chat or `status: "incomplete"` with reason `max_output_tokens` in Responses.

Supported: objects, arrays, type unions (including nullable types), `enum`/`const`,
`anyOf`, a discriminated `oneOf`, recursive local
`$ref`/`$defs`, numeric bounds/`multipleOf`, string patterns/lengths/formats and
array length bounds. Formats include date/time, duration, email, hostname,
IP addresses and UUID. Annotations that do not constrain values (`$schema`,
`$comment`, `title`, `description`, `default`, `examples`, `deprecated`,
`readOnly`, `writeOnly` and OpenAPI's `discriminator`) are accepted and ignored,
including in strict schemas. A `oneOf` is accepted when it is discriminated: its
branches are objects that each require one property whose `const`/`enum` values
no other branch shares, as Pydantic writes unions. No value can then match two
branches, so it compiles as the same `anyOf`; any other `oneOf` is refused.

The root must resolve to an object (`"type": "object"` or `["object"]`), or to
an `anyOf` (or discriminated `oneOf`) whose every branch is an object, as agent
frameworks send one branch per tool; a branch without `type` takes the object
type of the root, and the root's shared properties come before the branch's. A
`const` or `enum` without `type` takes the types of its values, also in native
tool tags, and keywords of other types do not apply to it. As in llama.cpp, an object that declares
`properties` admits no other keys unless `additionalProperties` is `true` or a
schema for their values; extra keys then follow the declared properties. An
object without `properties` admits any keys unless `additionalProperties` is
`false`. Strict schemas require every property (use null for optional values).
Tool parameter schemas keep their separate rules below.
Unsupported keywords, external references and unusable cycles are rejected.
Schemas are limited to 2 MiB, 5,000 properties, 1,000 enum values and 120,000
characters in names and enum/const strings. Patterns use ECMA-262 Unicode
semantics; lookbehind, backreferences, inline flags and unbounded repetition
of assertions are unsupported.
All tool schemas of a request share one fixed compile budget. When it is used
up, the remaining strict schemas are refused with status 400, and the remaining
non-strict tools accept any arguments. A response schema has a budget of its
own. The cost depends only on the request.

Function `strict:true` constrains tool arguments independently of the response
schema. Chat Completions and Responses preserve the supplied parameter schema
when `strict` is omitted, `null` or `false`, matching llama.cpp's schema
handling. Optional fields stay optional; Gufo does not add them to `required`
or force the model to invent default values. To require every field, list them
in `required` and use `strict:true` with a closed object schema.
With `tool_choice: "auto"`, the model may call a tool or give a final answer;
the response schema constrains the latter. Use `"none"` for JSON answers only,
`"required"` to force a call, or select a named function.
`"required"` and a named function constrain decoding regardless of tool
strictness; `parallel_tool_calls:false` allows at most one call and constrains
it likewise. Interrupted calls are omitted.

References: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[function calling](https://developers.openai.com/api/docs/guides/function-calling),
[structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[JSON Schema patterns](https://json-schema.org/draft/2020-12/json-schema-validation#name-pattern)
and [llama.cpp grammar sampling](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/common/sampling.cpp).
Verify with `tests/functional/openai_sdk.py --suite tools`,
`--suite structured` or `--suite structured-limits`
(add `--vision` for an image-capable server).

## Model Discovery

`GET /v1/models` lists the configured text model and ready audio, video,
image, and embedding services. Entries provide `id`, `object`, `created` and `owned_by`; the text
entry also provides `context_length` and `architecture.input_modalities`: `["text"]`
for text-only serving or `["text", "image"]` when a vision encoder is loaded.
Image support reflects the loaded projector, not the model name; launching a
vision-capable model without its projector advertises text only. A decision
model's entry lists text and the media its runner declares. Audio/video
entries describe their capability. Send the returned model ID in requests.
Repeat `--served-model-name` to serve one model under several IDs; the
first is primary. Text routes report the ID the request named; the other
modalities report the primary ID, with video aliases acting as the root
`minimax-h3`. Every `gufo serve` modality accepts the repeated option, so
llama-swap `aliases:` entries can reach the process unchanged.
Requests naming another model return 404, except on transcription, speech and
`/v1/videos`, which answer `400 invalid_model`. On text, embedding and rerank routes, a
missing or empty `model` selects the primary ID, as in llama-server.

## Errors

Return an OpenAI-style error object:

```json
{
  "error": {
    "message": "request field 'logit_bias' is not supported",
    "type": "invalid_request_error",
    "code": "unsupported_sampling"
  }
}
```

Use appropriate HTTP status codes:

- `400` invalid request or unsupported field
- `404` unknown model or endpoint object
- `409` incompatible session state
- `413` request or prompt too large
- `429` admission queue full or rate limit exceeded
- `499` internally recorded client cancellation
- `500` internal failure
- `503` model or backend unavailable, GPU context lost (`device_lost`), a
  prompt whose host prompt-state bytes do not fit the admission budget
  (`insufficient_memory`, with `error.required_bytes` and
  `error.remaining_bytes` and the same values under `usage.gufo`), or a host
  that other processes left more than 2 GiB short of its memory reserve
  (`insufficient_memory`, with the shortfall as `error.required_bytes`; see
  [state memory](state-memory.md#pressure-from-other-processes))

Generation stops at the request budget or context capacity and reports a
length finish reason when either limit is reached.

## llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) can launch Gufo on
demand. Use the model readiness endpoint for its startup check:

```yaml
models:
  gufo-model:
    cmd: >
      /path/to/gufo serve --host 127.0.0.1 --port ${PORT} llm
      --model /path/to/model.gguf --served-model-name gufo-model
    checkEndpoint: /ready
```

Replace the executable and model paths. llama-swap assigns `${PORT}` and
waits for `/ready` to return HTTP 200 before forwarding the triggering
request. Gufo returns 503 while the model loads. The served model name
matches the llama-swap model ID, so clients can request `gufo-model`
through the proxy. Gufo requires no credentials on any route, so llama-swap's
default `/health` probe works too. While `gufo serve llm` loads, its 503 body
reports the load stage, which llama-swap v269 and later show; each new stage
restarts the `healthCheckTimeout` countdown. Set `healthCheckTimeout` to cover
the longest stage, usually loading the weights or walking the disk cache.

Gufo answers the names passed to `--served-model-name` plus its built-in
identifiers: TTS also accepts `qwen3-tts`, ASR also accepts `qwen3-asr` and
`qwen3-asr-1.7b`, and video always accepts the canonical `minimax-h3` and
its preset names; requests naming another model return 404 (`400
invalid_model` for audio and video). Repeat the option for each llama-swap
`aliases:` entry — every `gufo serve` modality accepts the repeated option —
or set `useModelName` so llama-swap rewrites the request's `model` field
instead:

```yaml
models:
  gufo-model:
    aliases: [gufo-fast]
    cmd: >
      /path/to/gufo serve --host 127.0.0.1 --port ${PORT} llm
      --model /path/to/model.gguf --served-model-name gufo-model
      --served-model-name gufo-fast
    checkEndpoint: /ready
```

To load the model without generating a response, request its readiness
endpoint through llama-swap (assuming the router listens on port 8080):

```sh
curl --fail-with-body http://127.0.0.1:8080/upstream/gufo-model/ready
```

The browser Load action and startup preloading (`hooks.onStartup.preload`)
request the upstream root `/`. Gufo answers `GET /` with the `/health` body,
503 while the model loads and 200 once ready, so both actions report success.
`checkEndpoint` controls readiness polling, not the triggering
request.

## Exposure

The server binds to `127.0.0.1` by default and answers every route without
credentials: it has no authentication layer. Any process that can reach the listener can run inference and read
metrics, so keep the bind local or place a reverse proxy in front. Select
the listen address with `--host`; it must be a numeric IPv4 or IPv6 address,
not a host name. `--host ::` is dual-stack: it accepts IPv6 clients and IPv4
clients, and an IPv4 client keeps its IPv4 address as its client ID.
`--host ::1` accepts only IPv6 loopback clients. TLS termination and any
access control belong in a reverse proxy.

A stale `Authorization` header from an old client is accepted and ignored.

Request bodies, prompts and generated text are not logged.

Tool definitions and generated tool calls are treated as data. `gufo`
never executes tools, shell commands, URLs, or generated code.

The HTTP transport uses a wildcard CORS origin on the answers its request
pipeline and its health path produce; the two immediate refusals - the
connection-limit 503 and the loading responder's 503 - carry none, because
they are written outside the shared header builder. Every `OPTIONS`
preflight answers 204 and allows the headers its
`Access-Control-Request-Headers` names when each is a valid token (browser
OpenAI SDKs send `x-stainless-*`), with `Vary: Access-Control-Request-Headers`;
otherwise it allows `Content-Type, Authorization, Range`. One listener serves
inference and metrics.

`gufo eval` sends `OPENAI_API_KEY` as a bearer credential to remote
endpoints that require one; the Gufo server itself ignores credentials.

## TP=2 across two hosts

`gufo serve llm` can split Qwen3.8-Flash-Next and DeepSeek V4.1 Flash across
two hosts. **Rank 0** serves HTTP and runs the scheduler and the cache;
**rank 1** serves nothing, runs each model call rank 0 makes on its own half,
and keeps its half of rank 0's checkpoints. Other models refuse
`--tp-world-size 2` at load.

- Qwen3.8-Flash-Next: each host holds half of every split weight block, and
  the two ranks sum their partial results over an RDMA link after each mixer
  and MoE block.
- DeepSeek V4.1 Flash: each host holds its half of the rows of every split
  tensor, routed experts included (about 93 GiB per host for `UD-Q2_K_XL`; the
  Engram tables stay on disk). The hosts may differ in memory size: while they
  load, rows of the routed experts move to the one with more room, and a rank
  whose share still doesn't fit streams it from its own SSD through an expert
  cache. Each rank reads the share of the Engram rows its drive's measured
  speed allows. The log line `tp_rank_weights` has the split. The ranks exchange
  their parts of each split output over the link, so each one sees the full
  result one host computes, and greedy output matches one host's. With
  `--speculative dspark` the drafter loads on the rank with more memory left,
  which logs `tp_drafter_placement`; the pair fails to start when it fits
  neither. With `--mmproj` on both ranks, rank 0 sends each request's
  expanded prompt (tokens and padded pixels) with the request, and each rank
  encodes the images with its own encoder; the pair compares the sidecars'
  digests at load.

```sh
(umask 077; head -c 32 /dev/urandom > tp.token)
# Copy the same file to the other host, private there too:
#   install -m 600 tp.token /etc/gufo/tp.token
# Host 1 (rank 0):
gufo serve llm --model flash-next-q4 --speculative mtp --mtp-model "$MTP" \
  --tp-world-size 2 --tp-rank 0 --tp-bind 192.0.2.1:29600 \
  --tp-token-file tp.token --tp-rdma-device rdma0
# Host 2 (rank 1), with the same model, context, sessions and cache options:
gufo serve llm --model flash-next-q4 --speculative mtp --mtp-model "$MTP" \
  --tp-world-size 2 --tp-rank 1 --tp-peer 192.0.2.1:29600 \
  --tp-token-file tp.token --tp-rdma-device rdma0
```

| Option | Meaning |
| --- | --- |
| `--tp-world-size 2`, `--tp-rank 0\|1` | This host's place in the pair. |
| `--tp-bind ADDR:PORT` (rank 0), `--tp-peer HOST:PORT` (rank 1) | Rank 0 accepts rank 1 on PORT (control), PORT+1 (cache notices) and PORT+2 (the RDMA communicator's setup); its `--port` may be none of these on the same address. |
| `--tp-token-file PATH` | The pair's shared secret, 32 to 4096 random bytes, in a file the serving user owns with mode 0600 or 0400 (a rank refuses another user's file or one with any group or other bit, so a mounted secret needs that owner and mode). Every connection proves it and tags its frames with keys derived from it; frames are not encrypted. |
| `--tp-transport tcp\|rdma` | How the control and cache connections carry frames after pairing. Rank 1 sends rank 0 its option, its `--tp-rdma-device` and its devices over the proven control connection; rank 0 decides and announces the result, which rank 1 follows. An explicit value on either rank wins, and two that differ fail on both ranks. Without one, `rdma` when the ranks find an RDMA device pair (named or matched by cable, as below), over those devices, otherwise `tcp`, which keeps the frames on the pairing connections. `event=tp_paired` logs the transport with its devices or the reason for `tcp`. |
| `--tp-rdma-device NAME`, `--tp-rdma-port N`, `--tp-gid-index N` | The RDMA device of the tensor exchanges, its port and GID; `gufo diagnose --section rdma` lists them. The device may differ between the ranks or be left out: the pairing and the communicator's first bootstrap round swap each rank's devices with their `node_desc`, and two active devices whose `l=`/`r=` match on the same lane are used, preferring the named ones. Names given on both ranks are kept when they are on one cable, or when either device names no cable (other drivers). |

### Link

Each host needs an RDMA device on a link the two hosts share; check it as
[two machines](../two-machines/README.md#hardware) shows.

- **InfiniBand** cards with a direct cable need no further options.
- **RoCE v2** needs the GID index of the address the hosts reach each other
  on, usually its IPv4-mapped GID: pass it as `--tp-gid-index`.

**USB4** cables between two Strix Halo hosts work without network cards
through the out-of-tree thunderbolt-ibverbs driver, which exposes each
cable's DMA rings as RoCE v2 devices. Use the
[gufo-org/donnerkeule](https://github.com/gufo-org/donnerkeule) fork of
[neuhaus/donnerkeule](https://github.com/neuhaus/donnerkeule). On top of it, the
fork carries:

- **Memory:** a credit filler that sends from one zeroed page. Before, each
  filler needed up to 1 MiB of contiguous memory, and when that failed on a
  host with nearly full memory, the driver stopped every rail until it was
  reloaded.
- **Tuning:** `dmabuf_poll_us`, `dmabuf_status_retry_us` and
  `dmabuf_busy_retry_us`, writable at run time.
- **Diagnostics:** each device's cable identity in `node_desc`, and the
  `tbv_perf` tracepoint.

The pair results in the model docs were measured with AMD's **USB4 H2H
Enhancement** applied at boot, before the thunderbolt driver loads (the fork's
[`tools/usb4-h2h`](https://github.com/gufo-org/donnerkeule/tree/main/tools/usb4-h2h)).
It lifts a cap of about 10 Gb/s per DMA path. With two cables at Gen3, one
way rises from about 39 to 61-66 Gb/s; Gufo's bulk exchanges reach the
7.0-7.2 GB/s per direction quoted below. Pairs weren't measured without
it. The driver's run-time parameters stay at their defaults
(`dmabuf_poll_us` 0, `dmabuf_status_retry_us` 100, `dmabuf_busy_retry_us`
1000): as of December 2026, other values left pair decode within 1-2%.

> **Warning:** the H2H tool writes to the SMU through the BIOS mailbox. A
> wrong message can hang the machine until a watchdog resets it.

On NixOS, `gufo.nixosModules.usb4-rdma` does the whole setup; see
[NixOS module](#nixos-module) below. Elsewhere, set it up by hand. The driver
needs an IPv4 address on a network device (a dummy one will do), and
`thunderbolt_net` unloaded, since that driver takes the same rings:

```sh
sudo modprobe -r thunderbolt_net
sudo ip link add tbv0 type dummy
sudo ip addr add 10.77.0.1/24 dev tbv0 && sudo ip link set tbv0 up  # .2 on rank 1
sudo modprobe thunderbolt_ibverbs roce_netdev=tbv0
gufo diagnose --section rdma   # usb4_rdma0, ...; GID 1 is the IPv4-mapped one
```

Then pass `--tp-gid-index 1`; the ranks pick their devices by cable, so
`--tp-rdma-device` is optional. To keep the setup
across reboots, put `blacklist thunderbolt_net` and the driver's options in
`/etc/modprobe.d/`. Check `rx_speed` and `rx_lanes` under
`/sys/bus/thunderbolt/devices/*/`: Strix Halo links often train at Gen2
(2 × 10 Gb/s) from boot and at Gen3 (2 × 20 Gb/s) after a replug. Reload the
driver on both hosts after a replug. An `rdma-persistent-naming` udev rule
that renames the devices breaks their verbs nodes, so exclude `usb4_rdma*`
from it.

Registering memory pins it, so run each rank with an unlimited locked-memory
limit: `--ulimit memlock=-1` in a container, `LimitMEMLOCK=infinity` in a
systemd unit.

As of December 2026, two Strix Halo hosts with two USB4 cables at Gen3 exchange
a decode step's partial sum (10 KiB) in 24.5 µs and 16 MiB at 7.2 GB/s each
way (median, `qwen4exp_tp_exchange_bench --rdma`). Decode and prefill rates
over this link are in the model's
[benchmarks](models/qwen3.8-flash-next/BENCHMARKS.md#two-hosts-over-rdma).

#### NixOS module

`gufo.nixosModules.usb4-rdma` (`.devops/nix/usb4-rdma/`) imports the
donnerkeule NixOS module from Gufo's `donnerkeule` flake input and sets
`hardware.gufo-usb4-rdma`. [Two machines](../two-machines/link.md#on-nixos)
shows the user-facing setup; the option descriptions in `module.nix` are the
reference. What it configures, and why:

- **Driver.** thunderbolt_ibverbs built for the host kernel and signed with
  kmodigest (the upstream package installs the `.ko` by hand, so nixpkgs's
  module certificate aggregation would miss it). `thunderbolt_net` is
  blacklisted, so the driver gets all four rails. `moduleOptions` go to
  modprobe.d and apply at the next boot: the module is never reloaded on a
  switch. `profiling` and `devParams` select the build with the `tbv_perf_wire`
  tracepoints or the development parameters. The boot check
  (`thunderbolt-ibverbs-check`) waits up to 90 s for four ready rails; it cannot
  see a wedged data path whose rails still report ready.
- **Kernel patches.** `ringfix.enable` (default on) applies donnerkeule's
  thunderbolt fixes for AMD NHIs: ring stalls of about 75 ms, an XDomain
  use-after-free, and stale XDomains after a domain removal. They force a local
  kernel build. Turn them off once the kernel contains them; the kernel build
  then fails on them.
- **RoCE netdev.** A dummy `tbv0` with `address`, through NetworkManager,
  systemd-networkd or a oneshot unit, whichever the host uses
  (`netdev.backend`). The address only fills the GID table: it must differ per
  host and is never dialled.
- **H2H** (`h2h.enable`). `gufo-usb4-h2h.service` runs before
  systemd-modules-load and the udev coldplug, with thunderbolt blacklisted for
  udev and on the kernel command line, so it sends the SMU message and resets
  both routers before the driver owns them: no XDomain, ring or rail exists
  yet, and the peer only sees its cable drop as during a reboot. The unit
  loads thunderbolt when it is done. It runs once per boot and only while the
  system is booting; a later start, a deploy or a switch never resets a
  router. It only runs on the `board_name|bios_version` pairs in
  `h2h.verifiedBoards`, so a BIOS update turns H2H off until the new version is
  checked and added. It writes `h2h.markerPath` before the SMU message and
  removes it afterwards; a boot that finds it skips H2H, so one power cycle
  after a hang gives a clean boot. Keep the marker on storage that survives a
  reboot and is mounted in the initrd. The module loads `sp5100_tco` in the
  initrd and defaults `RuntimeWatchdogSec` to 30 s, so a hang resets the board.
  Upstream's `usb4-h2h.sh` is not installed: it reloads thunderbolt with peers
  connected.
- **Link kick** (`linkKick`, one host of the pair). When both hosts reset
  their routers at nearly the same time, a cable can stay down. Five minutes
  after boot, once a cable has had no XDomain for 4 min, the timer resets that
  router alone, up to three times per boot. It only resets the Strix Halo NHIs
  (1022:158d/158e), never another Thunderbolt controller in the host. It never
  touches a cable that is up, slow or stale, or a domain with any XDomain entry
  or `usb4_rdma` device: an unbind while the XDomain is being torn down can
  block with the NHI device lock held.
- **Tools.** `gufo-usb4-status` is read-only: partners, lane speed and lanes,
  stale XDomains, port link state and this boot's H2H and link-kick lines.
  `gufo-usb4-tune` sets the three run-time DMA-BUF parameters (range-checked)
  and the `tbv_perf` event. `gufo-usb4-reset` refuses while a process holds an
  RDMA device, then reloads thunderbolt_ibverbs from the current system with
  its modprobe.d options and waits for an `ACTIVE` device. `tools.users` and
  `tools.groups` may run the last two without a password, through doas, sudo
  or sudo-rs (`tools.elevation`, the enabled one by default).
- **Metrics** (`metrics.enable`). Link, lane, stale-XDomain and rail gauges
  every 30 s, plus the H2H outcome, for node_exporter's textfile collector.
  They read only thunderbolt-core sysfs attributes and directory listings,
  never thunderbolt_ibverbs, whose readers hang in the kernel when it is
  wedged. For the same reason the module always disables node_exporter's
  `infiniband` collector.
- **Firewall.** Unchanged unless `firewall.interfaces` is set; then
  `firewall.ports` (default TCP 18515, perftest's QP exchange) open on those
  interfaces. For a pair, add rank 0's `--tp-bind` port and the two after it.
  perftest's exchange is not authenticated: open the ports to the peer only.
- **Runtime PM.** A udev rule keeps the Strix Halo NHIs (1022:158d/158e) and
  host routers out of runtime suspend, or a link may never train.

Never unbind, reset or unload the thunderbolt stack by hand on Linux 7.3:
unbinding an NHI with a peer connected leaves its XDomain registered, and the
cable stays down until that host reboots (`gufo-usb4-status` shows
`STALE XDomain`). `gufo-usb4-reset` only reloads thunderbolt_ibverbs.

### Pairing and shutdown

The ranks pair before either loads, then compare in a handshake after loading:
context length, prefill chunk, MTP, draft length, sessions, vision, YaRN, the
disk tier's capacity, and a digest of the model files each loaded (weights,
MTP or draft model, and `--mmproj`). Give both the same options and files; a
rank that differs refuses the pair. The first TP start hashes the model and
MTP files whole for that digest; later starts reuse it while the files keep
their size and timestamps. Rank 0 waits up to 12 minutes for rank 1 to pair;
then each rank waits up to 60 minutes for the other's load, the hashing of a
first start included, so a load over that fails the pair. A peer that dies
while loading is reported within the link's keepalive. Once its sessions
exist, rank 1 sends rank 0 the most cache backing it can hold
(`tp_peer_cache_ceiling` in rank 0's log), and rank 0's automatic RAM cache
stays within it (`ram_cache_limited` when that is below rank 0's own size).
Rank 1 then sizes its checkpoint store from the backing rank 0's cache
committed; only an explicit `--cache-ram-bytes` on rank 0 can exceed what
rank 1 holds, and rank 1 then refuses to start. A rank 1 that streams experts
offers the size its own automatic cache would take, and fills its expert cache
once its store exists. Rank 0 reports ready only when rank 1 has loaded, that
fill included. Between requests, each rank gives expert cache memory back when
other programs need it, and takes it again later. Rank 1's disk tier
holds rank 1's half of what rank 0's retains, so both need `--cache-disk` with
the same `--cache-disk-bytes`, or neither.

A peer that exits or loses the link fails rank 0's open requests, and rank 0
then exits with status 1. A model call that fails for another reason than the
request's own constraint (a device or memory error, a lost exchange) breaks
the pair at once too, since the other rank's half can no longer match it; so
does such a failure of one member of a batched call. A constraint that cannot
go on (a structured-output grammar limit, no valid token, a refused token)
fails only its request on both ranks, when rank 1 holds the same constraint:
rank 0 sends its source, and a source rank 1 cannot rebuild breaks the pair. A
constraint without a source (one an extension built) runs one token at a time
and is applied on rank 0 alone. Run both under a supervisor that restarts
them; a restarted rank pairs again.

A work request that completes flushed (`IBV_WC_WR_FLUSH_ERR`) or out of
retries (`IBV_WC_RETRY_EXC_ERR`), or creating, posting to or connecting a TP
queue pair that fails with `ENOTCONN`, means the driver stopped the link: the
first one fails the pair at once, and the reason reads `the RDMA link on
<device> stopped (...)` with the reload of the driver on both hosts that
brings it back. Retry-exceeded is also what a peer host that crashed or lost
power leaves, so the message names that case too. The same message ends a pairing that hits a stopped link
while it sets up. A restart without the reload fails the same way.

Either rank exits at once on SIGINT or SIGTERM while it pairs or loads. Rank 0
sends no goodbye when its HTTP server fails to start or throws, or a signal
arrives between its load and serving, so rank 1 then exits with status 1. Once
serving, on SIGINT or SIGTERM rank 0 shuts down as a single host does,
releases its model and cache (which finishes the cache's disk writes), sends
rank 1 its last cache notices and then tells rank 1 it stopped; rank 1 losing
the link during that shutdown does not change rank 0's exit status. Rank 1
exits with status 0 after rank 0's goodbye or its own SIGINT or SIGTERM, and
with status 1 when the pair breaks. When it stops once serving, it drops its
queued spill writes (copies already on disk stay) and, for up to 10 minutes,
reads rank 0's last cache notices after a goodbye and finishes the disk writes
rank 0's disk entries need, logging `tp_peer_store_flushing` progress, and
closes its store. A graceful stop can thus take up to 10 minutes on rank 0
(its cache's disk writes) and then up to 10 more on rank 1: give both
supervisors stop timeouts that long (systemd `TimeoutStopSec`, `docker stop
-t`), or a restart restores less; another signal during the flush abandons it
at once, and rank 1 then exits with status 1 even after a goodbye. Since rank
1 exits with status 0 after a graceful rank 0 stop, supervise the ranks
together: restart rank 1 whenever rank 0 restarts, or run it with
`Restart=always`. A restarted rank 1 with a disk tier waits up to 11 minutes
for the previous one to release the store's directory before it pairs and
loads its model.

TP=2 refuses LoRA adapters before the ranks pair. The cache does not rewrite a
replayed answer to the tokens a live frontier sampled for the same text, since
rank 1 already has the request's prompt as rank 0 submitted it: a client that
replays answers with a different tokenization reuses less of them than on one
host.

> **Warning:** the token authenticates the pair, but rank 0's bind address
> receives model inputs in the clear. Bind it to a link the two hosts own.

## Lifecycle and limits

Qwen image inputs have no fixed image-count cap. Their expanded tokens must fit
the model context; image-byte, pixel, request-body and read-time budgets still
apply to the submitted history, including base64 images.

The HTTP transport bounds connection count and request-body size. The scheduler
bounds admission and output buffering and propagates client cancellation to
model runners. An in-flight GPU operation may finish before its request retires.
See the [command line](../cli/README.md) for supported configuration flags.

Admission groups text requests by client IP address across chat and
compatibility endpoints. The client is the socket peer, except that a loopback
peer is taken to be a reverse proxy on the same host: the client is then the
rightmost address in `X-Forwarded-For` that is not loopback, so chained local
proxies are skipped. Each proxy appends the address it received the connection
from, so entries a client wrote itself stay to the left and cannot select its
identity. Without the header, with only loopback entries, or when the rightmost
other entry is not an address, the peer stays the client. For any other peer
the header is ignored: clients behind a proxy on another host or behind NAT
share one quota. IPv4-mapped IPv6 addresses count as IPv4, and an IPv6 zone is
dropped. Local processes can set the header and choose their identity; without
it they share the loopback quota.

This trusts every loopback forwarder to append the address it received the
connection from. A forwarder that passes the client's header through unchanged
lets that client choose its identity: `ssh -L`, socat, stunnel, `kubectl
port-forward` and other TCP-level tunnels, HAProxy `option forwardfor if-none`,
and nginx without `proxy_set_header X-Forwarded-For
$proxy_add_x_forwarded_for;`. Such a client can take a fresh
`--max-pending-per-client` allowance per request, fill another client's
allowance by naming its address, and choose the address admission logs record.
`--max-pending` still bounds the queue. llama-swap and Caddy append the header
by default.

Cancellation retains the last successfully executed conversation frontier and
the immutable prompt snapshot. It does not execute a selected but unfinished
token to populate the cache. A failed model operation invalidates its mutable
state; the prompt snapshot remains available for safe replay. Image identity,
positions and speculative state participate in restoration and cache isolation.

`GET /health` reports process liveness. `GET /ready` returns 503 until a model
service is ready, then reports `status` and the active model. Both read the
recorded device state without performing GPU work on each poll. A server with
a job queue (`gufo serve video` and the media servers) adds `jobs_queued` and
`jobs_running` to both bodies, so a proxy that stops idle servers can see a job
that runs after its `POST` answered (#2291). The queues publish the two counts
as atomics whenever they change, under their own lock; the health answer reads
them without it, so the liveness lane below never waits on a job queue's sweep
or persist.

A health poll that arrives with the connection budget spent is answered anyway,
outside the request pipeline: the transport reads just its request line, and
the same function the dispatched route calls composes the reply, so a saturated
server answers a poller like an idle one. A poll is never admitted as a request
and never waits for a lane. The four aliases `/`, `/health`, `/v1/health` and
`/healthz` take that lane; `/ready` does not, because readiness reads service
state only the handler can see. The out-of-pipeline answer carries the shared
header set - `Content-Type` and the three `Access-Control-*` fields - plus
`Content-Length` and `Connection: close`; `Date` and `X-Request-Id` are absent
by design, because the pipeline composes both and the liveness answer is written
beside the pipeline. Any other request at the limit keeps the byte-identical
503 refusal, written once its request line has been read or after 500 ms.

HTTP model replacement and persistent Responses
conversations are not implemented.

While `gufo serve llm` loads its model and walks the disk cache tier, the port
already answers every request it admits, `/health` included, with 503 and
`Retry-After: 1`, as llama-server does. A health poll that arrives while the
connection budget is spent too takes the liveness lane above, which consults
device state only, so it answers 200 `{"status":"ok"}` with neither `progress`
nor `Retry-After`: liveness is not readiness. The body carries llama-server's error
object plus the load stage as top-level `progress` (0 to 1) and `message`:

```json
{"error":{"message":"Loading model","type":"unavailable_error","code":"loading"},"progress":0.05,"message":"Loading weights"}
```

The stages are `Opening model` (0), `Loading weights` (0.05) and
`Preparing sessions and cache` (0.9), which includes the disk-tier walk.
`progress` marks the stage, not a share of the remaining time. A refused connection therefore
means the process is not running; supervisors such as llama-swap, which treat
only a 200 health check as ready, keep waiting until the model is loaded. If
the address cannot be bound early, the port stays closed until the load ends.

A GPU reset (for example `amdgpu` recovering from a MES hang) permanently
invalidates the process's HIP context. The text scheduler checks it after five
seconds of continuous idle time, then every five seconds while idle. The probe
uses a preallocated four-byte buffer and private stream. Submission and polling
never wait for completion; an outstanding probe is reused. Arriving requests
interrupt the idle wait and execute without waiting for that probe. Active
inference performs no periodic device checks.

After a generation failure the scheduler also runs a bounded device probe
(at most 5 s), before invalidating request state.
Only a hard HIP error from the probe
marks the device lost. A probe still pending after 5 s may be queued behind
long kernels, so it logs `event=device_probe_timeout` and counts as usable. A
usable device leaves the original failure unchanged. A lost device logs
`event=device_lost remedy=restart reason=<driver error>` once and makes the
loss permanent for the process:

- the failing request reports `device_lost`: a 503 with
  `GPU context lost; restart required` and no `Retry-After` before the
  response starts, or the same code in the stream's terminal error event
  after it started. `/v1/responses` streams end with `response.failed`
  carrying the Responses `server_error` code, since that code enum is closed;
  the message names the device loss;
- `/health`, `/ready` and their aliases return 503 with
  `{"status":"device_lost","error":{...,"code":"device_lost"}}`;
- every text-backend `POST` route, including unimplemented stubs that would
  otherwise answer 501, returns 503 `device_lost` without reaching the device;
- `gufo serve embedding` probes the same way after a failed device batch. It
  logs `event=device_lost` once, and its failing and later `/v1/embeddings`
  requests return 503 `device_lost`;
- `gufo serve image` relies on the model's runner, which reports the loss after
  a failed request (`ImageRunner::DeviceLost`). It logs
  `event=device_lost remedy=restart reason=<driver error>` once. That request,
  the ones waiting for the model and later ones return 503 `device_lost`, and
  only the first reached the runner: `/v1/images/generations` and
  `/v1/images/edits` carry it as the error's `code`, `/sdapi/v1/txt2img` and
  `/sdapi/v1/img2img` as `status` beside their `error` string. A request refused
  with 400 and one whose images were finished keep their answer;
- `gufo serve video` asks the model's runner as well
  (`VideoRunner::DeviceLost`). MiniMax H3 probes the device after each failed
  generation;
- `gufo serve` logs `event=device_lost_shutdown`, lets the requests in progress
  answer for up to 1 s, runs the `SIGTERM` shutdown
  and exits with status 75 (`EX_TEMPFAIL`), also when an external `SIGTERM`
  stops it after the loss, whether or not a request reported it. Teardown can block on the dead device, so the
  process exits with status 75 after 10 s regardless.

A device call that never returns is a different failure: nothing fails, so
nothing is probed, and the server keeps answering `/health` and sending stream
heartbeats while generation has stopped. `--stall-timeout-ms MS` bounds that.
Progress means a request being admitted, a work unit starting, a runner
polling a request's cancellation check, a pending checkpoint capture
completing, or the idle wait returning. Runners poll that check between the
device calls of a prompt pass. A pass over a long prompt keeps progressing
for as long as it runs, and a pass stuck in a device call does not. A runner
must therefore not poll the check while it waits for the device, or a hung
kernel would look like progress. Loom runs
a pass as one call without polling, and the TP=2 runner keeps the check from
its model. For those two runners, a pass counts only when it starts. When the
scheduler has work but none of those happens for `MS`, it logs
`event=device_lost remedy=restart reason=scheduler made no progress for <MS> ms`
and follows the lost-device path above, including the exit with status 75 and
the `gufo_device_lost_total` increment. This covers a hang on the scheduler
thread, in a capture the scheduler is waiting for, and in the idle device
probe. Detection takes between `MS` and about 1.5 times `MS`. Requests already
in flight end when the process exits. The default, 0, disables the check;
other values must be at least 60000, because a deep checkpoint capture or a
post-failure device probe can legitimately hold progress for tens of seconds.
An idle server and a queued request never count as stalled. While any other
request is still progressing, a hung capture is not reported; it is once
nothing else can run. A disk-cache write that never completes is not detected
while generation continues.

Text streams defer HTTP headers until the scheduler admits the request and
starts its prompt, or until the request has waited five seconds in the queue,
whichever comes first. Chat's initial role and Responses lifecycle events are
sent with them. Failures before that point return a JSON error with an
appropriate 5xx status; device loss is 503 `device_lost`. Later failures, even
before the first token, use terminal SSE errors. Heartbeats begin once headers
commit, so long prefills and queue waits keep sending bytes. Explicit
`return_progress: true` sends headers immediately and adds live prefill
progress.

`/metrics` exposes `gufo_device_lost_total`, incremented once per confirmed
context loss, including idle detection. It stays unchanged for recoverable
errors and pending probes. The counter resets when the process restarts; the
fatal loss log and supervisor exit status remain useful when a metrics scrape
misses the brief period before exit.

`gufo diagnose` inspects system availability in a separate process. It cannot
validate the serving process's existing HIP context; use the serving health
endpoints and a supervisor restart policy for this failure mode.

The listener observes the sticky loss independently of response writes, so
a blocked streaming client cannot delay arming that watchdog. Failed resident
requests retain their state and snapshot workers until process exit, avoiding
HIP resets, frees and transfer joins on the lost context. The watchdog is armed
before logging or shutdown; the fatal exit bypasses model destructors and log
flushing. The operating system reclaims those resources.

Run the server under a supervisor that restarts on failure, such as systemd
`Restart=on-failure` or a container `restart: always`/`on-failure` policy;
a restart is the only recovery.

## Experimental media routes

`gufo serve audio-generation`, `gufo serve frame-postprocess` and
`gufo serve object-generation` serve providers of the `audio_generation`,
`frame_postprocess` and `object_generation` capabilities. Only the capability
names are stable; the runner contracts live in
`gufo/ext/experimental/{audio_generation,frame_postprocess,object_generation}.hpp`
and the routes, fields and job objects may change in any release. The
launcher (`src/serving/media/media_service`) picks the first built,
available provider of the capability whose probe claims `--model`, and fails
with exit status 2 when none does. The Rust routes
(`src/serving/api/router/src/media.rs`) come before the H3 video routes, so a
media server answers `/v1/videos/upscale` and `/v1/videos/interpolate` while
`/v1/videos` and `/v1/videos/{id}` stay with `gufo serve video`.

| Capability | Route | Kind | Result |
| --- | --- | --- | --- |
| `audio_generation` | `POST /v1/audio/music` | Job `audio_...`, object `audio.music` | WAV, or MP4 with the input video |
| `audio_generation` | `POST /v1/audio/sound-effects` | Job `audio_...`, object `audio.sound_effects` | WAV, or MP4 with the input video |
| `frame_postprocess` | `POST /v1/images/upscale` | Synchronous | `{"data":[{"b64_json": PNG}]}` |
| `frame_postprocess` | `POST /v1/videos/upscale` | Job `video_...`, object `video.upscale` | MP4 (H.264, source audio copied) |
| `frame_postprocess` | `POST /v1/videos/interpolate` | Job `video_...`, object `video.interpolation` | MP4 at the target rate |
| `object_generation` | `POST /v1/3d/generations` | Job `object_...`, object `3d.generation` | GLB (`model/gltf-binary`) or another declared format |

**Requests** are a JSON object or `multipart/form-data`. Media fields (`image`,
`video`, `reference_audio`) are a `data:` URL in JSON or a file part in
multipart; Gufo fetches no remote URL. Multipart numbers and booleans are
parsed from their text, and a `gufo` part holds JSON. `video_id` names a
completed MP4 job of the same server instead of `video`; giving both is 400.
Fields:

- Music: `prompt`, `negative_prompt`, `lyrics`, `language`, `bpm`, `key`,
  `beats_per_bar` (all three or none), `duration` (seconds), `reference_audio`,
  `video`/`video_id`, `image`, `score`, `score_format` (default the model's
  first declared format), `plan_only`,
  `guidance`, `steps`, `seed`, `response_format` (`wav` for PCM16,
  `wav_float` for 32-bit float, or `mp4`).
- Sound effects: the music fields without `lyrics`, `language`, `bpm`, `key`,
  `beats_per_bar`, `score`, `score_format` and `plan_only`.
- Upscaling: `image` or `video`/`video_id`, `scale` (a declared factor,
  default the first declared), `response_format` (`b64_json`, images only).
- Interpolation: `video`/`video_id` and exactly one of `fps` (above the source
  rate, at most 240) or `multiplier` (above 1, at most 16, for a rate of at
  most 240).
- 3D: `prompt`, `image`, `seed`, `steps`, `guidance`, `response_format`.
- Every route: `model` and `gufo`, an object of the provider's declared request
  options.

The provider's capabilities mark each field `required`, `optional` or
unsupported, and `GET /v1/models` lists them under `gufo.fields` with the
routes, duration control, score formats, scales, input limits, output formats
and request options. A field the route does not know returns 400
`unknown_parameter`; a known field the model does not declare returns 400
`unsupported_parameter`; both name the field in `param`. Missing required
fields, bad types and values, an undeclared route for the model (`param`
`model`), undecodable media and the runner's `ValidateRequest` also answer 400
before any job is queued; when an exact duration is taken from a video, the
job checks it, and asks `ValidateRequest` again, once the video is decoded. An unknown `model` returns 404 `model_not_found`; a
route of another capability returns 503 `media_service_unavailable`.

**Jobs** run one at a time on a worker thread, behind a queue of 4 (429
`queue_full` when full). `POST` answers 202 with the job object and a
`Location` header; `GET {route}/{id}` returns it with `status` (`queued`,
`in_progress`, `completed`, `failed`, `cancelled`), `progress` (0-100), the
runner's `gufo.phase`, `gufo.completed` and `gufo.total`, its result metadata
(`finish`, `seed`, `telemetry`, sizes) and `gufo.files`.
`GET {route}/{id}/content` returns the result with its media type, and
`/score` the score of a music job; both answer 409 `job_not_ready` until the
job completes. Range requests are not supported. `DELETE {route}/{id}` cancels
a queued or running job through the runner's cancellation check and removes
its files; a running FFmpeg step finishes before they go. The `POST` header
`X-Gufo-Job-ID`, 24 lowercase hex digits, chooses the digits of the job's ID
(`audio_<digits>` on an audio route; 409 `job_exists` while the server holds
that ID), so a client can follow or cancel a job whose `POST` it holds. Draw
new digits for each job. `Prefer: wait` (24
hours) or `wait=N` (seconds, at most 24 hours) holds the `POST` until the job
ends and returns the content with `Preference-Applied: wait`, 400 when the job
found its input invalid (`invalid_input`: an unreadable or oversized video, a
target rate not above the source or above 240 fps, a duration taken from the
video that the model refuses), 500 for other failures, 409
`job_cancelled` when it was cancelled, or the job object with 202 when the
wait expires. Content downloads stream from the job file.

Job files live under `--root` (default `media-jobs` in the working directory)
and expire `--ttl` seconds (default 3600, 1 to one year) after the job ends.
Startup removes job directories a previous process left, so jobs don't survive
a restart, and a server refuses to start on a root another live server holds:
give each server its own `--root`. When a job ends, its directory keeps only
the published result; staged inputs and raw frames go at once.
Videos are decoded with `ffprobe` and `ffmpeg` from `PATH` into raw RGBA files
of at most 3,600 frames, 3840x2160 pixels per frame and 2^31 pixels in all,
at 0.1 to 1,000 fps, resampled to a constant rate (a variable-rate source to
the average rate its container reports), and encoded the same way; the runner
sees one frame or one frame pair at a time, except an audio runner, which
receives the whole decoded clip, at most 2^28 pixels, at the rate and size its
capabilities ask for. A `duration`, given or taken from the video, is at most the model's
`max_seconds` and never above an hour.

## Reranking

`gufo serve rerank` scores documents against a query. `POST /v1/rerank`,
`/v1/reranking`, `/rerank` and `/reranking` (the routes llama-server serves
and llama-swap forwards) and Cohere's `/v2/rerank` (which vLLM also serves, and
where Cohere's SDK v2, LangChain's and LlamaIndex's `CohereRerank` and
LiteLLM's `cohere/` provider post) share one handler in
`src/serving/api/router/src/rerank.rs`. The router registers it only when the
server has a rerank service, so a rerank-only server needs no text backend and
the llama-server stubs do not shadow it. Without a
rerank service, a text server keeps the stubs and answers 501, and other
servers answer 404. The in-tree model is
[Qwen3-Reranker 0.6B](models/qwen3-reranker-0.6b/README.md)
(`src/models/qwen3_reranker`); other extensions register a `RerankProvider`
(`gufo/ext/rerank.hpp`) the same way. llama-swap does not route
`/v2/rerank` by model; give Cohere clients the base URL
`http://<llama-swap>/upstream/<model>`, which it forwards with the prefix
removed.

```sh
curl http://localhost:8080/v1/rerank -d '{
  "query": "capital of France",
  "documents": ["Paris is the capital of France.", "Bananas are yellow."],
  "top_n": 1
}'
```

```json
{"model": "my-reranker", "object": "list",
 "usage": {"prompt_tokens": 61, "total_tokens": 61},
 "results": [{"index": 0, "relevance_score": 0.99}]}
```

The response format is llama-server's (`format_response_rerank` in its
`server-common.cpp`); requests are checked more strictly (see the table).
A body with `texts` is the TEI form and is answered with a bare array of
`{"index", "score"}` objects, plus `text` when `return_text` is true. Any other
body is the Jina form and is answered as above. Both are sorted by descending
score, with equal scores in input order, and cut to `top_n`. `usage` sums the
tokens of every document scored, not only the ones returned. Scores are the model's own and comparable only within one request.

| Field | Rule |
| --- | --- |
| `query` | Required. A string, a `{"text", "image"}` object or `{"content": [...]}`; empty is a 400 `empty_query`. |
| `documents`, else `texts` | A non-empty array of strings, `{"text", "image"}` objects or `{"content": [...]}` objects, at most `RerankService::kMaxDocuments` (2,048). |
| `text`, `image` | llama-server's object form: each a string or a non-empty array of strings, the images after the text. An image is a URL, a data URL or raw base64. |
| `content` | The typed parts of [embeddings](#embeddings), in order: `text`, `image_url`, `input_video` and `input_audio` (`data` or `url`), plus vLLM's `video_url` (`{"url"}`). Another type is a 400 `unsupported_input`; only empty text is a 400 `empty_input`. |
| `top_n` | An integer from 0; defaults to the document count and is clamped to it. Negative is a 400 `invalid_top_n`. |
| `return_text` | Read in the TEI form only. |
| `return_documents` | Read in the Jina form only, default false as in llama-server. Each result then carries `document`: `{"text": ...}` for a string, the object as sent otherwise, as vLLM and Jina return it. |
| `instruction`, `truncate` | Gufo members passed to the runner in `RerankRequestOptions`. |
| `model` | Optional; empty, a served ID or alias, else 404 `model_not_found`. The response carries the primary ID. |
| Any member other than `text`, `image` or `content` (such as `video`) in a query or document | 400 `unsupported_input`. Null members are ignored; `text` or `image` with `content` is a 400. |

The service hands the whole request to the runner in one call, the query and
each document as a `RerankInput` of `EmbeddingPart`s. The host reads no media;
the runner fetches and decodes it and owns its limits. TEI's `return_text`
returns a document's text parts. Runner statuses map to 499 `cancelled`, 400
`context_length_exceeded` (naming `failed_index`), 400 `invalid_input`, 400
`unsupported_input` (a part kind the model cannot score, such as an image for a
text-only model), 500 `rerank_failed` and 503 `device_lost`; a runner that returns the wrong number of scores, or a
non-finite one, is a 500. `tests/serving/api/rerank_api_test.cpp` covers the handler
and service without a socket, and `TestRerankService` in
`tests/serving/api/http_server_test.cpp` covers the server.

## Metrics

`/metrics` renders a registry that lives in Rust (`src/serving/metrics`, wrapped
for C++ by `src/serving/metrics/cpp/metrics.hpp`) in the Prometheus text format. A process
serves one model class, and the server answers `GET /metrics` and
`GET /v1/metrics` from that class's registry. `Host::metrics` in
`src/serving/api/router/src/host.rs` picks the registry, from the text backend, then the
embedding service, then the ASR or TTS service, then the rerank service. A
server with none of them, such as the image, video and decision servers,
answers 404.

The text server registers its families once, in `TextMetrics`
(`src/serving/text/scheduler/src/metrics.rs`), and the scheduler and request paths
update them through typed handles. An embedding, ASR or rerank server never
constructs `TextMetrics`, so no `llamacpp:*` family appears there. An update
neither locks nor allocates. A text scrape sets the process-global gauges and
renders them under one mutex, so concurrent scrapes do not interleave.

Families render in registration order, and `GET /metrics` answers with
`Content-Type: text/plain; version=0.0.4`. Integer samples print as integers.
Fractional samples print with 17 significant digits, as a C++ stream set to
`max_digits10` does, so 0.1 reads `0.10000000000000001`. A non-finite sample
reads `NaN`, `+Inf` or `-Inf`. A histogram has fixed upper bounds chosen at
registration and renders as cumulative `_bucket{le="..."}` lines with `_sum`
and `_count`. Its bounds and sum print in the shortest form that reads back
exactly, so `le="0.1"` stays `0.1`. A histogram counts a non-finite observation
in its `+Inf` bucket and in `_count` but leaves it out of `_sum`.
`gufo_device_lost_total` counts confirmed GPU context losses.
`tests/fixtures/metrics/text_server.golden` pins the text server's body byte
for byte.

The embedding service owns its own registry, built in the `gufo-embed` crate
(`src/serving/embed/src/metrics.rs`) when the service is
constructed, and records in `Service::run`, which every request goes through.
The counters cover calls that reach the
service. The readiness and device-lost gates (503) and the
route's 400 rejections of a malformed request body run before the service,
so those answers count nowhere. A call counts once, as `ok`, `invalid`, `error`,
`cancelled` or `device_lost`. `invalid` covers the 400-class statuses
`kInputTooLong`, `kInvalidInput`, `kInvalidAudioInput` and
`kInvalidVideoInput`. `error` covers `kFailed`, including a call to a service
that is not ready.

The service decides whether a result is usable before it ends the call, so the
status matches the HTTP answer. After the runner reports `kOk` the service
still returns `kCancelled` when the caller's cancellation check is true, and
`kFailed` when the batch does not hold one non-empty finite embedding and one
token count per input or when a requested `dimensions` prefix has no usable
norm. Tokens count only for calls that end `ok`.

| Family | Type | Meaning |
|---|---|---|
| `gufo_embedding_requests_total{status}` | counter | Requests by outcome (`ok`, `error`, `invalid`, `cancelled`, `device_lost`). |
| `gufo_embedding_inputs_total{modality}` | counter | Input parts received by the service before the runner runs, by `text`, `image`, `audio` or `video`. Parts of a request that is then rejected still count. |
| `gufo_embedding_input_tokens_total` | counter | Tokens embedded by successful requests, after truncation. |
| `gufo_embedding_request_seconds` | histogram | Time from admission to the end of a request, in buckets from 5 ms to 30 s. |
| `gufo_embedding_queue_seconds` | histogram | The runner's `EmbeddingBatch::queue_ms`: time the request spent blocked behind other requests inside the runner, summed over every wait, in buckets from 1 ms to 1,200 s. EmbeddingGemma 2 on HIP counts each batch a split request waits for; time spent in a batch shared with other requests is not a wait. On the NPU it is the wait for the encoder. Observed for every outcome the runner reports it on, and never for a runner that does not, so the count shows how many requests reported. Unlike `gufo_request_queue_seconds`, it can include waits after work has started. |
| `gufo_embedding_requests_in_flight` | gauge | Requests admitted and not yet finished. |
| `gufo_device_lost_total` | counter | Confirmed GPU context losses, incremented when the service first reports a lost device. |

Batching happens inside the extension's runner, so the service has no device
batch to time and exports no per-batch histogram; the runner reports the
request's queue wait instead.

The ASR service owns its registry the same way, built in `Metrics`
(`src/serving/audio/src/metrics.rs`) when the service is constructed. It records
in `AsrService::Transcribe` and where the service creates realtime sessions, so
the HTTP and WebSocket paths and extension callers count alike. A `Transcribe`
call counts once. It ends `ok`, `cancelled` when it fails and the caller's
cancellation check is true afterwards, `invalid` when it fails with
`result.invalid_audio` or `result.invalid_request` set without cancellation,
or `error` otherwise,
including a service that is not ready. The counters cover calls that reach the
service. The readiness gate (503) and the routes' 400
rejections of a malformed request run before the service, so those answers
count nowhere.

| Family | Type | Meaning |
|---|---|---|
| `gufo_asr_requests_total{status}` | counter | `Transcribe` calls by `ok`, `error`, `cancelled` or `invalid`. |
| `gufo_asr_audio_seconds_total{kind}` | counter | Seconds of audio transcribed. `batch` adds `audio_samples / sample_rate` from the runner's result for each successful call. `live` adds the samples of each `Push` that succeeds, at the rate the session was created with. Voice conversations add nothing. |
| `gufo_asr_request_seconds` | histogram | Wall time from admission to the end of a call, in buckets from 50 ms to 120 s. It includes time queued behind other requests. An injected runner waits at the transcription gate. The native runtime takes no gate and waits at its own per-chunk admission. |
| `gufo_asr_queue_seconds` | histogram | The runner's `timings.queue_ms`: time the call spent blocked behind other requests inside the runner, summed over every wait, in buckets from 1 ms to 1,200 s. Qwen3-ASR counts its frontend admission and every per-chunk GPU turn, so the value includes waits between a request's own chunks, unlike `gufo_request_queue_seconds`. Observed for every outcome the runner reports it on, and never for a runner that does not, so the count shows how many calls reported. |
| `gufo_asr_real_time_factor` | histogram | Processing seconds divided by audio seconds for successful calls, in buckets from 0.01 to 2. Processing time is the runner's `timings.total_ms` less its `timings.queue_ms` when `total_ms` is nonzero, and wall time otherwise. `total_ms` includes the runner's own waits, so a runner that reports no `queue_ms` counts them as processing. |
| `gufo_asr_requests_in_flight` | gauge | Calls admitted and not yet finished. |
| `gufo_asr_live_sessions`, `gufo_asr_voice_sessions` | gauge | Realtime sessions that are open. |
| `gufo_asr_sessions_total{kind}` | counter | Realtime sessions opened, by `live` or `voice`. |

The service returns each realtime session wrapped in an object that holds the
gauge for the session's lifetime, so every path that destroys the session
releases it. The ASR path does not detect a lost device, so an ASR server
exports no `gufo_device_lost_total`.

The TTS service owns its registry the same way, built in `SpeechMetrics`
(`src/serving/audio/src/speech_metrics.rs`) when the service is constructed. A
request is admitted by `Speech::admit`, which returns a `Flight`. Every holder of
a clone keeps the request in flight, and the last holder to drop it counts the
request. `Speech::run_with`, which every speech request goes through, records how
the runner left it. The code that sends the reply records whether the client got
all of it. The HTTP route, the speech WebSocket and extension callers therefore
count alike. The counters cover requests that reach the service. The readiness
gate (503), the routes' rejections of a malformed request body, and the
WebSocket's own message errors run before the service, so those answers count
nowhere.

A request counts once, as:

- `ok`, when the runner succeeded and the client got all of the reply.
- `cancelled`, when the runner failed and the caller's cancellation check is true
  afterwards, or when the client left before it got all of the reply.
- `error`, otherwise. This includes a service that is not ready, a full queue,
  audio at a rate other than the service's, audio that has no encoding, and a
  reply that nobody reported as sent.

The client has all of a reply at these points:

| Reply | Point |
|---|---|
| HTTP WAV, PCM and server-sent events | hyper has taken the last frame of the body, which `Delivered` in `gufo-http-server` reports. A WAV body goes to hyper in pieces of 64 KiB, and hyper takes the next piece only while its write buffer has room. What stays unsent is what hyper and the socket hold. `GufoHttpServer::stop` still writes an answer that is finished. |
| WebSocket `synthesize` | the `audio.done` event was sent, after the audio (`Audio::on_delivered` in `gufo-speech-stream`). |
| WebSocket dual track | the `audio.done` event of the utterance was sent (`Host::dual_track_sent`). |

| Family | Type | Meaning |
|---|---|---|
| `gufo_tts_requests_total{status}` | counter | Requests by `ok`, `error` or `cancelled`. |
| `gufo_tts_input_characters_total` | counter | Unicode characters of text in successful requests, counted as the runner takes the text, so text that arrives while the speech plays is included. Bytes stand in for text that is not UTF-8. |
| `gufo_tts_audio_seconds_total` | counter | Seconds of audio in each successful request, at the service's sample rate: the samples of the runner's final result, or those it streamed when the final result holds none. |
| `gufo_tts_request_seconds` | histogram | Wall time from admission to the last byte of the reply, in buckets from 50 ms to 120 s. It includes time queued behind other requests and, for a request whose text arrives while it plays, time spent waiting for that text. |
| `gufo_tts_queue_seconds` | histogram | Time from admission until the runner starts, in buckets from 1 ms to 1,200 s. Observed for every request that reaches the runner, but only when the runner takes one request at a time. A runner that admits overlapping requests has no queue in the service, so it observes nothing. |
| `gufo_tts_time_to_first_audio_seconds` | histogram | Time from admission to the first audio the runner hands over, in buckets from 50 ms to 120 s. Observed only for requests that stream their audio (`pcm` and server-sent events over HTTP, and the WebSocket's non-WAV formats), whatever their outcome, and never for a request that returns one WAV file. It includes queue time and, when the text arrives while the speech plays, the wait for that text. |
| `gufo_tts_real_time_factor` | histogram | Seconds from admission to the last byte of the reply of a successful request, less its queue wait, divided by the seconds of audio, in buckets from 0.05 to 5. The time includes writing the audio to the client. Not observed when the text arrives while the speech plays, because the wall time then includes waits for text. |
| `gufo_tts_requests_in_flight` | gauge | Requests admitted and not yet delivered. A request that waits for its text counts until it ends. A live session that gets no text holds the gauge until its socket closes, which happens after 120 s without a client message or sent audio. Pings do not count. |

The runner reports no timings of its own,
so every time is the service's wall clock. The TTS path does not detect a lost device, so a TTS server exports no
`gufo_device_lost_total`.

The rerank service owns its registry the same way, built in the same module when
the service is constructed, and
records at `RerankService::Rerank`, so HTTP requests and extension callers
count alike. The counters cover calls that reach the service; the readiness and
device-lost gates (503) and the handler's 400 rejections run before it, so
those answers count nowhere. A call counts once. `invalid` covers
`kInputTooLong`, `kInvalidInput` and `kUnsupportedInput`; `error` covers
`kFailed`, including a call to a service that is not ready.

| Family | Type | Meaning |
|---|---|---|
| `gufo_rerank_requests_total{status}` | counter | `Rerank` calls by `ok`, `error`, `cancelled`, `invalid` or `device_lost`. |
| `gufo_rerank_documents_total` | counter | Documents of every call the service admitted, including calls that later fail. |
| `gufo_rerank_input_tokens_total` | counter | Tokens the runner reports for successful calls, after truncation. |
| `gufo_rerank_request_seconds` | histogram | Wall time from admission to the end of a call, in buckets from 5 ms to 30 s. |
| `gufo_rerank_requests_in_flight` | gauge | Calls admitted and not yet finished. |
| `gufo_device_lost_total` | counter | Confirmed GPU context losses. |

`/metrics` exposes total prompt/generated tokens and the latest prompt/decode
speeds. The token counters advance as each prefill chunk and generated token
executes, so their rates show live throughput; prompt tokens exclude cache
hits. `llamacpp:requests_processing` counts admitted requests, including cache
preparation and cleanup; `llamacpp:requests_deferred` counts requests waiting
for a session. The speed gauges retain the latest nonzero request rates.
`gufo_request_queue_seconds` and `gufo_time_to_first_token_seconds`
are histograms with buckets from 1 ms to 1,200 s. Both start at `request_start`,
set when the HTTP handler hands the request to the backend. The scheduler
observes queue time once at admission by a session, including cache preparation
(state wait and cache restore), which is the `queue_ms` value in the request
log, and time to first token at the first generated token. Requests that end
before admission or before a token are not observed.

`gufo_decode_submission_rows` measures how full decode calls are. The runner
pool records one row for each single-request call (`Advance`, including serial
fallback, or a multi-token `DecodeStep`) and the number of submitted rows for
each `AdvanceBatch` or `DecodeBatch` call. A multi-token row can accept several
tokens. The histogram includes calls that fail. It excludes requests cancelled
before submission and prefill. A plan may allow more rows, and the runner may
split a batch internally. Divide the increase in `_sum` by
the increase in `_count` over the same interval to get mean rows per call.

When the scheduler finishes or cancels a request, whether or not the client
reads the result, it adds the request's cached prompt tokens
(`llamacpp:prompt_tokens_cached_total`), prefill and decode seconds
(`llamacpp:prompt_seconds_total`, `llamacpp:tokens_predicted_seconds_total`),
and raises `llamacpp:n_tokens_max` to its prompt plus generated tokens. A
request counts even if the client disconnects before reading it; requests that
fail in the scheduler, such as on a deadline or a runner error, add none of
these. Speculative verification rounds
(`llamacpp:spec_decode_num_drafts_total`), proposed and accepted draft tokens
(`llamacpp:spec_decode_num_draft_tokens_total`,
`llamacpp:spec_decode_num_accepted_tokens_total`) and proposed and accepted
prompt-lookup copies (`gufo_spec_lookup_tokens_total`,
`gufo_spec_lookup_accepted_tokens_total`) instead advance after each decode
step, like the token counters, so a failed request keeps the steps it ran.
llama-server adds its `spec_decode` counters only when a request ends; the
totals are the same once requests have finished. Backends that do not run
through the scheduler add them when the request ends.
`llamacpp:kv_cache_usage_ratio` is the in-flight prompt and generated tokens
over sessions times context; retained cache entries are not counted.
Each scrape sets `llamacpp:kv_cache_usage_ratio` and the shared-state and
prompt-state gauges from the backend. `gufo_shared_state_bytes`,
`gufo_shared_state_charged_bytes`, `gufo_shared_state_reclaimable_bytes` and
`gufo_shared_state_max_prompt_tokens` report the demand-mapped state the
sessions share, and `gufo_shared_state_waits_total`,
`gufo_shared_state_pauses_total` and `gufo_shared_state_preemptions_total`
count requests that waited, decoding requests that paused, and requests
stopped with `memory_pressure`. These families are absent from the text for
backends that do not share session state.
`gufo_prompt_state_budget_bytes` is the host RAM prompt state may claim before
admission refuses, `gufo_prompt_state_reserved_bytes` the bytes charged to
in-flight requests, and `gufo_prompt_state_available_bytes` the remainder.
These gauges appear only for runners that claim prompt state, whose prompts
allocate host KV rows as they grow. Qwen and Flash-Next allocate full-context
KV when a session is created and admit it at startup through
`per_request_state_bytes`, so they claim no prompt state and omit the gauges.
A claimed charge covers the deterministic KV rows a prompt writes; outstanding
requests are subtracted conservatively, even if their rows have already
committed. The check does not reserve output-token growth, evict caches or
recheck during generation; other allocations can still exhaust memory after
admission.
`Server-Timing`, generation `timings`, and Chat Completions `usage.gufo`
provide request-level measurements.

Each scheduled session also has its own counters, labelled `slot` with its
index in the session pool, the same `id` `/slots` reports:

| Family | Type | Meaning |
|---|---|---|
| `gufo_slot_prompt_tokens_total{slot}` | counter | Uncached prompt tokens prefilled by the session's requests. |
| `gufo_slot_prefill_seconds_total{slot}` | counter | Timed prefill work of the session's requests. |
| `gufo_slot_generated_tokens_total{slot}` | counter | Tokens generated by the session's requests. |
| `gufo_slot_decode_seconds_total{slot}` | counter | Timed decode work of the session's requests. |
| `gufo_slot_draft_tokens_total{slot}` | counter | Draft tokens the session's requests proposed. |
| `gufo_slot_draft_accepted_tokens_total{slot}` | counter | Draft tokens the session's requests accepted. |

`rate(gufo_slot_generated_tokens_total[1m]) /
rate(gufo_slot_decode_seconds_total[1m])` is each session's decode speed, and
`rate(gufo_slot_draft_accepted_tokens_total[1m]) /
rate(gufo_slot_draft_tokens_total[1m])` its current draft acceptance. The
scheduler creates the series for every session when it starts, so there is one
series per session index the process has run and no per-request label. A
model reload whose pool is no larger reuses the indices; a draining scheduler
and its replacement can both add to the same index. Idle sessions stop
advancing, and the counters reset only with the process.

The token counters advance exactly where `llamacpp:prompt_tokens_total`,
`llamacpp:tokens_predicted_total` and the two `spec_decode` token counters do,
so their sum over `slot` equals those counters for scheduled requests. Backends that do not run through the
scheduler add only to the aggregate counters. The seconds counters take the
request's own `timings.prompt_ms` and `timings.predicted_ms` as they grow:
after each prefill chunk and decode step, and once more when the request ends.
A step's time therefore follows the step's own rules:

- Prefill time is the chunk's wall time less the decode rounds the scheduler
  ran between its layer groups; those rounds count as their decoders' time.
- A batched decode step adds its whole wall time to every request in the batch,
  as the aggregate does, so the decode seconds of concurrent sessions add up to
  more than wall time and the per-slot rate is the speed each session sees.
- A speculative step's drafting and verification are decode time; its tokens
  are the accepted drafts and the verified token it publishes.
- Cache preparation, state waits and prompt snapshot capture are outside both.

When a request finishes or is cancelled its session counters hold the same
seconds the aggregate counters then add, so with no request in flight the sum
over `slot` equals `llamacpp:prompt_seconds_total` and
`llamacpp:tokens_predicted_seconds_total`. While requests run, the sum leads
the aggregate by their unfinished time. A request that fails keeps the seconds
it recorded, as both token counters keep its tokens, while the aggregate
seconds omit it.

`GET /slots` (alias `/v1/slots`) lists one llama-server slot per `--sessions`
entry. A session is processing from admission, including cache preparation,
until the request ends, so the processing slots match
`llamacpp:requests_processing`; queued requests do not appear.
`id_task` is the request id, or -1 when idle. `n_prompt_tokens` is the whole
prompt, `n_prompt_tokens_cache` the tokens restored from cache, and
`n_prompt_tokens_processed` the uncached tokens prefilled so far, as in
`timings.prompt_n`. `next_token[0].n_decoded` counts generated tokens and
`n_remain` the remaining token budget. `prompt_ms` and `predicted_ms` are the
request's timed prefill and decode work so far, as its session's `/metrics`
counters have recorded it. `draft_rounds`, `draft_proposed` and
`draft_accepted` are the request's speculative verification rounds and proposed
and accepted draft tokens so far, updated after each decode step; when the
request ends they equal the `draft_rounds`, `draft_proposed` and
`draft_accepted` of its log line, and `timings.draft_rounds`, `draft_n` and
`draft_n_accepted`. They are gufo fields; llama-server's `/slots` has none.
A long request whose acceptance stays far above the model's usual rate is
often repeating itself. Idle slots report zero counts and times and
`n_remain` -1. `task_id` and `state` (0 idle, 1 processing) remain for older
clients; `prompt` is always empty.
Slots and metrics are separate snapshots; requests can advance between polls.

`GET /props` reports what a text server runs, in llama-server's shape, so
llama-server tooling can record which model, build and settings answered it.
`?model=` is accepted and not required. `model_alias` is the served model
name, `model_path` is `--model`, `model_ftype` the tensor type that holds most
of a GGUF's weights, with ` mixed` after it below an 80% share, `build_info`
the version and revision `gufo --version` prints, `total_slots` the
`--sessions` count, `default_generation_settings.n_ctx` the per-session context
and `default_generation_settings.params` the sampling a request without
sampling fields gets, with `n_predict` and `max_tokens` -1 when no default
limit is set. `modalities.vision` is true only when a vision encoder
loaded. Fields the server cannot report are omitted rather than sent as zero.

`POST /apply-template` takes a Chat Completions body and returns
`{"prompt": "..."}`, the text the model's compiled chat template renders it
to, as llama-server's route does, so tooling can inspect, count or fingerprint
what a request becomes. `model` is optional. The server's `--think` and
`--reasoning-effort` defaults apply as in Chat, so a body that sets neither
shows what such requests run at; tool and response-format constraints add the
same text they add before generation. Nothing is tokenized, prefilled or
cached. An image renders as its single placeholder, not its expanded visual
tokens. `stream` is ignored, as in llama-server; template errors return 400
as in Chat, and backends that cannot render a template as text return 501.

`POST /tokenize` takes `{"content": "..."}` and returns `{"tokens": [...]}`,
the loaded model's token IDs for raw text. Control-token spellings become their
special tokens and nothing is prepended, as in `/completion` and llama-server's
defaults (`add_special` false, `parse_special` true). Those two fields and
`with_pieces` are accepted only at their defaults; other values return 400.
Nothing is prefilled or cached. Backends that cannot tokenize return 501.

Tokenizing an `/apply-template` result counts the rendered text as a raw
prompt. It may differ from the Chat request's token count: literal control-token
spellings in message content are preserved as text by Chat, and images expand
to visual tokens. For the Chat count, send the original request to
`/v1/chat/completions/input_tokens`.

Streaming terminal chunks always include llama.cpp-compatible `timings`, even
without `stream_options.include_usage`. `prompt_n` counts newly processed
tokens; `cache_n` counts reused tokens. llama-swap uses these fields on every
turn. Gufo-specific details stay in `usage.gufo`.

Not implemented yet: retained-cache KV metrics, a validated administrative reload/drain
interface, and in-process recovery after device reset or suspend/resume.

## Troubleshooting logs

Server lifecycle and request logs go to stderr. Each request gets an
`X-Request-ID` response header matching its `request=rN` log entries. Inference
requests log receipt and completion; streaming completion is logged after the
stream ends. Successful health/metrics and video-status polls are quiet at the
default level.

Set verbosity with `--log-level <error|warn|info|debug>` (default `info`);
`-v`/`--verbose` is shorthand for `--log-level=debug` and cannot combine with
the canonical spelling — passing both is a usage error rather than a precedence
to guess at. Each tier is a threshold, not only an addition:
`--log-level error` shows ERROR lines alone, so a 5xx response or stream
failure still logs while a 4xx refusal, which logs at WARN (a 429 admission
refusal included), is filtered out.

The threshold also covers the lifecycle lines. `event=listening` (the bound
address, auth mode and connection limits) and `event=shutdown_requested` (the
signal that asked for a stop) are INFO-tier, so `--log-level=warn` and
`--log-level=error` start and stop with no output at all. Keep the default
`info` for systemd units and CI that read the startup banner, or confirm boot
with `GET /health` or `GET /ready`.

On Linux the servers of one user find each other through a socket in
`$XDG_DATA_HOME/gufo/peers`, by default `~/.local/share/gufo/peers`, and log what
they learn: `event=peer_joined`, `peer_changed` and `peer_left` with
the other server's kind, model, state, PID and memory. A change of the memory
alone is DEBUG-tier, the rest INFO. `held_mib` is the
GPU memory the kernel counts for it, and with `--npu` its NPU memory. `expected_mib` is what it will probably
take on top: while it loads, the need its model announced or, for a model that
announces none, the size of its weight files; then what is promised to sessions
and the prompt cache. `state=not_responding` means
that its connection is open but was silent for 15 seconds. The servers also
tell each other the most their caches give back when the machine runs short of
memory, which `gufo diagnose` lists. This is information only: budgets and requests do not depend on it, and a server alone logs nothing.
Up to 65 servers meet. `event=peers_unavailable` says once why a server does not
take part, for example because the data directory belongs to another user; it
keeps trying. With a data directory it can't write to, a server joins one that is
already there, but can't be the first. Servers of different users do not meet.

The names of the socket and its lock file carry the boot ID of the machine, so
machines that share the data directory over a network drive each have their own
list. A boot leaves its empty lock file, and its socket when the last server was
killed. The server that keeps the list refreshes the time of its lock file every
hour. The next one to keep a list removes the files of other boots whose lock file
is older than two days. If a machine was suspended for longer, its server sees
within 5 seconds of waking up that the files are gone and makes them again; on a
network drive with cached file attributes this can take about a minute.

While the
server that hosts the socket is stopped but not ended (`event=peers_silent`), the
others learn nothing new.

A server warns before it loads a model that does not fit (`Not enough memory for
this model`), and goes on loading it. Such a load may fail, as the prompt cache
has to leave 4 GiB free. When the model announces its need, before it takes any
memory, the server reads the machine. The load waits for that, under 1 ms and at
most 1 second. The server adds what other servers still loaded at that time, and
compares that with the available memory and
all that the caches of the other servers could give back. GPU memory that no
listed server holds counts as if it could come back, as it may belong to a
server of another user. While another server loads, or loads for a request, this
leaves out what the driver has booked and not yet filled with pages (`GPUActive`
in `/proc/meminfo`, from Linux 7.1 on). An older kernel does not tell, and a
shortage can then go unnoticed while another server takes a very large buffer.
What another server still takes on the NPU as it loads is left out, as no number
of the machine tells how much of it is there already.
The warning names what is missing, who uses the memory
and only the steps that would make enough room. It stays silent when a number is
missing: a need without an error, a server of an older version on the
bus, no bus, a container that shows its own `/proc/meminfo`, a machine with ZFS,
whose cache is missing in the available memory, or GPU memory reserved by the
BIOS. The 4 GiB at which servers begin
to give back their caches are not asked for on top; they cover the
error of the needs, and a larger error raises the threshold. The need is that of
the moment at which a model is ready. For a model that loads on demand it also
has the peak of a default request (`later_mib`), and what such a server does not
hold yet counts as taken for the others. The buffers of the first passes and
conversations (`growth_mib`) take more later, so two servers that fit now can
still run short.

Under a memory limit of a cgroup, as in a container, the server also warns on a
line of its own (`Not enough memory for this model below the memory limit`). It
checks when the model announces its need, before the model allocates, and needs
no bus. It reads the room below the limit at the level on the path of its cgroup
that leaves the least. The room is the limit less what the cgroup holds, with
file pages and reclaimable slab counted as free. It warns when the host memory
of the need (`host_mib`), its managed memory (`managed_mib`) and its NPU buffers
(`npu_mib`, with what a request takes there later, `later_mib`) exceed that room
by 1 GiB or more, and says how far to raise the limit. The kernel charges host and managed memory as anonymous memory, and NPU
buffers as shared memory. GPU memory is left out because the kernel does not
always charge it to the cgroup. The check assumes one server per memory cgroup,
and counts another server in it as any other program. It stays silent for a need
without an error, where the cgroup can swap, where a number of the cgroup is
missing, and on cgroup v1 (no `memory.max`). The host and managed parts are what
the model planned for the GPU memory free at the announcement. If that changes
during the load, more or less of the model goes there.

A model whose weights find no room below the driver's limit for the GPU puts them
into managed memory. That counts against the memory of the machine and not
against the limit, so it alone is no reason to warn. What such a model needs
beside its weights still has to fit below the limit.

`event=model_need` follows `event=load_completed` for a model that announces
its need. `announced_mib` is the GPU memory the model computed before it loaded
anything, `held_mib` what the process holds once it is loaded, and
`difference_mib` the second minus the first. `held_mib` leaves out
`flexible_mib`, the state pages made ahead and the prompt cache's, whose size
follows the free memory. `host_mib` is pinned host memory, which the kernel does
not count as GPU memory, so neither number includes it. An n-gram table kept in
RAM is in none of them. `growth_mib` is session state that is mapped only as
conversations grow. `later_mib` is what a default request takes at its peak
beside the ready model, for image, video and music models, which load or
allocate on demand. A larger image or more inputs take more.
It stands for one image of the default size, for the longest song of the default
limits, and for a MiniMax H3 video of five seconds at 512x512 with the `exact`
preset. A video request has to name its duration, and a longer or larger one
needs more. The 9.2 GiB of the video decoder are not in it: the server keeps them
beside the transformer only while memory is free. For EmbeddingGemma 2 with
`--npu` it is the most that images, video and audio take on the NPU, whose
programs for them open with the first such request; 0 when the model's files
allow none of them. It is 0 for all others. `growth_mib` of speech synthesis
with `--npu` is the cache of its talker at eight long outputs at once.
`error_mib` is how far the need may be off: 1 GiB for every engine that counts
its need with the code that allocates. It is absent where the
need cannot be relied on, for example with adapters, whose memory it does not
count, and for a load that streams its experts, which makes itself fit. If the
difference is larger, the line ends with a `note`; the model serves as usual.
`managed_mib` is the part of the weights that takes managed memory, because the
device heap has no room for it. The kernel does not count it for the process:
`announced_mib` and `held_mib` leave it out, `weights_mib` includes it. The cache
of streamed experts is not in it. The line is information, however large the
difference.

A server with `--npu` holds its memory in buffers of the NPU driver. The kernel
counts them as shared memory of the process (`RssShmem`, and `Shmem` in
`/proc/meminfo`) and not as GPU memory. `npu_mib` is that part of the need;
`announced_mib` includes it, and `held_mib` then includes what the driver says it
holds for the process (in `/proc/<pid>/fdinfo`, `drm-total-memory` without
`amdxdna_accel_driver-heap-alloc`, which that total counts twice). For every other
server `npu_mib` is 0, and `held_mib` leaves out the 64 MiB that ROCm has on the
NPU. The need covers the default path: image and audio towers of the embedding
model, further speeches at once and voice registration take their memory with the
first request that uses them.

The `debug` tier adds:

- the resolved server options as `event=options` before the model opens.
  This line and the `event=listening` banner
  are separate on purpose: the banner only appears once the model has loaded and
  the listener is accepting, so a load that fails or hangs leaves
  `event=options` as the sole record of what was asked for;
- completion logs for the polls that are quiet by default, and `event=received`
  for GET requests;
- scheduler decisions: `event=admitted` with the pending queue depth and the
  per-client depth the request joined, `event=admission_refused` naming the limit
  that rejected it and the client, and `event=backpressure` once per stream
  naming which output budget refused a token (`request_buffer` or
  `total_buffer`) with the byte counts;
- cache candidate detail behind the summarised lines: `event=candidate_skip`
  gives the entry index, its token length and the first guard that failed
  (`unavailable`, `input_identity`, `stable_prefix_boundary` or
  `token_prefix`), and `event=capture_evicts` names the checkpoint a capture is
  about to overwrite. A request that finds every slot busy emits its skip
  records once, so a long wait does not repeat them on every 10ms poll.

Loader phases stay at INFO: the weight-mapping and session-preallocation work is
HIP-only code, so deeper sub-phases there need a GPU build to verify and are not
part of this tier.

Prompt text and message bodies stay unlogged at every level, and debug
lines use the same escaping and redaction as the rest of the log. Only the
opt-in [content trace](#content-trace), a separate file, records content. Client
identity is the exception: scheduler admission lines name a client by its
address ([Lifecycle and limits](#lifecycle-and-limits)), so a public `--host` or
a local reverse proxy that sets `X-Forwarded-For` writes client IP addresses
into the debug tier.

Pass `--log-progress` to `gufo serve llm` to log each prefill chunk, each
50-token decode boundary, and the final decode remainder. Each line includes the
request ID, completed and total tokens, percentage, current speed and average
speed. Speculative requests also include accepted and proposed drafts. Progress
lines are INFO-tier: `--log-level=warn` or `--log-level=error` would discard
them, so the server rejects that combination at startup instead of ignoring the
flag.

### Content trace

Some failures only show in the content itself, such as tool-call markup leaking
into `content` or a history that the template renders differently. For those,
start `gufo serve llm` with `--trace <PATH>`. The server appends one JSON
object per line to `PATH` and logs `event=trace_enabled` at WARN. A new file is
created readable and writable by its owner only; an existing file keeps its
permissions. A path that cannot be opened fails startup before the model loads.

Each request to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/messages` or `/completion` writes three records. Every record has `time`,
`event` and the `request` id shown in the `X-Request-ID` header and in the
`request=rN` log lines:

- `request`: `method`, `path` and the `body` as received.
- `generation`, written by the scheduler shared by every text model: its
  `generation` number (the `request=` value of scheduler debug and progress
  lines), `max_tokens` after clamping to the context, the effective `sampling`,
  `prompt_tokens`, `cache` (`memory`, `disk` or `miss`), `cached_tokens`, the
  miss detail the completion log also reports, `generated_tokens`, `finish`,
  `stop_token` (the ID of the token that ended the response, from runners that
  name it, such as Loom's; absent when the length, a stop string, a cancel or
  an error ended it),
  `error` when generation failed, the `prompt` decoded from its tokens with
  special tokens spelled out, and the raw `output` before reasoning and
  tool-call parsing. The parser's inputs follow: the model's `tool_dialect`,
  its `reasoning` markup (`open` and `close`), the chat's
  `initial_output_state` and `pieces`, the end offset in bytes of each piece
  the parser read. `tools/generation_parse/corpus.py` turns a trace into
  cases for `generation_parse_test`, without the prompts.
- `response`: `status`, `outcome`, whether the reply was a `stream`, and the
  `body` the client received. For a stream this is the event stream as
  written, `: ping` keepalives included, so a difference between streaming and
  non-streaming parsing shows up in the trace.

A request that fails before generation, for example with invalid JSON, has
no `generation` record. Requests refused before routing (malformed HTTP or an
oversized body) and other routes are not traced.
Malformed UTF-8 is replaced with U+FFFD. A record that cannot be written in
full, for example on a full disk, is cut from the file and the first failure is
logged as `event=trace_write_failed`; a file that cannot be cut back, such as a
pipe, stops tracing with `event=trace_disabled`. To read one request:

```sh
jq 'select(.request == "r12")' trace.jsonl
```

The file holds prompts, tool results and generated text in full: treat it
like the conversations themselves and delete it when done. It is never
rotated or truncated.

Text completion logs include stop/length/cancellation, queue and first-token
latency, prefill/decode speed, execution width, memory/disk cache hits and reused
tokens, plus accepted/proposed drafts and acceptance percentage. These metrics
are logged even when a streaming client does not request a usage chunk.
Errors include a stable error code; disconnects and stream failures are marked.
On a cache miss, `cache_miss_reason` distinguishes a missing checkpoint, changed
token prefix, changed image input, and explicit cache bypass. Common-prefix and
nearest-checkpoint token counts report token agreement even when image
identity differs; matching image-placeholder tokens do not imply matching
pixels. Prompt text is not logged. Adding tools or editing system/developer
instructions near the beginning invalidates the later state: keep those inputs
stable during an agent conversation. A disconnected SSE stream may never
deliver its terminal usage chunk; proxy counters can then show zero despite
generated tokens.
The server's cancellation log retains the actual token counts.

Routine cache replacement is quiet; failed captures, disk corruption and cache
capacity refusals produce warnings. Cache capacity is a budget, not allocated
memory.

Loading logs report elapsed time, model, context and session capacity,
speculative mode and memory. `rss_mib` is process resident memory;
`host_available_mib` is available system memory. At load completion,
`gpu_device_used_mib` is device-wide HIP usage. These overlap on unified memory
and must not be added together. A failed load adds `gpu_device_free_mib` and
`gpu_device_total_mib`, read after the partial upload is freed, and on Linux
`gtt_used_mib` and `gtt_total_mib`. On Linux the free value counts GPU memory
held by other processes, which `host_available_mib` can miss: a small free value
with plenty of host memory available means another GPU process holds the
memory. On Windows it counts only this process's allocations.
With disk caching enabled, `phase=artifact_identity` identifies full-file
SHA-256 work. Digests are cached against the open file's identity, size and
modification/change timestamps; unchanged artifacts avoid another scan.
Startup qualification measures process launch through first prefill and first
token, including work deferred until the first request.

Audio summaries include model, duration and generation/transcription timings.
Video requests log a job ID linking queue, start, throttled phase progress and
completion/failure events. Video startup validates inventory; weights load
lazily in the worker. Control characters are escaped in log lines.

## Focused checks

- `json_test`: number precision, Unicode escapes, malformed input and depth limits.
- `http_server_test`: transport framing, compatibility validation,
  sampling forwarding, request logs at the default and debug tiers, and streaming
  failures without loading a model.
- `http_replies_test`: the whole reply of every HTTP route, for each method and
  kind of server, with its log lines and trace, against a recording.
- `serve_cli_test`: executable help, argument wiring and rejected configurations,
  including that `--log-level` and `-v` change the emitted log rather than only
  parsing.
- `openai_chat_test`: chat parsing, streaming, images, tools and sampling controls.
- `deepseek41flash_openai_chat_test`: the same chat API cases with DeepSeek
  V4.1's tool dialect and chat template, built with that extension.
- `chat_request_test`: the Rust request decoder for Chat Completions, Responses
  and Messages through its C++ caller: expected requests, rejections and calls.
- `sampling_request_golden_test`: sampling options, logprobs and stop sequences of
  every text endpoint over HTTP, against a golden file.
- `embedding_request_test`: the Rust embeddings request decoder through its C++
  caller, against a frozen copy of the C++ handler it replaced.
- `speech_request_test`: the Rust speech request decoder through its C++
  caller, against a frozen copy of the C++ handler it replaced.
- `image_request_test`: the Rust image request decoder through its OpenAI and
  sdapi callers, against frozen copies of the C++ handlers it replaced.
- `http_video_replies_test`: the video routes over HTTP, against replies
  recorded from the C++ handler they replaced.
- Per-model serving tests: greedy/sampled decoding, batching, cache reuse and
  cancellation. Use the affected model's benchmark README for commands and limits.

For session-boundary changes, also run a six-turn conversation: remember a fact,
force one token-limit stop, recall the fact, update it and recall the update.
Compare greedy AR/speculative token traces and repeat each sampled mode with the
same seed. Mix EOS and token-limit stops rather than testing only fixed-length
generation. This is a session/replay check, not a capability or distribution test.

2026-09-19: six-turn greedy AR/speculative traces matched for
Flash-Next/MTP and Qwen27B Q4/Q8 with the Q4 DFlash2 draft. Speculative runs
repeated exactly at temperature 0.6, seed 7, with a 32-token turn limit.
Two simultaneous Qwen27B Q4/DFlash2 HTTP conversations also retained independent
facts through six turns, with streaming and memory-cache reuse.

## Text adapters

`GET /lora-adapters` returns the registered files in order with `id`, configured `path`, current `scale`, `task_name` and `prompt_prefix`. POST an array such as `[{"id":0,"scale":0.5}]` to the same route to replace all defaults. Omitted IDs get scale zero. An empty array clears the defaults. An invalid entry rejects the entire replacement.

Steering vectors registered with `--steering-ablation` or `--steering-addition` are entries of the same list: they take IDs in argument order across all four adapter flags, and their listing adds `"steering": "ablation"` or `"steering": "addition"`. LoRA entries have no `steering` field. A steering entry's `scale` is its coefficient `s`; see [steering](steering.md).

Chat Completions, Responses and raw completions accept the same array in the `lora` field, and their input-token routes and `/apply-template` validate it. An omitted, null or empty field inherits the defaults when Gufo admits the request, as llama-server does; an empty image `lora` list instead disables image adapters. A nonempty list replaces them for that request. Use a registered ID with scale zero to select stock. Queued requests and streams retain their selection. Anthropic Messages and its count route ignore a `lora` field and use the defaults. A replayed answer is aligned only to a live or retained frontier sampled with the same selection (#1154).

Gufo validates a selection more strictly than llama-server. Each of these returns 400, in a request and in `POST /lora-adapters`:

- an unknown ID, or more entries than registered files, which llama-server ignores;
- an ID listed twice, where llama-server keeps the last scale;
- an entry without `scale`, which llama-server reads as zero.

The host registers the factors and validates the defaults, then calls `FinalizeRegistration` with the session count before it reads the resource claim. Qwen fits DFlash verifier width at that point, accounting for the resident factors.

Each selection caches prompts apart from stock and from other selections, under its own cache compatibility identity and digest, so another selection never matches, aligns to or restores its live frontiers, checkpoints and disk records, while RAM, disk and sessions stay shared as between conversations. Recovery indexes each selection's disk checkpoints at startup, as it does stock's. A selection whose records are gone and that no session or request holds is forgotten when another one registers.

The [Qwen4 mixed LoRA configuration](../lora.md#speed-and-cache) on gfx1151 and single-device `qwen4exp` steering registrations (`--steering-ablation` or `--steering-addition`, without output hooks, #2458) can share a target pass across ready text-only requests at different scales, including stock at scale zero (#2109). This requires one registration and the provider's `mixed_decode` opt-in. The scheduler counts compatible peers during preparation and takes ready rows together during ordinary and yielded rounds. It waits for a prefilling peer only when the selections match exactly. Prefill, shared-prefix waits and cache restores keep exact identities.

For mixed LoRA, the target packs each verification chain in order and applies updates only to contiguous rows of the same installed plan. For mixed steering on `qwen4exp`, the fused hyper-connection combines (`HcMixQ8Fused` and `HcCombine`) use dedicated per-row steering kernels (`steer_scales`, zero for stock rows), so stock rows run unsteered and steered rows keep their solo fused arithmetic across AR, MTP and DFlash2 without falling back to standalone steering passes; single-selection batches (including stock-only) keep their separate kernels and routes unchanged. Because steering never adapts the output head, mixed steering batches retain screened-head decoding while checking both `s_.mixed` and bounds for nonfinite values. MTP uses separate timing feedback for mixed passes. A loaded vision sidecar allows mixed text batches. Requests with images, including after a cache hit, never share a batch with another selection; they share one with text only while every decoding request runs the same selection. The executor checks each session's image layout before accepting a mixed batch. Other configurations, including mixed LoRA on Q8 targets/DFlash2/YaRN, custom stages, multiple adapters, LoRA combined with steering, and steering on non-`qwen4exp` engines, still require equal selections. Per-request `timings.predicted_per_second` counts the shared pass for each participant and excludes waits between passes. Measure concurrent throughput over common wall time.

For a reproducible CPU fixture, build `text_lora_test` with the `cpu-test` preset and run `text_lora_test adapter.gguf`. It emits dense, expert-stack and embedding pairs for the test architecture `fixture` using seed 1323.
