# Health, limits and metrics

Watch a running server, keep it within bounds and restart it when the GPU
fails: health and readiness, load progress, request limits, Prometheus
metrics and status routes.

## Health and readiness

| Route | Answers |
| --- | --- |
| `GET /health` (also `/`, `/v1/health`, `/healthz`) | 200 while the process is alive |
| `GET /ready` (also `/v1/ready`, `/readyz`) | 200 once the model can serve, with `status` and the model |

Servers that run jobs, `gufo serve video` and the [media servers](media.md#media-jobs), add the
number of queued and running jobs to both answers:

```json
{"status": "ready", "model": "minimax-h3", "jobs_queued": 0, "jobs_running": 1}
```

A job keeps running after its `POST` has answered, so no request is open
while it works. A proxy that stops idle servers should keep one whose counts
aren't zero.

Neither does GPU work, and `/health` answers even when every connection is
busy. While `gufo serve llm` loads, every route answers 503 with
`Retry-After: 1` and the load stage:

```json
{"error": {"message": "Loading model", "type": "unavailable_error", "code": "loading"},
 "progress": 0.05, "message": "Loading weights"}
```

The stages are `Opening model` (0), `Loading weights` (0.05) and `Preparing
sessions and cache` (0.9), which includes reading the disk cache. `progress`
marks the stage, not the share of time left. A refused connection means the
process isn't running.

## GPU failures

When the GPU driver resets, the process can't recover:

- the failing request returns 503 `device_lost`, or the same code in its
  stream's error event (`response.failed` in Responses);
- `/health`, `/ready`, every text route and image generation return 503
  `device_lost`;
- Gufo logs `event=device_lost`, shuts down and exits with status 75.

If the HTTP server itself fails, Gufo logs `event=server_failed`, unloads the
model and exits with status 1.

Run it under a supervisor that restarts on failure, such as systemd's
`Restart=on-failure` or a container restart policy: a restart is the only
recovery.

A GPU that hangs fails nothing, so the server keeps answering `/health` while
generation has stopped. `--stall-timeout-ms MS` treats a scheduler that makes
no progress for `MS` milliseconds as a lost device. It's off by default; the
value must be at least 60000, because deep cache work can pause progress for
tens of seconds. A long prompt counts as progress while the model works
through it, except with [Loom packages](../models/loom.md) and
[DeepSeek V4.1 Flash on two machines](../two-machines/README.md). For those,
set `MS` above the time your longest prompt takes.

## Request limits

| Option | Bounds |
| --- | --- |
| `--max-request-bytes` | A request body; larger ones return 413 `payload_too_large` |
| `--max-pending` | Text requests waiting for a session; more return 429 |
| `--max-pending-per-client` | Waiting text requests per client address |
| `--sessions` | Text requests that compute at once |

The client is the connection's address. When the connection comes from
loopback, Gufo trusts it as a reverse proxy and uses the rightmost
non-loopback address in `X-Forwarded-For`. llama-swap and Caddy append that
header correctly; TCP tunnels (`ssh -L`, socat, `kubectl port-forward`) pass a
client's own header through, which lets it pick any address.

A streamed text response sends its headers when the prompt starts, or after
five seconds in the queue, then heartbeats while it waits, so proxies don't
time out during long prefills. A client that disconnects cancels its request.

## Prometheus metrics

`GET /metrics` serves the Prometheus text format. A text server exports
llama-server's `llamacpp:*` families plus Gufo's:

| Family | Meaning |
| --- | --- |
| `llamacpp:prompt_tokens_total`, `llamacpp:tokens_predicted_total` | Tokens prefilled (cache hits excluded) and generated |
| `llamacpp:prompt_tokens_cached_total` | Prompt tokens restored from the cache |
| `llamacpp:requests_processing`, `llamacpp:requests_deferred` | Requests running and waiting for a session |
| `llamacpp:spec_decode_num_draft_tokens_total`, `..._num_accepted_tokens_total` | Draft tokens proposed and accepted |
| `gufo_request_queue_seconds` | Wait for a session, including cache preparation |
| `gufo_time_to_first_token_seconds` | Time to the first generated token |
| `gufo_decode_submission_rows` | Rows in each decode call; `_sum` / `_count` is the mean batch |
| `gufo_slot_*{slot}` | Tokens, prefill and decode seconds and draft tokens per session |
| `gufo_device_lost_total` | Confirmed GPU losses |

Each session's decode speed is
`rate(gufo_slot_generated_tokens_total[1m]) / rate(gufo_slot_decode_seconds_total[1m])`,
and its draft acceptance the same ratio of `gufo_slot_draft_accepted_tokens_total`
to `gufo_slot_draft_tokens_total`.

Embedding, ASR, TTS and rerank servers export `gufo_embedding_*`, `gufo_asr_*`,
`gufo_tts_*` and `gufo_rerank_*` instead: requests by outcome, latency, queue
wait, requests in flight and the work done (tokens, audio seconds, characters,
documents). Other servers
answer `/metrics` with 404. See the [GPUStack Grafana
setup](../../examples/gpustack/README.md) for dashboards.

## Status routes

| Route | Shows |
| --- | --- |
| `GET /slots` | Each session: the running request's prompt, cached and processed tokens, generated tokens, timings and draft acceptance |
| `GET /props` | The model, build, session count, context and default sampling, in llama-server's shape |
| `POST /apply-template` | The prompt a Chat Completions body renders to |
| `GET /cache`, `GET /cache/events` | With `--cache-events`, the retained checkpoints and their changes ([experimental](../cache.md#watching-the-cache)) |

A long request whose draft acceptance in `/slots` stays far above the model's
usual rate is often repeating itself.

Every response carries an `X-Request-ID` matching its `request=rN` lines in
the log; [troubleshooting](../troubleshooting.md#logs) explains the log.
Generation `timings`, `Server-Timing` and `usage.gufo` give per-request
measurements.
