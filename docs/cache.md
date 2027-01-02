# Cache

Gufo keeps the work it did for one request so that the next request in the
same conversation only pays for what's new. This page explains what is reused,
what breaks reuse, and how to size the cache in RAM and on disk.

## Why it matters

A coding agent resends the whole conversation on every turn and adds a few
hundred tokens at the end. Without reuse, each turn processes everything
again. As of October 2026, on Strix Halo, the second turn of a long
conversation took:

| Model | Prompt | From scratch | Reused |
| --- | ---: | ---: | ---: |
| Qwen3.8 27B | 101,545 tokens | 280.4 s | 2.4 s |
| Qwen3.8 Flash-Next | 203,047 tokens | 184.4 s | 0.7 s |

![The second request restores the shared prefix and prefills only its new turn.](figures/cache-reuse.svg)

*Figure 1. A repeated prefix is restored, not recomputed.*

## How reuse works

Processing a prompt, **prefill**, leaves the model in a state that depends on
every token so far. Gufo keeps that state at **checkpoints**: positions in a
conversation it can resume from. A new request resumes from the longest
checkpoint whose tokens are an exact prefix of its prompt, then prefills only
the rest.

Exact means exact. Hybrid models such as Qwen3.8 carry recurrent state that
can't be cut back to an earlier token, so a checkpoint helps only if the new
prompt contains all of its tokens unchanged. If you edit a message in the
middle of a conversation, Gufo resumes from the last checkpoint before the
edit, which may be the start.

The cheapest case is continuing the previous turn: the session that answered
it still holds its state, including the tokens it generated, so nothing needs
restoring. Gufo also keeps checkpoints at other positions, such as the end of
a shared system prompt, so different conversations that start the same way
share that work.

When several requests that share a long prefix arrive together, such as
subagents with one system prompt, the later ones wait for the first to
process the shared part and then reuse it, instead of all computing it at
once.

## What breaks reuse

Anything that changes earlier tokens of the prompt:

- adding, removing or reordering **tools**;
- a **system prompt** that changes, for example because it holds the time or
  the working directory;
- a different **response schema**;
- changing, removing or moving an earlier **image** (appending one is fine);
- a different **reasoning effort**, which is part of the prompt.

Sampling settings, `max_tokens`, `stop` and streaming don't affect reuse.

Clients usually drop the model's reasoning when they send the conversation
back. Gufo expects this and keeps a checkpoint before each answer, so the next
turn still reuses everything up to it.

## RAM

A conversation's state lives in up to three places. The session that answered
the last turn holds it in GPU memory, and the next turn continues there
without restoring anything. Checkpoints are captured into host RAM, which a
restart clears, and with `--cache-disk` they're also written to disk while the
server is idle. A request that doesn't continue a session restores the longest
matching checkpoint from RAM or disk into a free session.

![A conversation's state lives in a GPU session, is captured into RAM checkpoints and written to disk when idle, and is restored from either tier into a session.](figures/cache-tiers.svg)

*Figure 2. State moves down from the GPU to RAM and disk, and is restored from whichever tier holds it.*

The cache lives in host RAM. By default it takes half of the RAM available
when the model loads, up to 32 GiB, and always leaves 4 GiB for the system.

```sh
gufo serve llm --model "$MODEL" --cache-ram-bytes 17179869184   # 16 GiB
```

`--cache-ram-bytes` takes a byte count; `0` means automatic and `off` turns the
RAM cache off. When the cache is full, Gufo drops the checkpoints it ranks as
least useful first. More RAM keeps more conversations warm; the startup log
reports the budget it settled on.

To let the cache use all free RAM except what you keep for the system, set
`--cache-ram-reserve-bytes`:

```sh
gufo serve llm --model "$MODEL" --cache-ram-reserve-bytes 8589934592   # leave 8 GiB
```

With a reserve set, the automatic budget is the RAM available at load minus
the reserve, without the 32 GiB cap. When other processes later push available
RAM below the reserve, the cache gives memory back until it recovers.

Every prompt may keep checkpoints, and on some models each one holds a large
fixed state however short the prompt is: about 120 MB on Qwen3.8 Flash-Next.
When many unrelated short requests share a server with long conversations,
their checkpoints can push the conversations' out. `--cache-min-tokens` stops
shorter prompts from keeping any:

```sh
gufo serve llm --model "$MODEL" --cache-min-tokens 4096
```

A prompt below the limit still reuses existing checkpoints, and its session
still continues it on the next turn while nothing else takes that session. It
leaves no checkpoint in RAM or on disk, so short requests that share a system
prompt prefill it each time unless a longer prompt kept it. The default, `0`,
sets no limit. To make the same choice for single requests, use
[`cache_capture`](#per-request-controls), which also drops the live state.

In a container with a memory limit, the cache is budgeted against the room
under the limit, and session state against the GPU memory it uses, unless
the kernel charges GPU memory to the container.

A checkpoint that can't fit in the RAM budget is kept on disk only, or not at
all without `--cache-disk`. Size an explicit `--cache-ram-bytes` to at least
the model's state per token times your longest conversation, plus about 10%:
[Qwen3.8 Flash-Next](models/qwen3.8-flash-next.md#long-context) with MTP
needs about 7 GiB for 262,144 tokens before that headroom. When an explicit
budget can't hold the whole context (`--context`, or the model's native
context), the server warns at startup with `event=ram_budget_below_context`
and the `covered_tokens` it can hold.

## Disk

`--cache-disk DIR` adds a second tier that survives restarts and holds
checkpoints that no longer fit in RAM. It's off by default.

```sh
gufo serve llm --model "$MODEL" \
  --cache-disk /var/cache/gufo/qwen --cache-disk-bytes 68719476736   # 64 GiB
```

- `--cache-disk-bytes` caps the directory, 8 GiB by default. Under pressure,
  superseded history leaves before conversation frontiers; access recency
  includes each checkpoint's descendants.
- `--cache-disk-max-age` removes checkpoints that haven't been stored or
  restored for that long, at startup and while the server is idle. It takes a
  whole number followed by `s`, `m`, `h` or `d`, such as `24h`; by default
  checkpoints stay until the space is needed. Checkpoints in RAM don't expire.
- One server owns a directory; a second server pointed at it fails at startup.
  Give each server its own.
- Finished requests retain their exact executed frontier when the budgets
  allow it, including generated tokens. The disk tier writes that frontier
  during idle work so it can survive RAM eviction and restarts.
- Two recent covered turn ends stay eligible as edit fallbacks. Full budgets
  or a full write queue can still leave you with an earlier checkpoint.

As of October 2026, restoring a 24,866-token prompt from disk after a restart
took 1.8 s, against about 50 s from scratch.

## Per-request controls

| Field | Effect |
| --- | --- |
| `cache_prompt: false` | Don't reuse a checkpoint for this request. Its result can still be kept. |
| `cache_persist: false` | Keep this request's checkpoints in RAM only, never on disk. |
| `cache_capture: false` | Reuse matching checkpoints, but keep nothing new from this request in RAM or on disk. When memory is short, it can use up another conversation's in-memory state. |

All three work on `/v1/chat/completions`, `/v1/responses`, `/v1/completions` and
`/completion`.

## Checking reuse

Each response reports how much was reused: `timings.cache_n` tokens came from
the cache and `timings.prompt_n` were processed. In Prometheus,
`llamacpp:prompt_tokens_cached_total` adds them up.

Chat Completions responses also carry `usage.gufo`:

- `cache_hit`, and on a miss `cache_miss_reason`: `no_checkpoint`,
  `no_compatible_boundary` or `disabled`;
- `cache_common_prefix_tokens`, the longest prefix any stored prompt shares,
  and `cache_checkpoint_tokens`, the deepest checkpoint that could be restored;
- `cache_disk_hit` when the prefix came from disk, with `cache_restore_bytes`
  and `cache_restore_ms`;
- `shared_prefix_wait_ms`, the time spent waiting for a concurrent request
  that was prefilling the same prefix.

Read them across turns:

- `cache_n` grows each turn while `prompt_n` stays small: healthy reuse.
- `cache_n` stays at the same value while `prompt_n` grows: the checkpoint
  stopped advancing, often because the client rewrites earlier messages.
- A large `cache_common_prefix_tokens` on a miss: a long prefix matched but
  couldn't be resumed, after an edit in the middle of the history or an
  evicted checkpoint.

The request log has `cache=memory`, `disk` or `miss` with `cached_tokens`, and on
a miss `cache_miss_reason`, `common_prefix_tokens` and
`nearest_checkpoint_tokens`.

## Watching the cache

**Experimental:** these routes, their fields and their events may change
between releases.

Start the server with `--cache-events` to let a tool outside Gufo, such as a
router or a heat map, follow what the cache holds. Two routes appear:

- `GET /cache` lists every retained checkpoint, one entry per tier: `id`,
  `parent_id` (the nearest ancestor retained when it was stored, or `null`),
  `depth_tokens`, `tier` (`ram` or `disk`), `bytes`, `purpose`, `partition`
  (the model and adapter selection) and `last_used_at` (Unix seconds). Its
  `sequence` is the last event the listing includes.
- `GET /cache/events` streams server-sent events after a sequence, given as
  `Last-Event-ID` or `?after=`: `CheckpointStored`, `CheckpointRemoved` (with
  a `reason`) and `CacheCleared`. Each event's `id` is its sequence.

```sh
curl -s localhost:8080/cache | jq '.sequence, .entries[0]'
curl -N "localhost:8080/cache/events?after=$(curl -s localhost:8080/cache | jq .sequence)"
```

Keep a copy of the listing and apply each event to it. An `id` names the
checkpoint's content, so the same checkpoint has the same `id` in RAM and on
disk and, while the disk directory keeps its `cache-events.key`, across
restarts. Two rules keep the parents of your copy equal to the listing's:

- When a checkpoint leaves every tier, its children's parent becomes its own
  parent.
- When `CheckpointStored` names checkpoints in `child_ids`, their parent
  becomes the stored one. This happens when a checkpoint returns soon after it
  left, for example when it moves from RAM to disk.

A shorter prefix first stored after a longer checkpoint does not become that
one's parent until the longer one has left every tier and is stored again, or
the server restarts.
After a restart, a checkpoint on disk that added an image may name an ancestor
from before its earlier images, or `null`.

On `lagged` (the server no longer holds the events you missed) or
`CacheCleared`, drop your copy and list again; the stream goes on, so skip its
events whose `id` is at or below the new listing's `sequence`. The stream
starts with a `hello` event; a different `instance` there means the server
restarted.

Neither route shows tokens or prompt text, and ids are keyed hashes, so a
client that only reads these routes can't tell whether a prompt it guesses
is cached. A client that can also send requests can still learn that, as it
can from the usage counts and timing of its own requests.

Each stream holds one connection. Up to four run at once, and always fewer
than `--max-connections`, so other requests keep a connection; another stream
gets 503 `cache_events_busy`. With `--max-connections 1` no stream runs, only
`GET /cache`. A client that stops reading loses its stream once the socket
buffers have been full for 120 seconds, which can take thousands of events;
reconnect with `Last-Event-ID`.

> **Warning:** Gufo has no authentication. The listing still shows how many
> conversations the server keeps and how long they are, so don't expose it
> beyond the clients you trust.
