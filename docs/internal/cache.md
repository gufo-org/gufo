# Cache reference

How the cross-request cache works inside: components, checkpoints, retention,
budgets, the disk tier, invariants and log lines. The user-facing summary is
[cache](../cache.md).

## What "KV cache" means here

Two different things share the name. Keeping them apart avoids most of the
confusion.

**Within one request.** The standard transformer mechanism. Prefill computes
key and value tensors for every prompt token once; decode then appends one K/V
pair per generated token and attends over the stored set. Without it, each new
token would re-run attention across the whole sequence. This is intrinsic to
inference and is not configurable.

**Across requests.** Keeping that state alive after a response finishes, so
the next turn of the same conversation does not recompute the prefix it shares
with the previous one. This is what the rest of this document is about: the
component cache, and its optional on-disk tier behind `--cache-disk`.

The second is where the important subtlety lives. What Gufo retains is **not**
only K/V tensors. Each model's adapter describes its state as components:
append rows that are final once written, which checkpoints share, and private
state such as recurrent or sliding-window state, which each checkpoint copies.
The cache moves those bytes without interpreting them.

That choice buys one retention, admission, eviction and persistence mechanism
that is correct for every model, including hybrid-recurrent ones. It costs the
ability to trim a checkpoint: private state exists only at its exact boundary,
so a checkpoint is reused only when its tokens are an exact prefix of the new
prompt.

Every text model serves through the component cache of the
[cache redesign](design/cache-redesign/RFC.md). Its backing
and disk options are described under [component-cache budgets](#component-cache-budgets).
Qwen27B retains target KV, convolution and recurrent state, image identity,
sampled frontier and pending output tokens. DFlash2 adds private ring KV with
its own injected frontier, pending target features and draft controller state.
Borrowed target KV rows are preserved before mutation or rollback; private
frontiers are captured into committed host backing. Disk transfers use fixed
8 MiB staging regardless of checkpoint size: writes move one 1 MiB piece at a
time, restores read eight pieces in parallel.

DeepSeek shares its compressed attention and indexer rows, which are final once
emitted, one row per `ratio` tokens. Each layer's sliding window and compressor
frontiers are private, as are logits and the DSpark windows, so a checkpoint
carries a fixed private cost whatever its depth. Rows are copied at capture
rather than borrowed, because compressed caches grow by reallocation.

## Why it exists

Prefill cost scales with prompt length. Decode cost scales with tokens
generated. Agent conversations have a large prompt and a small output, and
turn *N*'s prompt is nearly all of turn *N−1*'s prompt. Without cross-request
reuse, every turn pays for the whole conversation again and total cost grows
quadratically with conversation length.

What reuse is worth, same conversation, second turn against a cold start
**(measured)**:

| Model | Prompt | Cold | Reused |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B | 101,545 | 280.4 s | 2.4 s |
| Qwen3.8-Flash-Next | 203,047 | 184.4 s | 0.7 s |

A recorded 28-turn `pi` coding session reused 95.9% of its prompt tokens. The
same session replayed with reuse broken reprocessed 9.3x the tokens and took
2.5x the wall time, at only 15k tokens **(measured)**.

## The shape of the system

```mermaid
flowchart LR
  REQ[Request] --> MEM{In-memory cache}
  MEM -->|exact prefix hit| USE[Reuse live state<br/>or restore a snapshot]
  MEM -->|miss| DISK{Disk store<br/>optional}
  DISK -->|hit| USE
  DISK -->|miss| COLD[No reuse]
  USE --> SUF[Prefill only the new suffix]
  COLD --> ALL[Prefill the whole prompt]
```

The in-memory tier is always on. The disk tier is opt-in, adds restart safety,
and can additionally *learn* boundaries between conversations that merely share
a prefix.

## Finding reuse

A request arrives with a token sequence. The cache looks for the longest
retained prefix of it, in two different forms.

```mermaid
flowchart TD
  A[New prompt] --> B{Is a live frontier<br/>a prefix of it?}
  B -->|yes| C[Reuse that session in place<br/>no restore, no copy]
  B -->|no| D{Is a retained snapshot<br/>a prefix of it?}
  D -->|yes| E[Restore the snapshot<br/>into a free session]
  D -->|no| F[Miss<br/>report reason and common prefix]
  C --> G[Prefill the suffix only]
  E --> G
  F --> H[Prefill everything]
```

A **live frontier** is where a session's state actually ended up after its last
request, including the tokens it generated. It is preferred even when a
snapshot matches the same length, because the state is already sitting there:
no restore and no device copy. This is why continuing the previous turn of a
conversation is nearly free, and why reuse can cover generated tokens and not
just prompt tokens. A request that continues no live frontier takes the least
recently used idle session (Flash-Next prefers one without a frontier), so
it does not replace the frontier of a conversation that has just replied.

Indexing the frontier is optional. When its index record cannot be allocated,
for example because the cache's metadata has filled its byte budget, the
cache reclaims retained records and retries until the record fits or nothing
is left to reclaim. If it still does not fit, the reply completes anyway: the
session stays unindexed, the server logs `event=live_frontier_refused`, and
the next turn restores from a retained checkpoint, if any, or prefills.

A client replays the previous answer as text, and the next prompt can tokenize
it differently from the sampled tokens (#1154). At admission, after earlier
requests have committed their frontiers, a text-only prompt whose text repeats
a frontier is rewritten to that frontier's tokens. Text-only means no prompt
context, or one whose runner declares it independent of the tokenization, as
Inkling 2 does for prompts without images. An unchanged retry of such a
prompt is rewritten to the same tokens when a checkpoint retains them, so an
identical request samples identical output. A prompt whose own tokens already
begin a frontier is never rewritten. Whitespace that the reply had and the
prompt lacks still repeats it where the template or the response parser trimmed
it: at the start and end of a reply and before the token that closes its
reasoning. A TP=2 pair rewrites no prompt. Only frontiers that ran the prompt's text
adapter selection count, live, retained or on disk: another selection's
frontier neither rewrites the prompt nor keeps its tokens.
An adapted prompt with image positions is never rewritten: its selection's input identity covers the whole prompt, so only a context independent of the tokenization can follow a rewrite.

A **snapshot** is an immutable retained checkpoint. Reusing one means restoring
it into a session, which costs a copy.

Both require an **exact prefix match**. The cache still computes the longest
common prefix on a miss and reports it, which is why a miss can say "we agreed
on 7,094 of your 7,103 tokens" and still re-prefill everything: it had no
checkpoint at that position to resume from.

### Worked example

A conversation with a 5,000-token system prompt, thinking off, client replaying
the assistant turn verbatim:

| Turn | Prompt | Reused | Prefilled | Why |
| --- | ---: | ---: | ---: | --- |
| 1 | 5,020 | 0 | 5,020 | nothing retained yet |
| 2 | 5,320 | 5,020 | 300 | live frontier from turn 1 |
| 3 | 5,620 | 5,320 | 300 | live frontier from turn 2 |

Now change one thing: edit the *last user message* of turn 3 and resend. The
first 5,320 tokens are byte-identical. The longest usable retained checkpoint
wins, which can be the previous turn's frontier. If the longest usable
checkpoint is instead the intermediate position at 4,096 tokens, that prefix
can be restored and only the suffix is prefilled. If earlier checkpoints have
been evicted or refused by the byte budget,
and all remaining checkpoints fall after the edit, reuse is impossible:

| Turn | Prompt | Reused | Prefilled | Common prefix |
| --- | ---: | ---: | ---: | ---: |
| 3', intermediate checkpoint retained | 5,620 | 4,096 | 1,524 | 5,599 |
| 3', no usable earlier checkpoint | 5,620 | 0 | 5,620 | 5,599 |

That gap between "common prefix" and "reused" is the signature of the
exact-prefix limitation.

## Concurrent requests sharing a prefix

Checkpoints help a request only once they exist. When several requests that
share a prefix arrive together, such as subagents started from one system
prompt or a retry sent before the first attempt returns, none of them finds a
checkpoint, and each would prefill the shared tokens again. Prefill runs one
request at a time, so the copies cost the sum of all prefills, and all
requests finish together at the end.

Instead, a cold request that shares a long prefix with a request already
prefilling it waits for that one:

```mermaid
sequenceDiagram
  participant L as Leader (resident)
  participant S as Scheduler
  participant F as Follower (arrives later)
  F->>S: arrives, shares N tokens with L
  S->>L: publish a checkpoint at N
  Note over F: parked, holds no session
  L->>L: prefill to N, capture
  S->>F: admit
  F->>F: restore N, prefill its own tail
```

1. On admission, the scheduler compares the new prompt with every resident
   request still prefilling and takes the longest exact token prefix with
   matching input identity.
2. It waits only when the shared prefix is at least 512 tokens longer than
   what the request could already restore, the resident request has not yet
   prefilled past that point, and the runner supports snapshots. A
   conversation continuing from its own retained turn therefore never waits
   for a newcomer that shares only its system prompt.
3. The resident request stops its prefill at the shared position and
   publishes a RAM checkpoint there, as for intermediate checkpoints. A
   checkpoint it already plans within 64 tokens is used instead. Identical
   prompts share up to the leader's last prompt token or its stable boundary.
4. The waiting request holds no session. Once the checkpoint is retained, or
   the leader passes the position, finishes or is cancelled, it is admitted
   ahead of newer requests and acquires its cache as usual.

Because requests are waiting for it, that checkpoint is retained with the
priority of a conversation's stable boundary: on a full cache it replaces the
least recently used checkpoint rather than being refused as an optional copy.
Waiting is still advisory, like admission: if the checkpoint does not fit at
all or the leader is cancelled, the request prefills by itself. A request
waits at most once, and at most `--sessions - 1` requests wait at a time. With
`--sessions 1` nothing waits, because a second request is never admitted
while the first prefills.

Measured on Flash-Next with `--sessions 4` and a 3.8k-token shared system
prompt, four concurrent requests took 13.4 s with each prefilling 3.9k tokens.
Prefilling the shared prefix once and restoring it took 4.6 s, each request
then prefilling 115 tokens **(measured)**. With a 242-token shared prefix the
gain was about 1 s of 9 s, which is why short prefixes do not wait.

## What gets retained

The unit of retention is a **checkpoint**, not a conversation. A single request
can retain up to four intermediate checkpoints in addition to its branching
fallback and complete prompt. Prefill stops at those positions and captures the
whole model state before advancing. Positions lie on a 2,048-token grid spread
across the prompt; the final grid point is within 2,048 tokens of its end.
A RAM budget that holds fewer than 48 checkpoints' private state keeps fewer
grid points, one per twelve: from two on, spread up to the deepest one if the
budget can hold it, otherwise the shallowest.
Warm continuations skip grid positions less than 2,048 tokens beyond the reused
frontier, and every request skips grid positions within 128 tokens of its end:
such a point would split the final prefill pass for a checkpoint next to the
complete prompt. Capture runs asynchronously while that session is frozen, so other
requests can continue; a single execution slot skips the extra worker. A
request whose first token is already published decodes as soon as its capture
finishes, before the next bounded prefill chunk of a peer.
Coincident RAM and disk boundaries share one copy. Admission
remains subject to the existing byte budget, and intermediate copies preserve
the original branching fallback. These intermediate checkpoints live in RAM;
the disk tier continues to retain prompt and learned shared-prefix boundaries.

### Learned divergence points

Grid checkpoints sit at fixed positions, not where conversations actually
diverge. Agents start many conversations with the same system prompt and tool
definitions, then a different task:

```text
Conversation 1:  [ shared 4,500 tokens ][ task A, 10,000 tokens ]
grid checkpoints:       ^2,048    ^6,144    ^10,240    ^14,336
```

Only the 2,048 checkpoint lies inside the shared part, so a second
conversation would restore 2,048 tokens and prefill the other 2,450 shared
tokens again. The longer the tasks, the further the grid spreads.

The point that matters, token 4,500, is unknown until a second prompt shows
where the two differ. When a request arrives, the cache compares it with the
tokens of every retained checkpoint and live frontier of the same input
identity. If the longest common prefix adds at least 512 tokens to what the
request can already restore, the request stops its prefill there and retains
an extra checkpoint. Other conversations depend on it, so it is retained like a
stable boundary, not as an optional copy, and the branch-point rule below keeps
it while it is shared. From the third conversation on, every new one restores
the whole shared prefix and prefills only its own task. A divergence within
the request's last 64 tokens, such as an edited final message, is covered by
its own stable checkpoint and takes no extra copy. The same position from the same prefix family is captured
once; records whose images differ from the prompt are not used to find it.

A chat template can name the most common such point before a second prompt
shows it. Qwen templates report where the leading system turns end, tool
definitions included (`TextPreparedPrompt::shared_prefix_tokens`). The first
conversation offers that position to the capture plan as a branch point,
beside the learned and grid candidates, so the same 512-token rule, RAM budget,
read-only requests (`cache_capture: false`) and a disabled cache decide whether
it is kept. The second conversation then already restores the whole system
message. Unlike a learned point, it may lie within the prompt's last 64
tokens: a short question that follows it differs in every new conversation.
Without disk, this needs no configuration.

Execution and retention have separate limits. `--sessions N` allocates N
mutable execution states and controls active request concurrency. A separate
pool holds **128 immutable checkpoint records**, regardless of session count.
These records allocate no extra execution states: with `--sessions 1`, several
inactive conversations can still be remembered.

This is a checkpoint limit, not a guaranteed conversation count. One history
can occupy several records, and the byte budget may bind before all 128 are
used. The server identifies related checkpoints by exact token prefixes and
matching input identities, not a client-supplied conversation ID.

When space is needed, RAM retention prefers removing:

1. A full-prompt retry copy with a stable fallback still retained, unless a
   request restored that exact prompt, from RAM or disk, within the last
   RAM-budget turnover.
2. An intermediate copy with a related stable continuation retained.
3. An older stable boundary covered by a newer one. A checkpoint that two
   retained conversations extend and then diverge after is the prefix they
   share, not an older turn, and never counts as covered.
4. Remaining checkpoints, oldest-used first within each priority.

Under byte pressure, a short checkpoint whose fixed state costs more than
eight times its rows is cheap to prefill again and leaves before idle deep
conversations, but only once a sixteenth of the RAM budget was admitted after
its conversation's last use. Until then it competes by recency with other
short checkpoints and with deep conversations that no turn has continued from
the cache, so the next unrelated request evicts a stale conversation instead
of the newest one, and that conversation's follow-up still reuses its
checkpoint. A deep conversation that a turn has continued from the cache
always outlives it: it keeps at least the recency of the newest such short
checkpoint, because its next turn would otherwise prefill its whole history
again. Several such conversations still leave least recently used first. A
restore alone does not count, such as of a shared system prompt that another
conversation starts from.

`--cache-min-tokens N` keeps prompts shorter than `N` tokens out of this
competition: they capture no prompt, grid, branch or generated-frontier
checkpoint in either tier, plan no prefill split for one, and share none with
concurrent requests. Lookup, restore and the session's live frontier are
unchanged, unlike `cache_capture: false`. The limit applies to the prompt, not
to the checkpoint's position, so a longer prompt keeps its early boundaries.

Under entry pressure, an edited branch can first replace its incompatible
tail, preserving earlier shared checkpoints. Optional history/retry copies
are skipped rather than removing another prefix family's last useful copy.
Retry copies cannot displace earlier history or stable boundaries either.
An unchanged retry then restores the stable boundary and prefills only the
assistant opening, such as `<|im_start|>assistant\n<think>\n`, again. If
the prompt ends with a text-only user turn after a tool result or another user
turn, Qwen templates place the stable boundary before that turn, so the retry
prefills it too. The server logs `event=retention action=1` (refused) or
`event=capture_refused` (with its `reason`), each with that prompt's length
in `tokens`.
A new stable boundary can replace its own older boundary when that avoids
removing another family's last copy. Sources are rechecked before replacement
because another request may have changed the record.

The original resume point stays protected during intermediate/retry admission.
Earlier checkpoints remain best-effort: under pressure, edits and rewind may
need more prefill. Rotation beyond the actual memory or record capacity can
still lose reuse; this is not unlimited retention.

The actual selected limits are reported at startup:

```text
schema=component-cache-v1 event=configured sessions=1 snapshot_entries=128 capacity_bytes=8589934592 automatic_bytes=8589934592 max_bytes=13958643712
```

## Invariants

These constraints are why several design choices are not preferences. Change
them deliberately or not at all.

**A checkpoint must contain the state at its exact token boundary.** Most
runners stop prefill at that boundary before capturing it. Flash-Next can
capture a text prompt's stable boundary within the final prefill pass: its
recurrent kernels retain the boundary state, convolution and PLE retain their
history, and a one-row head computes the boundary logits. Attention queries
on either side keep the grouping of separate passes. The final batch can
include up to 128 tokens beyond the normal 2,048-token chunk, so a prompt that
ends just past a chunk needs no separate tail pass; the stable boundary must be
within eleven tokens of that batch's end (an eight-token assistant suffix plus
the up to three tokens a four-token-aligned boundary falls back).
The cache reserves the full payload before enabling this capture. Disk,
image, intermediate and learned-prefix checkpoints still stop prefill at
their boundary.

**A checkpoint never splits an indivisible input.** A model whose prompt
context declares spans through `TextPromptContext::PrefillStop`, such as image
rows that must share one forward, never has a prefill step, planned checkpoint,
stable snapshot or shared-prefix boundary end inside one, and never restores a
checkpoint inside one. Such a position moves to the span's first row, and a step
that starts at a span takes it whole even beyond its token budget. Contexts that
declare no spans change no position.

**A checkpoint may hold less than a cold request would.** Each prefill step's
prompt ends at its own frontier, and `TextRunnerState::prefill_prompt_end()`
gives the whole prompt's end. A model that runs some work only near that end
can skip it in steps ending at earlier cache boundaries, so their checkpoints
lack those rows. Its `TextModelRunner::CanContinue` then refuses prompts that
would need them, and the cache serves those from a shallower boundary. By
default every state continues every prompt.

**The reused frontier must be frozen before prefill.** Prefill mutates the
leased state in place, so a frontier another request might branch from has to
be captured first.

Flash-Next copies its mutable recurrent, convolution and PLE state into
private device storage at capture; the small indexer-ring, draft-residual and
kept-row regions go directly into the host payload. Committed K/V and pooled
rows are not copied: where session state is demand-mapped, the checkpoint
keeps the session's own pages ([shared pages](state-memory.md#shared-pages)).
The session goes on appending to them, a rewind copies only the pages it
rewrites, and a session given to another conversation leaves the pages with
the checkpoint. A RAM restore maps every page the checkpoint fills into the
target session and loads only the rest: the page it ends in, tails and
private state. Elsewhere (no demand mapping, or a GPU heap smaller than host
memory) Flash-Next borrows those rows from the live session as Qwen3.8-27B
does: a same-session rewind allocates backing blocks for only the rows it
would overwrite and copies them once for checkpoints sharing those rows.
A disk write copies shared pages to its staging memory on the device's copy
engine, outside every stream.

A model with a sliding attention window declares that attention as a
window-rows component (`ComponentKind::kWindowRows` with `window_rows`) instead
of private state. A checkpoint at row n keeps only the chunks from the one
containing row n - `window_rows` to n and shares them with neighbouring
checkpoints. Restore loads just those chunks, and the disk manifest records the
window size (format version 3, written only when a window component is
present; version 2 manifests remain readable). Retention counts the window as
a fixed cost per checkpoint, like private state, and frees a chunk once no
checkpoint's window reaches it.

A request with a text adapter selection caches under its own compatibility
digest: the first half of the model's, then half a hash of the model's digest
and the selection. Its compatibility identity is the model's followed by that
digest, so either one names the other and recovery needs no selection. Its
live frontiers, checkpoints and disk records keep their own index tree and
catalog trie, apart from stock and from other selections, while RAM, disk and
sessions stay shared. Recovery indexes a selection's disk checkpoints at
startup, as it does the model's. A selection's tree is registered while it
holds records or a session or lease holds the selection; an empty one that
nothing holds is forgotten when another registers. A queued write holds
nothing: its publication registers its selection again if needed. A queued
write counts as a request's own (its pending publication, its own write while
it waits for a slot, a capture's spacing prior) only if its manifest digest
equals the request's, checked before its inputs or tokens. A cold acquire
values another selection's queued write on its slot like another
conversation's write that shares no prefix with the prompt, against that
write's own tree. A request waits only for a prefix-sharing leader of its own
selection. Stock charges nothing for selections; its sessions and leases each
hold one null selection pointer.

Reset leaves append-only rows intact; the first write that would overwrite
them preserves pending checkpoints. Session destruction preserves remaining
rows before releasing device buffers. Byte readers assemble a complete
payload before export. Forks copy the live prefix directly between device
buffers, including detached rows in the shared backing blocks. When both
sessions branch from a shared checkpoint, restore retains their proven shared
rows and copies only the different suffix. Equal token histories alone do not
prove identical K/V, since prefill shapes can change rounding.
A private HIP pool shared by the executor's sessions allocates and releases
snapshot storage without synchronizing peer inference streams. Each fresh
allocation commits device pages, about 4.5 ms per 111 MB on gfx1151, so a
restore into a slot whose rows other checkpoints still borrow pays that cost
for the rows it protects. A retained
Flash-Next snapshot prefers its source execution slot when
that slot is available, avoiding a full-prefix copy for a rewritten turn.
A busy source never blocks a branch into another slot; other choices use LRU.
RAM admission continues to charge the complete payload size, and the disk
byte format is unchanged. Captures intended for disk complete all device
copies before prefill resumes, so disk serialization does not introduce a
background K/V transfer during inference.

**Admission is advisory, never fatal.** A refused reservation or a failed
capture is a skipped optimisation. The request must still complete. That
includes sizing a checkpoint inside a prefill pass: an adapter that cannot
take one at a boundary refuses, and the pass ends there instead.

**Eviction cannot skip a victim.** If removing an entry fails, the eviction
loop stops rather than trying the next candidate, in both tiers **(source)**.

## Limits

Independent limits can each bind first. Payload memory is allocated only when
captured; RAM-retained snapshots and their captures in progress share the RAM budget.

| Limit | Default | Set by |
| --- | --- | --- |
| Retained snapshot bytes, RAM | smaller of 32 GiB and half the available host RAM; an explicit value up to the available host RAM minus 4 GiB; 27B also checks HIP free memory | `--cache-ram-bytes` |
| RAM checkpoint records | 128, independent of `--sessions` | internal safety limit |
| Disk bytes | 8 GiB | `--cache-disk-bytes` |
| Disk checkpoint age since last store or restore | no limit | `--cache-disk-max-age` |

`--cache-ram-bytes off` turns the RAM cache off. The server then keeps no
checkpoint in RAM, commits no cache backing, and computes no budget. Without
`--cache-disk` it also grows no backing before prefill. Each session still reuses its own live state, `--cache-disk`
still works, and the per-response `gufo.component_cache` block stays present
with zero captures. Off drops every RAM checkpoint, so there is no restore from
RAM, no shared-prefix or branch checkpoint, and no retained history. With
`--cache-disk`, Qwen and Flash-Next still copy each disk capture through a
bounded 512 MiB backing, so `backing_prepared` appears in that case only. The
startup line reports `ram_cache=off capacity_bytes=0`. Disk-only serving also
needs metadata for its retained disk index and in-flight publications. Its
metadata remains accounted without an aggregate RAM admission limit or a disk
metadata allowance (`disk_metadata_allowance_bytes=0`); allocation
can still fail if host memory is exhausted. This does not enable RAM checkpoints
or enlarge the fixed capture backing and disk staging buffer. Persistence pins
remain capped at the 512 MiB disk-capture backing capacity.

The disk-capture backing is the cache's own share of state pages: it lends no
page to sessions, so idle sessions holding long frontiers cannot take it and
stop later captures. Each disk capture is queued as soon as it is staged,
before its request publishes it, so the backing returns as each write ends. A
prompt capture that finds the backing full waits up to 20 s for queued writes
to release it (`event=staging_waited`); exact-frontier captures stay optional
and don't wait. A capture that still finds no room logs
`event=staging_exhausted` with its staged bytes, the bytes other captures hold
(RAM checkpoints included when the RAM cache is on), how long it waited and
the tokens of the disk ancestor it inherits chunks from.

When the sessions leave no RAM for the cache above the host reserve
(`--cache-ram-reserve-bytes`, default 4 GiB), the server refuses to load with
that reason and the remedies: fewer `--sessions`, a smaller `--context`, a
smaller `--cache-ram-reserve-bytes`, or `--cache-ram-bytes off`. `off` loads
even when the host is already below its reserve before the sessions allocate.
The refusal also logs `event=ram_cache_refused` with the host sample it
judged: `host_available_bytes`, `cma_free_bytes`, the cgroup and GTT figures
under a container limit (see below), `outstanding_state_bytes`,
`host_reserve_bytes`, each term, `host_ceiling_bytes`, `usable_borrow_bytes`
and `host_free_floor_bytes`.

When the backing commits less than its prepared reserve at load, especially 0
bytes below the free floor, the server still loads and logs one
`event=backing_deferred` warning with `budget_bytes`, `committed_bytes`,
`prepared_bytes`, `borrowable_bytes`, `usable_borrow_bytes`,
`host_free_floor_bytes`, `reason` and the host sample. Captures grow the
backing once the host frees memory; `--cache-ram-bytes off` disables the RAM
cache and the warning.
When an explicit value is only partly available, the server loads with what
the host allows and logs `event=ram_cache_trimmed` with the requested and the
granted bytes; the same remedies restore the full budget.

`--cache-ram-bytes 0` selects automatic sizing. Zero does not disable reuse.
A positive value replaces the automatic budget and may exceed it: it trades the
free half of host RAM for retention, but always leaves the host reserve
(`--cache-ram-reserve-bytes`, default 4 GiB) to the OS and other processes.
For an 8 GiB cap, use `--cache-ram-bytes 8589934592`. The startup
line reports the selected `capacity_bytes`, the `automatic_bytes` budget and
the `max_bytes` an explicit value may claim. With a DFlash2 draft, each
Qwen3.8-27B session also pins about 400 MiB of prompt capture at startup,
reported as `slot_pinned_bytes`. It is charged on top of `capacity_bytes`: an
explicit value may claim at most `max_bytes` minus `slot_pinned_bytes`, or the
startup ceiling minus `slot_pinned_bytes` when that ceiling binds.
`automatic_bytes` is half the available RAM measured before the pins. The
`global_ram_bytes` gauge and the metadata category include the pins, so live
usage can exceed `capacity_bytes`.

Both are sampled after weights and execution states are allocated, then fixed
for the server run. Flash-Next and Qwen3.8-27B use half the available
host RAM, respecting container/cgroup limits. Inactive page cache, such as
recently read model files, counts as available because the kernel reclaims it
before failing an allocation. Dirty and writeback pages do not. 27B also clamps this to HIP's free
device memory. CPU and GPU allocations compete for the same physical RAM on
a unified-memory APU, so HIP's free-memory estimate alone is not enough.
For example, 44 GiB available at load gives a 22 GiB automatic RAM cache and
allows an explicit limit of up to 40 GiB, even when HIP reports more free
memory.
Under a cgroup v2 memory limit, the ceiling budgets each kind of memory
against what it is charged to, and is the smallest of three terms:

| Term | Value | Applies |
| --- | --- | --- |
| `host_term_bytes` | MemAvailable less the larger of CMA pages (`CmaFree` and the page cache in the rest of the CMA area, logged as `cma_area_bytes` and `cma_page_cache_bytes`) and the reserve, less outstanding state | Always, except when /proc/meminfo is the cgroup's own view (LXCFS is mounted over it and MemTotal equals a `memory.max` on the path), GTT is not charged to the cgroup and the GTT term counts the state |
| `cgroup_term_bytes` | Room under the tightest `memory.max` (`memory.current` less reclaimable inactive file pages) less the reserve; less outstanding state too unless GTT is known not to be charged | Under a limit |
| `gtt_term_bytes` | `mem_info_gtt_total` less `mem_info_gtt_used` (all processes), less the reserve, and less outstanding state unless VRAM is the larger pool (a carve-out holds the state) | Under a limit, when amdgpu reports GTT, unless /proc/meminfo is the host's and the device heap (the larger of GTT and VRAM) falls short of MemTotal by more than the background floor (`mem::HeapCoversHost`) |

Session state is GTT, unless a VRAM carve-out larger than GTT holds it. Kernels without memcg accounting for GPU memory do not
charge it to the cgroup: on kernel 7.3.7 a 10 GiB `hipMalloc` succeeds under
`memory.max` = 6 GiB with `memory.current` unchanged. Pinned host memory, where
the RAM cache lives, is charged: Gufo pins anonymous pages, and
`hipHostMalloc` memory is shared memory. Neither appears in the GTT figures.
Gufo measures the charge instead of assuming it: the sample taken when a text
model starts loading is the baseline, and once the process's own GTT
(`drm-total-gtt` in its amdgpu fdinfo, each DRM client counted once) has grown
by 2 GiB, GTT counts as charged if the cgroup's `memory.current` less
anonymous and file pages grew by at least half as much. The answer is kept for
the process (`gtt_charged=yes|no`, `unknown` until then). While it is unknown
or yes, outstanding state comes off the cgroup room too. The GTT term also guards the other direction: an
LXCFS container whose limit exceeds what the host has left still sees the GTT
that other processes hold. Where the heap covers host memory, the expert cache
and lent state pages are device pages (`hipMemCreate`), which GTT counts, so
free GTT bounds them. On a smaller heap they are managed memory and the RAM
cache is pinned host memory (`hipHostRegister`, `hipHostMalloc`), which GTT
does not count: on Strix Halo with ROCm 10.1, 4 GiB of each adds 4,096 MiB
to `mem_info_gtt_used` for `hipMemCreate` and `hipMalloc`, 187 MiB for
touched `hipMallocManaged` memory and nothing for pinned memory. There, where
/proc/meminfo is the host's (a systemd scope or a Kubernetes pod), the host
term already sees the host, and the GTT term does not apply: a 20 GiB GTT
with 16 GiB used leaves a 150 GiB pod's expert cache its cgroup room, not
2.5 GB.

`event=ram_admission` itemizes the sample behind the runner's
`host_ceiling_bytes`: `host_available_bytes`, `cma_free_bytes`, under a limit
`cgroup_available_bytes`, `cgroup_limit_bytes`, `cgroup_charged_bytes`,
`cgroup_reclaimable_bytes`, `meminfo_total_bytes`, `meminfo_cgroup_view`,
`gtt_total_bytes`, `gtt_used_bytes`, `vram_total_bytes` and `gtt_charged`, then
`outstanding_state_bytes`, `host_reserve_bytes` and every term that applies.
The ceiling is the smallest term. When the runner's claim differs from the
logged sample's ceiling, `sample_ceiling_bytes` gives the sample's own: a
runner may clamp it further (Qwen 27B by HIP's free memory) or raise it
(DeepSeek 4.1 takes the larger of the ceiling and the automatic budget), and
another component may sample again between the claim and the log.
It also reports `borrowable_bytes` (the raw
`mem::StateLedger::BorrowableBytes()`), `usable_borrow_bytes` and
`host_free_floor_bytes`. Usable borrow is raw borrowable capped by
`mem::HostAvailableBytes()` less `mem::HostFreeFloorBytes()` at load; it is
reported for information and does not cap `automatic_bytes` or the ceiling,
which keep raw borrowable as without it. Those host sample fields come from
`ext::SampleHostMemory()` and are separate from that predicate. In an LXC
container,
`host_available_bytes` is LXCFS's figure and can exceed
`cgroup_available_bytes` by gigabytes: LXCFS counts the container's page cache
as available, while the cgroup term counts only clean inactive file pages.

Memory that another process claims after startup is not subtracted. When
other GPU servers share the machine, such as an image or speech server, set an
explicit `--cache-ram-bytes` that leaves room for their peak use; starting
them first only accounts for what they hold at that moment.
The RAM cache budget includes the cache's own metadata, including disk-tier
metadata: the in-RAM manifests, catalog records, dependency maps, token
tries and the store's per-file claim rows of every disk checkpoint,
including checkpoints recovered at startup.
The **disk metadata allowance** bounds that disk share at
`max(budget / 32, 16 MiB)`, so a 1 GiB budget allows 32 MiB and a 16 GiB
budget 512 MiB.
Disk checkpoint tokens live only in **token tries**, compressed prefix trees
that store a shared prefix once: the catalog keeps one per compatibility
digest, and the prefix index keeps one for the loaded model and one for each
registered adapter selection. The serving
store's manifests hold no tokens (`DiskTokenStorage::kSeparate`): recovery
hands each manifest's tokens to the catalog's trie as it decodes it, and a
new publication's store copy is released once it is tracked and indexed. A
conversation's tokens therefore grow linearly with its checkpoints, and the
allowance counts the trie bytes. The catalog keeps its own trie rather than
ranking on the index's, because it tracks digests the index has not loaded,
tracks publications before they are indexed and keeps records the index drops;
the loaded digest's tokens are held twice, both linear and charged. What still
grows with each checkpoint is its chunk references: manifest chunks and the
dependency map. Manifests on disk keep their full token lists. When a
publication would take the tracked metadata over the allowance, the catalog
first retires other disk checkpoints in the same order as eviction for bytes,
until the publication fits with an eighth of the allowance to spare, and at
most 16 per publication. The new checkpoint is never a candidate. Startup
retires recovered checkpoints over the allowance before indexing them, to the
same mark. The allowance leaves the rest of the roughly 10% metadata room for
RAM-tier metadata, index nodes and in-flight persistence, which it does not
count: up to 16 captures held for the persistence queue (twice its depth),
each holding its tokens in its capture and in its write job, or 32 MiB at
262144 tokens. One ranking compares every pair of records under the serving
lock, each pair without comparing tokens, from a depth-first numbering of
the tries, so a pass ranks once and retires along that order; the spare
eighth lets several later publications fit without ranking. As of November
2026 on Strix Halo (`cache_tiered_bench`), 299 recovered checkpoints of one
conversation of 500-token turns hold 1.0 MB of metadata instead of 90 MB, one
eviction among them takes 6 ms instead of 0.69 s, and one conversation of 500
such turns stays under 5% of the 32 MiB allowance of a 1 GiB budget, so it
never ranks.
Disk checkpoints restored within one `--cache-disk-bytes` turnover rank above
every unrestored one, so a new or RAM-served conversation's disk checkpoints
retire first; the allowance now binds only on chunk-reference growth, so this
matters only for many or very long conversations.
With the RAM cache off there is no allowance; see above.
The RAM cache budget excludes weights, execution states, request token
metadata, disk staging and Qwen's separate CPU image-preprocessing cache (up to 128 MiB
of retained encoded/RGB vectors plus bounded metadata). It also excludes temporary
host buffers used to save checkpoints to disk; this is not a limit on total
server memory.

The 32 GiB automatic cap limits default growth on a lightly loaded machine.
It leaves room for several 27B histories: two 3.7 GB checkpoints per history
would consume about 30 GB for four conversations, before optional copies.
The 128-record safety limit bounds metadata and lookup work without requiring
more execution sessions. Neither guarantees a conversation count: roughly,
divide the byte budget by the retained checkpoint bytes per conversation.
For example, 8 GiB holds at most eight sets of two 512 MiB checkpoints, or
two sets of two 2 GiB checkpoints, before extra copies and in-flight captures.

Increasing context or sessions reduces the memory left after loading, and
with it both budgets, exactly when snapshots grow. On Flash-Next with
`--sessions 2` at 262144 context, 14.8 GB remained after loading: a 7.76 GB
automatic budget against 5.70 GB snapshots at 200k tokens, so only one deep
conversation stays retained **(measured)**. A newer conversation's stable
boundary then replaces the older one's checkpoint; only optional intermediate
and retry copies are refused. This is a hardware ratio, not a cache policy:
weights, execution states and the OS leave no more memory. To keep more deep
conversations:

- Raise `--cache-ram-bytes` towards the reported `max_bytes` (less
  `slot_pinned_bytes` on Qwen3.8-27B): about 10.5 GB
  here, enough for a 200k-token checkpoint plus a 50k one instead of only the
  first.
- Run fewer `--sessions`: each Flash-Next session at 262144 context holds about
  6.3 GB of state that the cache can use instead.
- Add `--cache-disk` so checkpoints that leave RAM can still be restored from
  disk. Checkpoints of any size stream through the internal buffer.

A capture whose new payload (`bytes`, the rows and state no RAM checkpoint
already holds) is larger than the whole RAM budget is never held in RAM: it
is captured for disk only, its completed rows read in place from the session,
and not kept at all without `--cache-disk`. Its metadata and its staged
private state and tails both reclaim RAM checkpoints on a full ledger and
retry. This disk-only capture, and the disk fallback of one that found no RAM
room after eviction, take RAM checkpoints in this order:

1. Unused generated copies, as any pressure does.
2. RAM checkpoints whose tokens the capture extends and that already have a
   disk copy at the same tokens, input identity and purpose, shallowest first. The next turn
   restores the deeper disk checkpoint, and another prompt that reaches one of
   them restores it from disk.
3. All other checkpoints, in the usual pressure order. That order keeps a
   shared system/tools prefix with no disk copy longer than stale leaves.

They never take the checkpoint the turn restored from, this turn's edit
boundaries, branch points or forks, or a checkpoint a disk write still pins.
Neither admission evicts while every pending-write slot is still taken after
unused generated writes are discarded: the write would be skipped anyway, so
the capture is refused with `site=pending_full`. This check is defensive. The
persistence queue holds at most 9 of the 16 slots, so all are taken only while
about 7 or more captures race between taking a slot and completing, and no
test reaches it. A write the queue or an allocation refuses later still
evicts first.

With the RAM cache on, staging does not wait for queued writes. A write cannot
start while the capturing request keeps the model busy until its 500 ms yield
runs out. As of November 2026, the CPU agent-loop test measured a 544 ms stall
from such a wait and no gain in reuse.

Because a disk-only write reads its rows from the session, it fails if the
slot is taken for another prompt first. That happens when an agent's next turn
re-renders the reply and so diverges from the live frontier, or when another
conversation needs the only free slot. Before such a cold acquire changes the
slot, it waits for the pending writes that read it in place and are worth it.
A write's **saving** is the prefill it saves minus restoring the whole write
from disk:

- For a write that is a prefix of the new prompt, the prefill counts from the
  deepest restorable boundary.
- For any other write, it counts past what is published or shared with the
  new prompt.
- Savings use the adapter's cost model. Without one, or when no saving is
  above zero, the acquire doesn't wait.

Each write's own limit is its saving, capped at 5 s for a write that is a
prefix of the prompt and at 1.5 s for another conversation's write. The
wait's limit is the longest of these, so a prefix write keeps its 5 s cap
when another conversation's write is awaited beside it. When the deepest
saving is another conversation's, the acquire also waits only for the writes
of other conversations that the writer runs now or takes next. Its request
doesn't use those writes, and a backlog behind them would cost that request
seconds. As of November 2026, Flash-Next replays of branch switches published
a 2.1 GB side-branch write about 0.9 s into such a wait, which kept that
branch's 34 s of prefill; the write behind it took 2 s more and saved
0.375 s. The writer runs writes one at a time in submission order, and the
cache numbers each write as the queue accepts it, before it submits the
next.

Each time an awaited write settles, the wait checks the rest again against
what is published now, with the same now-or-next rule. Each remaining write
is awaited at most its saving longer, and never past its own cap measured
from the wait's start, so once the prefix writes have settled, the wait goes
on for other conversations' writes at most until 1.5 s after it started, and
a backlog behind them is dropped. The wait stops once no remaining write
saves more than its restore, and never runs past the wait's limit. Once a
shallower write publishes, a deeper write a few hundred tokens further on
rarely saves more than restoring it costs. A reply frontier that is still
being written when the wait ends fails like any write whose rows the slot
retires. The client re-renders the reply, so no later prompt extends it.

Once the acquire has taken the slot, it discards the queued writes that read
its retired rows in place (`persistence_incomplete reason=retired`). They
would fail anyway, but only after their admission had evicted disk
checkpoints to make room. A write already writing fails as before, without
`reason=retired`. A state reclaim that takes a session's frontier discards
that session's queued in-place writes the same way.

The acquire marks only the slot busy, so another session can take a different
slot meanwhile. It polls for cancellation. The writer does not yield to the
waiting slot, but it still yields to other busy sessions for up to its usual
500 ms, so decoders running beside the wait keep their pace. That window
starts when the writer takes the job, so a write that starts during the wait,
and each write queued ahead of it, can still yield up to 500 ms to other busy
sessions. Under concurrent decode, a wait with a shorter limit may then time
out. This includes an inline wait, during which those sessions can't step.
Idle preservation of other slots still pauses until the wait ends.
While decoders or captures run, the wait runs beside them on its own thread,
with or without a copy engine, because it touches no stream. It runs inline on
the scheduler thread, stopping them, only when its limit is shorter than the
point at which a restore would move beside them: 10 ms, or one decode round if
that is longer. With nothing running, it runs inline. Other admissions wait for
it either way, because the pool admits one request at a time.

Once the wait ends, the acquire selects again and restores what the writes
published. It waits only once per acquire: if it then picks another slot with
in-place writes, those are discarded or fail. A cancelled wait leaves the
frontier as it was. A wait that runs out with none of its writes published
lets them fail as before (`disk_write_awaited outcome=timeout`). After a
timeout, the next 1, 3, 7, then 15 acquires of that slot that would wait skip
it (`outcome=backoff`), until a wait finds one of its writes published. So a
write that can never finish in time costs at most 5 s per 16 turns. The
backoff counts per slot, not per conversation, because it bounds how long
admission stalls on that slot. When two conversations alternate on one slot,
a timeout for one's write also skips the next wait for the other's write, and
a published wait for either resets the count. A lineage would not key it
reliably: a turn whose write never published and that prefills cold starts a
new lineage. The timed-out write's prefix identity would survive that, but
admission stalls per slot whichever conversation's write it waits for, so the
slot is the key that bounds it.

The scheduler already parks requests whose pending publication gains more than
4096 tokens (`publication_wait`). This wait covers smaller gains and slot
conflicts, and it skips the write that request was parked on. A turn that
waited then restores the whole conversation from disk. As of November 2026,
the CPU agent-loop test waits 43 to 78 ms per turn for its 3.7 to 6.3 MB
writes.

When the disk capture finds no room on disk either,
`capture_refused reason=over_budget` names the `site`. A deeper
checkpoint that shares chunks with an earlier one can have a new payload that
fits the budget and a total that no longer does. It tries RAM, finds no room
after eviction and logs `reason=byte_capacity`, with the disk fallback's
outcome in `site`. Either way the budget bounds the deepest conversation RAM
keeps, not just how many: size it to at least the bytes per token times the
longest conversation, plus the private state and about 10% headroom. The
[Flash-Next page](../models/qwen3.8-flash-next.md#long-context) gives its
per-token figure. An explicit budget below that for the whole context
(`--context`, or the model's native context) logs
`event=ram_budget_below_context` once at startup with the tokens it covers.
`covered_tokens` is an upper bound: it ignores metadata the ledger already
charges and assumes a single conversation.

Snapshot size scales with retained tokens and differs sharply between models:
roughly 0.5 GB at 5k tokens on Flash-Next, and 3.7 GB at 24k tokens on
Qwen3.8-27B **(measured)**.

RAM eviction follows the checkpoint priorities above. Disk eviction remains
global least-recently-used, without conversation or rebuild-cost awareness.

### Component-cache budgets

Qwen27B and Flash-Next use the same options with these meanings:

| Option | Meaning |
| --- | --- |
| `--cache-ram-bytes` | The automatic and explicit sizing above, as a cap. Pinned 64 KiB pages for up to about 89% of it are committed as captures need them, in equal steps of about 1 GiB, and stay committed; the rest is reserved for cache metadata, which grows with use. The pages hold checkpoint state, KV rows, partial tails and idle-session spill. There is no separate spill budget. Rows a checkpoint shares with a session ([shared pages](state-memory.md#shared-pages)) count against the cap like copies but commit no cache page. |
| `--cache-disk-bytes` | Counts referenced, temporary, orphaned and access-history files. A lower budget at startup removes temporaries and orphans, then applies the same lineage-aware eviction order as runtime, using persisted access history when available. |
| `--cache-disk-max-age` | Retires a disk checkpoint whose last store or restore is older than the limit, through the same retirement as eviction, which removes its manifest and token list with it. Runs at startup, before the metadata and budget trims, and on each idle scheduler tick. Each catalog record carries a wall-clock stamp; the access-history file keeps it across restarts, and a record without one dates from its manifest's modification time. Pinned checkpoints wait for a later tick. RAM checkpoints are unaffected, so a RAM copy evicted later can be written to disk again as a new store. |
| `--cache-disk-staging-bytes` | Ignored, with an `event=option_ignored` warning. Disk transfers use an internal 8 MiB pinned buffer; checkpoints of any size stream through it. Writes move one 1 MiB piece at a time, whose size did not change write speed; restores read and check eight pieces in parallel while copying others out. |
| `--cache-disk DIR` | Owned by one server. A second one fails at startup, before committing its RAM budget, with an ownership error naming the directory.  model's server sharing it. |

The 128-record limit stays internal. The following measured sizes and timings
are Flash-Next evidence; Qwen27B qualification is recorded in its model card.
Each Flash-Next checkpoint holds about 132 MB of
private state, so below a budget of about 19 GB that state caps the checkpoint
count under 128; only larger explicit budgets can reach the record limit. The startup line
`schema=component-cache-v1 event=configured` reports `capacity_bytes`,
`automatic_bytes`, `max_bytes`, `staging_capacity_bytes`,
`disk_capacity_bytes`, `slot_pinned_bytes` (host memory the sessions pinned
at startup, charged on top of `capacity_bytes`), `borrowable_bytes`,
`usable_borrow_bytes` and `own_grant_bytes`.

The post-slot host recheck counts initialized recovered manifest storage once
inside the total RAM allowance. It credits those bytes when comparing remaining
allocations with remaining host headroom, and half of them when reconstructing
the automatic half-available budget. Pinned execution slots remain outside the
cache allowance; staging remains a separate pending allocation. The grant never
credits unused vector capacity, ledger reservations or estimated overhead as
resident storage. `event=ram_admission` reports `owned_manifest_bytes` and the
remaining `additional_bytes`; this is allocation accounting, not an RSS measure.

Flash-Next prepares a bounded two-segment reserve before readiness and can
prepare the next segment before a prefill with at least 512 tokens remaining
or when assigning backing to completed append rows. Private-state and partial-tail copies do not request speculative
growth; a capture still commits any backing it needs.

Backing excludes transparent huge pages before population and attempts a Linux
long-term page pin before GPU registration. GPU registration alone leaves
anonymous pages movable: ordinary memory compaction can invalidate their GPU
mappings and pause the process's queues. Registered `io_uring` buffers supply
the extra pin without submitting I/O or running polling threads. Their
lifetime follows the backing, including blocks that outlive the pool facade;
cleanup unregisters the GPU mapping and releases the pin before unmapping.
If `io_uring` or the process's memory-lock limit refuses the pin, the existing
registered base-page path remains available with the same cache capacity.
`event=backing_prepared` and `event=backing_grown` report
`long_term_pinned_bytes` alongside committed bytes. It counts only host pages the
cache pinned itself. State pages are GPU driver memory and take no such pin, so
with `backing=state_pages` it is 0 under any limit until the cache falls back to
host pages (`event=backing_host_pages`). With `backing=host_pages`, 0 beside
committed bytes means the pin was refused.

Container seccomp profiles may block `io_uring_setup` and `io_uring_register`.
An unlimited `memlock` setting alone does not enable them. Run `gufo diagnose`
inside the container: a `pinning` warning means the extra migration protection
is unavailable. Enabling it requires allowing these two calls in the
operator-managed syscall policy; `io_uring_enter` is not used. The registered
base-page fallback remains compatible with restrictive container policies.

A step of about 1 GiB took 56–58 ms on the capturing thread while the host had
free pages **(measured)**. Captures run on the scheduler thread, so concurrent
requests pause for that long too; an 8 GiB budget fills in eight steps. When the
kernel must first reclaim page cache, such as the model files read at load, a
step takes longer: a 157K-token turn that retained 4.8 GB right after a restart
spent about 3.5 s growing in 256 MiB steps. Committing pages on demand keeps
that reclaim out of model load: committing a 17 GiB budget up front took
29–39 s at load, against 16 s without it **(measured)**. Segments
cannot be joined, so a payload stays within one, and each edge strands space
that a ~140 MB private state cannot use; equal segments of about 1 GiB keep that
small. A step is skipped while the host would keep less than 4 GiB available, or
on Windows less than 4 GiB below the most its page files let it commit
(`schema=component-cache-v1 event=backing_limited`); the cache then works within
what it has committed, evicting as at a full budget, and tries again a second
later. Until the cache fills, the host keeps the remaining memory, including the
page cache that holds recent disk checkpoints, so a restore soon after a
restart reads them from memory. A cache that has filled keeps its footprint; the advice above on explicit budgets for co-resident servers
still applies.

### Native transfer resources

Flash-Next, Inkling 2 Mini, NemoChonk Nano and Qwen 27B preallocate
`sessions + 1` native HIP streams and `18 * sessions + 1` independent event
leases. Each exclusively leased session
can hold a preservation lease, a foreground batch of up to 16 transfers and
one submitted idle piece; the serialized disk staging transfer adds one lease.
For four sessions this is five native streams and 73 event leases.

Several leases may submit to one FIFO stream. Completion waits stop at the
lease's system-visible event fence, retaining the stream and source owners
until submitted work settles. Failures quarantine the affected native lane;
exhaustion after quarantine terminates instead of waiting for lost capacity.
All native handles exist before cache sizing, so acquisition cannot introduce
an unaccounted later stream allocation. Other providers keep their existing
exclusive-stream policy unless they opt into the session-aware factory.

HIP runs all streams on a few hardware queues (two under `serve llm`), and a
stream keeps its queue after an event wait. A decode of another session that
queued up there then delayed the stream's next snapshot copy by a whole step.
A drained lease therefore queries its stream, which makes HIP take the queue
back, and the next copy goes to the emptiest one. HIP does not document this;
`transfer_pool_queue_test` checks it on the GPU.

Restores lease two native streams of their own. The streams ask for the
highest priority, but HIP ignores stream priorities unless
`DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` is set, so only the separation counts.
Restores beside running decoders instead copy on the GPU's SDMA copy engine
(HSA async copy), outside every stream and compute queue, where the runtime has
one (not on Windows). HIP pools streams onto a few hardware queues and gave a
restore stream the executor stream's: beside decode, each restore copy then
waited for a whole decode graph, and a 2.2 GB disk restore took 2.6 s instead
of 0.25 s (Flash-Next, November 2026). A stream on a hardware queue of its own
avoided the wait but cost one of the device's compute queues and doubled decode
step time while it copied; the engine does neither. Alone it copies slower than
the copy kernel on the two restore streams (54–65 against
117–124 GB/s), so restores with nothing beside them keep those. The engine
reads and writes by GPU address, so it copies device memory and registered
host memory; anything else, and Qwen's FP32 K/V rows, go through the
lease's restore stream.

## The disk tier

`--cache-disk DIR` adds a second tier that survives restarts. A checkpoint
written before a restart restored a 24,866-token prompt in 1.8 s against about
50 s for a cold prefill **(measured)**.

A Flash-Next checkpoint is thousands of files: 157K tokens are 4.45 GB in
18,672 files, mostly 256 KiB. Four helper threads hint the files ahead of the
restore, which still reads, checks and copies them in order. That restore took
1.3–1.4 s with the files on disk and 0.85 s from the page cache, against
8.7–9.9 s when one thread hinted each file in turn **(measured, NVMe under
dm-crypt)**.

Where restores have the copy engine (above), a request admitted while other
requests decode restores beside them when the restore would take longer than
their decode round: a worker thread runs the restore's reads, checks and
copies, none on the executor stream, while the scheduler keeps stepping the
decoders. Only the adapter's `BeginRestore`, `Validate` and `Invalidate`,
which use the executor stream, run on the scheduler thread. In November 2026,
with a Flash-Next request decoding, a 76K-token (2.2 GB) disk restore beside it
cut that request's longest pause between tokens from 318–343 ms to
159–200 ms; what remains is the restored request's short prefill. A shorter
restore runs inline, as without the engine: the worker hands the restored
request back only after the round in progress, so beside DeepSeek's rounds a
224 MB restore raised that request's TTFT from 0.10 to 0.15 s and shortened no
pause. A restore still holds up other prompts' prefill and admission, so while
another prompt prefills, others wait to be admitted, or the restore will run
inline, the request first waits while 16 workers read its checkpoint into the
page cache (`event=disk_warm`) and the others proceed. Without the engine the
copies would wait behind decode work: a 15K-token DeepSeek disk restore took
1.1–1.3 s beside decode on the restore streams instead of 0.1 s inline.

Learned divergence points (see above) are ordinary checkpoints, so they reach
disk like any other and survive restarts.

Prompt checkpoints less than 2048 tokens past a stored prefix remain optional.
Learned boundaries and exact generated frontiers bypass this spacing rule.
A completed request schedules its executed decode-end frontier on a bounded
per-slot task when the device is idle. Admission waits for that task before
reusing a slot, and teardown joins it before draining disk jobs. When another
foreground lease is active, capture stays on the exclusive completion path.
Complete chunks share the execution history; private state and tails copy under
slot exclusivity, and borrowed rows use the existing idle preservation worker.
Optional setup or admission refusal leaves the completed live execution valid.
The disk queue writes these copies during idle work. Each one is a turn end
that an edit or a branch restores, so a queued turn end coalesces into newer
ones only when the queue has no room for the next write, keeping the two most
recent. That next write may belong to another conversation, so one
conversation's backlog cannot crowd out another's newest turn end. A larger
turn end coalesces as many older ones as it needs to fit, so the newest turn
end is not the one skipped. A writer that falls behind delays turn ends
instead of dropping them.
A newer prompt checkpoint at least one disk step deeper replaces a queued one
of the same conversation, except the first. A demotion or a learned boundary
does not: it bypassed the spacing check, and the next turn may not extend it.
In a full queue such a demotion is skipped, while a learned boundary takes the
place of the oldest waiting write, which can be a prompt checkpoint.
A prompt's end, for example, can render differently once it is history, so
after a restart only the turn boundary just before it matches.
A refused capture or full persistence queue can still leave an earlier fallback.
Before their first restore, generated copies use free capacity or replace older
unused frontiers. Where the backing provider can estimate capacity, optional
copies also leave projected headroom for an equivalent incremental capture.
Headroom refusal cannot bypass the limit through optional disk staging. This
protects private-state capacity, without promising space for an arbitrary larger
prompt or unfragmented allocation. Prompt admission reclaims unused generated copies before exact
retries, including their queued disk writes; active writes are left alone.
Once a generated checkpoint restores a request it competes normally. Unused
generated victims are dropped rather than requeued for demotion.

When RAM pressure removes a checkpoint with a complete usable disk publication,
it prefers that copy within its pressure tier. Publication quarantine or
retirement immediately removes that preference. A RAM-only victim can be
queued for demotion from its retained payload, bypassing prompt spacing. Only
one demotion can pin payload after logical removal; while it is occupied,
further victims are dropped, logged as `persistence_skipped
reason=demotion_pending` and counted in `dropped_demotions` (#2340). Demotion
remains optional and never waits for disk.
Grid checkpoints remain RAM-only. A victim whose tokens already have a disk
checkpoint of the same input identity and purpose is not demoted. An example
is the RAM copy a disk restore captures again. Writing it again would pin its
backing until the write ends, so the eviction would free nothing for the
capture that caused it. A disk copy of another purpose does not count: disk
eviction takes superseded generated copies first and keeps learned ones as
forks.

Several pending demotions were measured and rejected (#2340, December 2026).
Each keeps its memory until its write ends, so the capture that needs memory
evicts further checkpoints instead. Inkling-2-Mini stores about 0.3 GB per
3,000-token checkpoint, and one capture often evicts several nearly equal
ones. Six or twelve rotating conversations over a 1-6 GiB budget dropped 22-43
checkpoints with one pending demotion. Up to four, within a quarter of the
budget, dropped 22-40, and what reached disk still differed between equal runs.
The share of prompt tokens prefilled after a restart fell by 1-5 points at
3-6 GiB and did not fall at 1-2 GiB, where one of two 2 GiB runs also prefilled
6% more before the restart. An eighth of the budget changed nothing beyond the
spread between equal runs.

Disk eviction removes superseded history before another conversation's last
frontier. A generated frontier supersedes covered entries only after three
newer generated frontiers of the same lineage, leaving two recent turn ends
for edits. Forks and learned boundaries are exempt. Other conversations whose
checkpoint or descendant was restored within one disk budget of newly admitted
unique payload bytes outlive unreused conversations. This protection expires
at a byte turnover and survives a clean restart. A checkpoint published after
its nearest tracked prefix was restored continues that conversation, so it
takes the prefix's restore as its own reuse, expiring with it (#1599).
Otherwise a disk-only conversation's newest checkpoint, unread until the next
turn, would leave before the covered restore point, and that turn would fall
back to it. A prefix that another conversation's checkpoints extend lends
nothing (generated frontiers off the path are dropped turns, not other
conversations): otherwise every request restoring a shared system prompt
would rank with resumed conversations. The lent reuse is not a read: admission still keeps an unread
ancestor of the incoming write. Within each tier, entries use
the newest descendant's access recency, and also the admission of any prefix
no other branch shares, so a prefix published after its leaf (spacing and
write order decide that) ranks with the leaf instead of outliving it. A
restored prefix lends no recency: the client that resumed there did not match
the leaf. Within one recency, covered entries leave first, then leaves and
forks; ties prefer the retirement that frees more unique payload bytes. Shared
chunks are excluded from that estimate. A busy store refuses eviction
immediately,
and reader pins still protect their publication.

Access history lives in independently checksummed 40-byte files under
`v2/uses`, counts against the disk budget, and is removed with its manifest.
Legacy 16-byte recency records remain readable without a reuse stamp. New
records also retain the admission-byte clock and last reuse coordinate.
Lookup only marks access history dirty. Quiescent maintenance and catalog
teardown flush updates; filesystem work never runs from ordinary lookup.
An abrupt shutdown can lose these advisory updates. Missing or damaged history
falls back to checkpoint ID.
It never changes whether a checkpoint can restore.

RAM byte pressure also delays preferential eviction of the two newest covered
turns in a reused conversation. Multiple captures in one serving turn count
once. These edit fallbacks still leave before leaves and forks under pressure.

Adapters can provide fixed prefill and restore cost estimates. The
`cost_estimate` event logs estimated milliseconds for the selected interval
beside actual request metrics. The model benchmark pages hold the calibrations;
these estimates do not change capture thresholds or enable cost-per-byte ranking.

### Recovery metadata validation

Cold recovery reads manifests and checks each distinct payload identity once
per namespace. The temporary validation map stores actual file type and size,
then reuses its nodes for canonical reference geometry. Borrowed manifest
fields and fixed-size geometry avoid per-reference owner/geometry vectors;
two bounded arrays track rejected owners and duplicate checkpoint IDs.

Unavailable dependencies exclude their owners before conflict validation.
Every complete owner involved in incompatible shared geometry, private aliasing
or a duplicate checkpoint ID is rejected, regardless of enumeration order.
Allocation failure aborts recovery and releases its charges and directory lock;
it is not treated as evidence of corrupt data.

`DiskStartupStats` separates decoded `dependency_references` from
`distinct_dependency_files`; `dependency_stats` counts the observations taken,
one per distinct file. Opening the store lists each managed directory once.
That listing accounts for referenced, temporary and orphaned bytes, supplies
every dependency's observation (there is no separate stat per dependency) and
names the orphans. Observations expire at the end of recovery. Restore still
checks the opened file, identity and payload checksum before making state
executable.

The first `ReclaimOrphans()` after opening removes the orphans that listing
named, so a restart inspects each cached file once and holds the store lock
only for the removals. The store falls back to a sweep that lists every
directory again when the listing is no longer the whole answer: a publication
or retirement ran first, recovery rejected a manifest for its references, or
more than 65,536 orphans were found. Every later sweep lists the cache.

## What invalidates reuse

Anything that changes the token prefix. In practice:

- **Tool definitions** — adding, removing or reordering changes the prompt head
  and invalidates everything after it.
- **System prompt** — including anything volatile inside it, such as a
  timestamp or a working directory.
- **Response schema** — `response_format` is rendered into the prompt.
- **Images** — changing, removing or moving an earlier image invalidates
  checkpoints after it. Appending a new one does not.
- **Reasoning the client cannot replay** — thinking is on by default for Qwen
  and `reasoning_content` is not part of the OpenAI schema, so an ordinary
  client omits it when sending the conversation back. Gufo retains each turn's
  boundary before the assistant opening, so the next turn can reuse the prior
  history and process the rewritten assistant plus new input. That boundary
  must be saved on warm hits too; retaining only the old resume point caused
  cache reuse to stop advancing for the rest of the session.

These do **not** invalidate reuse **(measured)**: changing `temperature`,
`top_p`, `seed`, `max_tokens`, penalties or `stop` between turns; streaming
versus not, which reuse identically and interoperate within one conversation.

`cache_prompt: false` on `/v1/chat/completions`, `/v1/responses`,
`/v1/completions` or `/completion` bypasses lookup for a single request. The
result can still populate the cache. `null` keeps the default, `true`.

`cache_persist: false` on the same endpoints keeps one request's checkpoints
in RAM only: nothing it captures is written or staged for the disk tier, so
they are lost on eviction or restart. It still reads disk checkpoints, and it
does not stop a later request without the flag from persisting the same
prefix. `null` keeps the default, `true`. Responses echo the applied value as
a top-level `cache_persist`; see [the server guide](../server/README.md).

`cache_capture: false` on the same endpoints makes a request read-only with
respect to the cache: it still restores matching RAM or disk checkpoints from its adapter selection when
`cache_prompt` is `true`, but captures no prompt, grid, shared-prefix or
frontier checkpoints in RAM or on disk, does not split prefill passes for
intermediate checkpoints, and releases its session state on completion or
cancellation without indexing a live frontier. Continuing another session's
idle live frontier in place would discard it on release, so the request takes
another slot and recomputes whatever no RAM or disk checkpoint covers. With
shared session state it first reclaims, while that frontier stays pinned, only
state no disk write reads: it never waits for or drops a write to fit beside
it, though a race with another admission can leave that reclaim short after it
freed idle frontiers. It still takes a slot, so it can evict the coldest idle
frontier like any other request; when that is the frontier it matched, or that
state cannot make room, it continues that frontier in place instead of
recomputing it. It can still wait behind a capturing peer's shared-prefix
checkpoint, which that peer captures, and restoring a checkpoint refreshes its
recency. Decoded images are cached as usual. `null` keeps the default, `true`.

## Observing it

| Log line | Meaning |
| --- | --- |
| `schema=component-cache-v1 event=configured` | Flash-Next: RAM, staging and disk budgets at startup, with the automatic budget and the most an explicit `--cache-ram-bytes` may claim; `ram_cache=on` or `ram_cache=off` at the end of the line, and `disk_backing_bytes` for the backing an off cache keeps for disk captures. Also reports `borrowable_bytes`, `usable_borrow_bytes` and `own_grant_bytes` |
| `schema=component-cache-v1 event=backing_grown` | Flash-Next: a capture committed another segment of cache pages (about 1 GiB); reports `committed_bytes`, `segments` and the capture's `acquire_ms` |
| `schema=component-cache-v1 event=backing_host_pages` | Once per server: too few free 2 MiB blocks were left for state pages, so the RAM cache took a segment of pinned host pages. They stay within its budget but count as the process's anonymous memory (`RssAnon`), not as GTT, so resident memory can jump without a leak. Later segments may do the same without another line. Reports `segment_bytes` and `committed_bytes` |
| `schema=component-cache-v1 event=backing_deferred` | Flash-Next: one warning at load when the backing committed less than its prepared reserve (about 2 GiB, or the backing capacity if smaller): reports `budget_bytes`, `committed_bytes`, `prepared_bytes`, `borrowable_bytes`, `usable_borrow_bytes`, `host_free_floor_bytes`, `reason` (`host_free_floor`, `host_reserve`, `commit_reserve`, `own_share`, `device_heap_reserve`, or `none`) and the host sample. The cache keeps serving and grows its backing once the host frees memory; `--cache-ram-bytes off` disables it |
| `schema=component-cache-v1 event=ram_cache_refused` | Warning before a load refusal for RAM: the sessions leave the cache nothing above the host reserve. Reports `sessions`, `usable_borrow_bytes`, `host_free_floor_bytes` and the host sample before the slots allocated: `host_available_bytes` (MemAvailable), `cma_free_bytes`, `cgroup_available_bytes` under a container limit, `outstanding_state_bytes`, `host_reserve_bytes` and `host_ceiling_bytes`. The pool's `cache::ResourceExhausted` refusal reports `sessions`, `budget_bytes` and the host sample |
| `schema=component-cache-v1 event=host_pressure_release` | Warning: the idle scheduler found MemAvailable below the host reserve (another process took memory) and idle sessions, the page pool or the RAM cache gave memory back; also with `--cache-ram-bytes off`. Reports `shortfall_bytes`, `wanted_bytes` (shortfall + 2 GiB), `trimmed_bytes` (pages idle sessions returned to the pool or the cache, which `released_bytes` counts again once they reach the host), `released_bytes`, `evicted` checkpoints, `ms` and the host sample. Logged on each release, and once when nothing more can go |
| `schema=component-cache-v1 event=ram_cache_trimmed` | Qwen3.8-27B and Flash-Next: an explicit `--cache-ram-bytes` exceeds what the host keeps above its reserve after the sessions allocated; reports `requested_bytes` and the granted `capacity_bytes` |
| `schema=component-cache-v1 event=backing_limited reason=host_reserve` | Flash-Next: the cache stopped growing below its budget because the host would keep less than its reserve (default 4 GiB, `--cache-ram-reserve-bytes`) available |
| `schema=component-cache-v1 event=backing_limited reason=commit_reserve` | Windows: the cache stopped growing because the system would keep less than the same reserve below its commit limit: RAM plus page files, at the size those can still grow to. GPU memory counts against that limit, so it can run out while RAM is still free. The cache grows again once memory frees; a larger page file raises the limit. Reports `segment_bytes`, `commit_available_bytes` and `host_reserve_bytes` |
| `schema=component-cache-v1 event=backing_limited reason=host_free_floor` | Flash-Next: state pages stopped growing because host free pages or headroom above the free floor were insufficient, and the pinned host-page fallback was refused too. Names the free floor rather than the pinned check's `host_reserve` |
| `schema=component-cache-v1 event=backing_limited reason=device_heap_reserve` | Flash-Next: the cache stopped growing because registering a segment's pages took the device heap below its 4 GiB dispatch reserve, which would push session and scratch allocations onto managed memory. Hosts that do not charge registered pages to the heap log it only when other allocations shrink the heap during the registration |
| `schema=component-cache-v1 event=option_ignored option=--cache-disk-staging-bytes` | Flash-Next: the staging option is ignored; disk transfers use the internal buffer |
| `schema=component-cache-v1 event=disk_evicted reason=budget` | Startup applied lineage and persisted access ordering to fit a lowered `--cache-disk-bytes` |
| `schema=component-cache-v1 event=disk_evicted reason=metadata` | Startup retired `entries` recovered disk checkpoints to fit the disk metadata allowance; reports `metadata_bytes` and `allowance_bytes` |
| `schema=component-cache-v1 event=disk_evicted reason=max_age` | Startup or an idle tick retired `entries` disk checkpoints older than `--cache-disk-max-age`; reports `max_age_s` |
| `schema=component-cache-v1 event=disk_over_metadata_allowance` | Warning: recovered disk metadata still exceeds the allowance after startup eviction, for example because entries are pinned |
| `schema=component-cache-v1 event=disk_entry_evicted reason=admission` | A disk checkpoint was retired to make room for a write within `--cache-disk-bytes`; reports `tokens`, `checkpoint_id`, `purpose`, `superseded`, `reused` and `payload_bytes` |
| `schema=component-cache-v1 event=disk_entry_evicted reason=metadata` | A disk checkpoint was retired so a publication or recovered entries fit the disk metadata allowance; same fields as `reason=admission` |
| `schema=component-cache-v1 event=disk_entry_evicted reason=max_age` | A disk checkpoint was retired because its last store or restore is older than `--cache-disk-max-age`; same fields as `reason=admission` |
| `schema=component-cache-v1 event=disk_over_budget` | Flash-Next: the directory still exceeds `--cache-disk-bytes` after startup reclamation and eviction; publication is refused until it fits |
| `schema=component-cache-v1 event=staging_waited` | `--cache-ram-bytes off`: a disk capture waited `waited_ms` for queued writes to release the capture backing |
| `schema=component-cache-v1 event=staging_exhausted` | A disk capture found no room in the capture backing after eviction and, with the RAM cache off, after waiting. Reports `tokens`, `staged_bytes`, `held_bytes` (backing captures hold, RAM checkpoints included when the RAM cache is on, without backing given back to the host, lent or retired), `backing_bytes` (the pool staging allocates from: the RAM budget with the RAM cache on, else the disk-only capture backing), `waited_ms`, whether it was an exact `frontier`, `ram` (1 with the RAM cache on) and `ancestor_tokens` (the disk ancestor it inherits chunks from, 0 for none) |
| `schema=component-cache-v1 event=row_storage` | At startup: `mode=shared_pages` when checkpoints keep the session pages that hold their rows, `mode=backing` when rows are copied or borrowed |
| `schema=component-cache-v1 event=acquire` | The reuse a request got: `reuse` (`live`, `ram`, `disk`, `none`), `selected_tokens`, `restored_bytes`, and `remapped_bytes`, the part of them restored by mapping shared pages instead of a copy |
| `schema=component-cache-v1 event=restore_failed` | Restoring the candidate at `tokens` failed with `reason`; the request tries a shallower candidate or prefills from the start |
| `schema=component-cache-v1 event=restore_source_evicted` | Another capture evicted the checkpoint at `tokens` while it was being restored; the restore is kept |
| `schema=component-cache-v1 event=in_pass_unsupported` | The adapter could not take a checkpoint at `tokens` inside a prefill pass (`cached_tokens` is the reused prefix); the pass ends there and the checkpoint is captured after it |
| `schema=component-cache-v1 event=published` | A checkpoint finished disk publication; `checkpoint_id` identifies the capture and `tokens` its boundary |
| `schema=component-cache-v1 event=disk_restore` | A checkpoint was restored from disk: `tokens`, `checkpoint_id`, `bytes`, `pieces` and timings. `filesystem_ms` and `checksum_ms` add up the parallel readers' time, so they can exceed the restore's wall time; `stream_wait_ms` is the restoring thread's wait for copies |
| `schema=component-cache-v1 event=disk_warm` | A request admitted while another prompt prefilled, or while others ran, found its checkpoint only on disk; a worker read its `bytes` into the page cache in `ms`. `skipped=floor` when free pages would drop below the host floor; `skipped=beside` when nothing else waited and the restore copies beside the running requests instead |
| `event=disk_warm_wait` | The request waited `wait_ms` for that read (`read=1`) or for the scheduler to go idle (`read=0`) before restoring |
| `schema=component-cache-v1 event=persistence_refused reason=min_step` | Debug level: a captured checkpoint is too close to an existing publication, as intended by the disk step; includes `checkpoint_id` and `tokens` |
| `schema=component-cache-v1 event=persistence_skipped` | A checkpoint was not queued for writing to disk. `source`: `capture` (a disk capture), `checkpoint` (a RAM checkpoint written through) or `demotion` (a RAM checkpoint demoted under pressure, which is then dropped; adds `checkpoint_id`, except after `pending_full` and `queue_refused`). `reason`: `demotion_pending` (demotions only: another demotion, `pending_checkpoint_id`, still holds its memory for its write), `allocation` or `error` (demotions only: the write's job could not be created), `disk_step` (captures only: another checkpoint landed within its disk step first), `pending_full` (every pending-write slot is taken) or `queue_refused` (the persistence queue declined it: stopped, a duplicate of a queued write, or no room); with `tokens` |
| `schema=component-cache-v1 event=disk_write_awaited` | A cold acquire waited for disk writes that read its slot in place: the deepest-saving write's `tokens`, whether it is a prefix of the prompt (`own`), `writes` (in-place component writes, one per append-row component of each checkpoint), `checkpoints` (the checkpoints awaited), `limit_ms`, `waited_ms` and `outcome`: `published` (at least one awaited checkpoint is on disk), `failed` (none is; also a write that published and was evicted at once), `timeout` (none published within the limit), `cancelled`, `backoff` (skipped after a timeout) or `error` (the wait could not run; a warning with `error`) |
| `schema=component-cache-v1 event=persistence_incomplete` | A queued disk write did not complete: it was superseded, its sources were retired, the write failed, or the queue stopped at shutdown. Reports `checkpoint_id` and `tokens` (0 when the cache no longer tracks the job), plus `reason=retired` when a cold acquire or a state reclaim discarded it before it started because it read the slot's retired rows in place |
| `schema=component-cache-v1 event=persistence_refused reason=allocation` | The disk write's job metadata could not be allocated, for example because metadata filled the byte budget; the reply completes without that checkpoint |
| `schema=component-cache-v1 event=live_frontier_refused reason=allocation` | The live frontier's index record could not be allocated even after reclaiming; the reply completes and the next turn restores from a retained checkpoint, if any, or prefills |
| `schema=component-cache-v1 event=ram_budget_below_context` | Warning at startup: an explicit `--cache-ram-bytes` cannot hold a checkpoint of the whole context, so deeper checkpoints are captured for disk only (see [Component-cache budgets](#component-cache-budgets)). Reports `budget_bytes`, `covered_tokens` (the deepest checkpoint the budget holds), `context_tokens`, `bytes_per_token` (append rows) and `needed_bytes` for the whole context, private states and windows included. `covered_tokens` is an upper bound: it ignores metadata the ledger already charges and assumes one conversation |
| `schema=component-cache-v1 event=retention` | A RAM checkpoint record changed. `action`: 0 admitted, 1 refused, 2 removed, 3 touched; `reason`: 0 captured, 1 byte capacity, 2 record capacity, 3 exact replacement, 4 edited tail, 5 capture failure, 6 cancelled, 7 invalid, 8 explicit, 9 shutdown (`src/runtime/cache/retention.hpp`); with `tokens`, `purpose`, `rank`, `unique_bytes_freed` and `ledger_bytes` |
| `schema=component-cache-v1 event=capture_refused` | A checkpoint capture found no room. `reason` says where it was meant to go: `byte_capacity` (its new payload fit the RAM budget, but RAM had no room after eviction), `over_budget` (its new payload is larger than the RAM budget, so disk only) or `ram_off` (`--cache-ram-bytes off`, disk only). Then `tokens`, `bytes` (the capture's payload), `budget_bytes` (the RAM budget), `site`, `requested_bytes` (what that site asked for) and `ledger_ram_bytes` (RAM the cache had charged); where the provider commits its backing as captures need it (HIP), also `backing_committed_bytes` (backing committed so far), `backing_surrendered_bytes` (the part of it given back to the host under memory pressure, `event=host_pressure_release`, which holds no payload until it is committed again), `backing_lent_bytes` (the part of it sessions borrowed and still map, which holds no payload until they return it), `backing_capacity_bytes` (the payload capacity the backing can grow to: about 90% of the budget, the rest is kept for index and metadata) and `backing_limited` (the reserve that stops it growing now: `host_reserve`, `own_share`, `device_heap_reserve`, or `none`). `byte_capacity` with `ledger_ram_bytes` far below `budget_bytes` and a `backing_limited` reserve means the host, not the budget, ran out: the budget is measured once at startup, while the backing grows only while the host keeps its reserve (`event=backing_limited`). With `backing_limited=none` and `backing_committed_bytes` at `backing_capacity_bytes`, the cache is full, or `backing_lent_bytes` of it is with sessions. `site` is where it stopped: `ram` (no disk fallback: no disk cache, or a grid kept in RAM only), `disk_step` (the disk fallback already holds a checkpoint within its step, so only RAM was refused), `not_persisted` (no disk cache, with `over_budget` or `ram_off` only; the request is not persisted; the runner cannot lend rows to a disk write; or a grid is not the request's disk grid), `metadata` (the disk capture's metadata admission), `pending_full` (the metadata or staging admission found no room while every pending-write slot was taken, so it evicted nothing; defensive, see above), `staging` (staging private states and tails, after eviction and, with the RAM cache off, after waiting) or `other` (any other resource refusal) |
| `event=frontier_capture_refused` | The exact frontier after a reply was not captured. `reason=headroom`: the capture would have left no foreground headroom; otherwise the `reason` and `site` of its `capture_refused`, or the error |
| `schema=component-cache-v1 event=snapshot_skipped` | A request did not keep a checkpoint at `tokens`. `reason`: 0 byte capacity, 1 capture failure (including a refused capture), 2 reservation mismatch; `bytes` is the capture's payload |

Per-request outcomes appear in the completion log and in `usage.gufo`:
`cache_hit`, `cache_miss_reason`, `cache_common_prefix_tokens`,
`cache_checkpoint_tokens`, `cache_restore_bytes`, `cache_restore_ms` (bytes and
milliseconds restored on a hit), `cache_disk_hit` (the restored prefix came
from disk), `cache_snapshot_bytes`, `cache_snapshot_ms` (the KV snapshot this
request's retained prefix occupies and the time to snapshot it, also reported
when a stop or cancel path retains the prefix), `cache_disk_queued_bytes`,
`cache_disk_enqueue_ms` (snapshot bytes handed to disk publication and their
enqueue time),
`shared_prefix_wait_ms` (time spent waiting for a concurrent request, part of
`queue_ms`), plus
`prompt_n` (newly processed) and `cache_n` (reused) in the llama.cpp-compatible
`timings` object. Miss reasons are `no_checkpoint`,
`no_compatible_boundary` and `disabled`. Flash-Next reports
`no_checkpoint` when no
stored prompt shares a token with the request and `no_compatible_boundary`
when one does but no restorable boundary covers it;
`cache_common_prefix_tokens` is then the longest agreement and
`cache_checkpoint_tokens` the deepest compatible boundary.

`usage.gufo.component_cache.global_persistence.dropped_demotions` counts the
checkpoints evicted from RAM since startup that were lost instead of written to
disk: those `persistence_skipped source=demotion` logs, and demotions whose
queued write did not complete (`persistence_incomplete`). The queue's own
`skipped_jobs`, `coalesced_jobs`, `superseded_jobs` and `failed_jobs` can count
the same demotion. Generated checkpoints that no request used are dropped by
design and not counted. `usage.gufo.component_cache` adds `remapped_bytes` (restored bytes that took
no copy) and `shared_payload_bytes` (captured bytes that share their session's
pages, part of `borrowed_capacity_bytes`).

Flash-Next also reports `usage.gufo.component_cache.captured_checkpoint_ids`.
Match these request-local IDs to `checkpoint_id` in publication/refusal logs:
an earlier request's asynchronous write may finish after the current response.
IDs belong to one server lifetime; correlate each restart separately.

Reading them:

- `cache_n` growing turn over turn while `prompt_n` stays flat is healthy
  reuse.
- Concurrent requests with a shared prefix: one has `shared_prefix_wait_ms`
  zero and prefills the prefix; the others wait, then report the prefix in
  `cache_n` and only their own tail in `prompt_n`. With `--log-level debug`,
  `event=shared_prefix_wait` and `event=shared_prefix_ready` name the leader
  and position.
- `cache_n` **pinned** at the same value while `prompt_n` grows every turn is a
  checkpoint that stopped advancing.
- A large `cache_common_prefix_tokens` on a miss means a long prefix agreed and
  could not be resumed from: a mid-history edit, or an evicted checkpoint.

### Cache events (`--cache-events`)

`src/runtime/cache/checkpoint_events.hpp` keeps the listing and event ring
behind the experimental `GET /cache` and `GET /cache/events` routes
(`src/serving/api/router/src/cache_events.rs`). Off by default: without the option
no source exists, and each cache pays one null pointer in `Events`.

- **Producers.** RAM: `RetentionPolicy` admissions, removals and touches
  (`RetentionEvent::admitted` carries the checkpoint during `Emit`). Disk:
  `DiskCatalog`'s observer (`SetObserver`), called when a publication is
  tracked (after recovery, `SetObserver` replays every tracked record), when
  one is evicted, expires, is replaced or turns invalid, and when it is
  touched. Both run under the cache's serialization; the disk tier is
  reported per catalog record, including partitions the index has not
  loaded.
- **Content id.** `SHA-256("gufo-cache-id-v1" ‖ P ‖ boundary ‖ input ‖
  purpose)` truncated to 16 bytes, where `P = SHA-256("gufo-cache-prefix-v1" ‖
  key ‖ partition ‖ tokens)`: the same terms `PrefixIndex::HasDurableCopy`
  matches across tiers. `CheckpointId` differs between a RAM capture, its
  disk-only twin and a disk restore recaptured into RAM; the content id
  does not. The 32-byte key is `cache-events.key` in the disk directory, or
  random per process without a disk cache.
- **Parents.** At first store, one pass over the tokens takes the prefix
  digest at every depth another content of the partition ends; the deepest
  match with the child's input identity at that depth becomes the parent, so
  an image after the parent's boundary does not matter and a different one
  before it does. A capture tells the reporter those identities
  (`Events::Describe`, the latest 64 captures with inputs), because
  checkpoints and manifests keep only the identity at their own boundary.
  A disk record replayed at startup has no others: its parent then needs the
  same identity or none, so it may be a shallower ancestor. Removing
  a content from every tier hands its children its own parent. The log keeps
  the last 256 to 512 contents that left as links between the others, so a
  content that returns (an exact replacement, a demotion written to disk
  after the RAM record went) takes its children back; its
  `CheckpointStored` lists them as `child_ids`, one event for the whole
  change. An exact replacement under another purpose has another id and
  takes the children over the same way, once the old one has left every tier.
  A prefix first stored after its
  extensions is not linked to them: the log keeps no tokens, and finding
  them would mean hashing every longer content again. `SetObserver` replays
  the disk tier by increasing token count, so parents precede children.
- **Cost.** Producers run under the cache's serialization. They hash the
  checkpoint's tokens once (SHA-256: 0.18 ms for a 100K-token store with 32
  candidate parents on Strix Halo), then take the log's mutex to append; the
  parent search is O(contents of the partition). Storing a content that
  returns reads every content once to find its children, and one removal in
  256 reads every content once to forget the oldest that left (with 4096
  contents, 0.05 ms for the first and 0.15 ms for the second).
  Subscribers copy at most 256 events per lock and encode them on their own
  thread. The ring holds 4096 events, each with 16 bytes per id in
  `child_ids`: a checkpoint with 256 children that keeps being replaced fills
  it with 8 MB of ids, one with 4096 children with 134 MB. `min(4, max_connections - 1)`
  subscribers at most.
- **Stalled subscribers.** The transport fails any response whose client
  accepts no bytes for 120 s once the socket buffers are full
  (`TrackedStream` in `src/protocol/http_server`,
  `GufoHttpServerConfig::write_stall_timeout_ms`); the stream's next write then
  returns false and frees its slot. The deadline is the same for every
  response and restarts on any progress. It starts only when the buffers are
  full: megabytes on Linux loopback, thousands of events. While the cache is
  quiet, only heartbeats fill them, so a client that stopped reading keeps
  its slot for much longer.
- **Listing.** A fold of every event up to `sequence`, plus `last_used_at`
  stamps (RAM: wall clock at admission or touch, kept in the log, not in
  the retention record; disk: the catalog's persisted stamp).

## Verifying changes

- `tests/functional/` covers rotation through independent conversations, a long
  history interrupted by tiny side requests, edits/rewind, advancing boundaries,
  cancellation and disk restart. Uncached controls check the answers; CPU tests
  exercise byte and record pressure without loading models.
- `tests/functional/continuation.py` covers cancellation, reasoning replay,
  images and restart persistence against a live server. After a restart,
  greedy and exact restores must reproduce their output; sampled restores may
  re-prefill less than one disk step. After each `text-cancel` case it waits up
  to 10 s for the accepted disk writes to end and fails if they do not: a full
  write queue may drop the oldest waiting checkpoint for another
  conversation's. The other groups do not wait, so that `disk-spacing` still
  meets a busy queue.
- `tests/functional/cache_disk_spacing.py`, part of the `cache` suite, checks
  disk checkpoint spacing for a growing conversation, the restore after
  restart, and that a learned branch boundary is still written.
- `tests/functional/cache_concurrency.py` (`cache-concurrency`) sends
  identical prompts, shared-system fan-out with short and long tasks, short or
  no shared prefixes, a retained conversation beside a newcomer and a
  cancelled leader at once, checking waits, prefill work and uncached answers.
  `tests/serving/text/text_generation_scheduler_test.cpp` covers the same cases, plus
  runners without snapshots, without loading a model.
- `tests/serving/text/component_text_cache_test.cpp` and `tests/runtime/cache/` cover
  retention, admission, eviction and persistence without loading a model.
