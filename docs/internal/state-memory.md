# State memory

Session state that grows with the context (K/V rows and the like) keeps one
device address for its full size but takes physical memory only for the rows
it writes. This page explains how that works and the rules for code that uses
it. The package is `src/runtime/mem` (HIP-free) with its HIP backend in
`src/runtime/hip/state_*`; extensions reach both through
`gufo/ext/experimental/state_memory.hpp`.

## Regions

A **region** (`mem::Region`) is one buffer, reserved as a virtual address range
for its whole size and split into equal **segments** that grow from their first
row: one segment for a K/V buffer per layer, or one per plane, layer (and head)
for a layer-major buffer such as Qwen 27B's. `Ensure(rows)` maps 2 MiB pages so
rows `[0, rows)` of every segment are backed; `MapAhead(rows)` asks the page
pool's thread to do the same in the background. The address never changes, so
captured graphs and kernel arguments stay valid and growth copies nothing.

Rules for a model using regions:

- Call `Ensure` before every write, at one choke point per model, cache
  restores included. A restore that skips it faults the GPU.
- Back a tile of rows past the frontier (the models use 2,048): attention reads
  are tile-rounded.
- Map a prompt pass and more ahead with `MapAhead` (the models use 8,192 rows),
  so the scheduler normally finds its rows mapped and makes no HIP call.
- Never destroy a region beside running GPU work: unmapping waits for every
  queue on the device. Regions end with their sessions.

Without virtual memory management (`hipDeviceAttributeVirtualMemoryManagementSupported`),
a region allocates its full size with `hipMalloc`, zeroed like new pages, and
`Ensure` only checks bounds.

### Windows

On Windows, device pages come from the dedicated carve-out, not from host RAM
(`platform::DevicePagesUseHostMemory` is false). Regions are demand-mapped all
the same, with five differences:

- What sessions were promised is held back from host budgets only past the free
  bytes of the carve-out (`StateLedger::HostOutstandingBytes`).
- The pool creates no pages ahead at load, so loading takes only the memory
  that weights and fixed state need. A page costs 3 us to create and 128 us to
  map (medians); device memory has no compaction to avoid.
- `MapAhead` does nothing, so `Ensure` maps every page on the model's thread.
  HIP maps a page and uploads a kernel's code, at its first launch, through one
  internal queue under different locks. When two threads did both at once, the
  device was lost (`platform::CanMapPagesBesideLaunches`). A thread that runs
  kernels beside the model's must load them before the first request, as
  `hip::LoadSnapshotCopy` does for captures.
- Pages can't be exported, so the RAM cache keeps pinned host pages, and
  checkpoints copy rows instead of sharing them. HIP takes twice the bytes of
  such pages off the device heap's free figure.
- The HIP runtime keeps every device address in one range, 256 GiB by default,
  and faults when a reservation no longer fits. Gufo widens it to 4 TiB before
  the runtime loads (`platform::WidenGpuAddressRange`), which takes no memory.

Measured with Qwen4 35B-A3B (UD-Q4_K_XL, DFlash2) at 1,048,576 tokens, load
takes 28.4 GiB of GPU memory with one session, 31.1 GiB with four and 35.1 GiB
with eight. With full-size allocations, one session took 49.4 GiB and three
didn't fit. The speed of a lone request didn't change.

## Declaring session state

A model declares the state one session holds (`mem::StateDeclaration`,
`gufo/ext/state.hpp`) and the core allocates it (`mem::SessionState`). Each
buffer has a **kind**:

| Kind | Holds | Memory |
| --- | --- | --- |
| `kContext` | K/V, compressed K/V, MTP K/V, depth-sized scratch | A region charged to the session's account, `tokens_per_row` tokens per row |
| `kWhole` | Small row buffers checkpoints share (Flash-Next pooled keys) | A region backed whole at creation |
| `kFixed` | Recurrent and convolution state, control blocks, draft rows | A zeroed `hip::AllocateDevice` allocation |

The declaration's margin is the account's: the tokens the model backs past
its frontier. The same declaration gives the runner's claim, so the bytes a
claim counts cannot drift from what a session allocates. With demand mapping,
`Bytes(StateBytes::kPages)` includes the pages backed at creation in
`per_request_state_bytes`. Only the growing regions contribute to
`demand_mapped_state_bytes`, measured by `ContextBytes(StateBytes::kPages)`.
Fixed device allocations count at their declared size.

What a declaration leaves to the model: state it allocates lazily or swaps
(Flash-Next rollback rows, Qwen 27B's two recurrent buffers), whose bytes the model adds to its
claim, and every `Ensure`, `MapAhead`, `PrepareWrite` and `Restore` call,
which stay at the model's write choke point.

## Page pool

One pool per device (`mem::PagePool`) creates the pages, never frees them while
serving, and maps ahead for regions. When regions are reserved, the pool
creates up to 8 GiB of pages ahead (the expected working set, at load, before
memory fragments), then keeps 256-512 free pages. It never holds more free
pages than regions may still map.

Creating a 2 MiB page with a few GiB free forces compaction, and compaction
that touches GPU-visible pages evicts all of the process's GPU queues. So
while serving, the pool makes pages only from free 2 MiB blocks
(`/proc/buddyinfo`) above the **free floor** (see the RAM cache section).
Below it, it borrows pages from the RAM cache first. It makes pages by reclaim
only for the warm-up at load or when there is nothing to borrow and writers
would otherwise make them on their own threads, and never while
`MemAvailable` is below the **background floor** (one sixteenth of RAM,
4-8 GiB). Warm-up pages beyond the 512 free pages need twice the free floor
from free blocks; past that they come from reclaim.

`MemAvailable` counts the page cache, which may hold files still in use. For
ten minutes after it first makes a page by reclaim, the pool checks every
250 ms how much evicted file cache the host has read back
(`workingset_refault_file` in `/proc/vmstat`). Once that reaches a quarter of
what it reclaimed (at least 32 MiB, at most 512 MiB), it stops reclaiming for
60 s and gives the pages it reclaimed beyond the 512 free pages back to the
host. Cache no one reads again, such as a file read once before load, stays
evicted and its pages stay in the pool.

A pool below 256 free pages with no free block, no page to borrow and no room
to reclaim is **starved** (`PagePoolStats::starved`): it retries every 250 ms,
and writers make pages on their own threads.

Sessions that do not share a cap keep every page they mapped, also those only
an older, longer conversation used. On a short host many of those pages are
the RAM cache's, **lent** to the session (see [below](#ram-cache-on-state-pages)):
after five 150K-token prompts, Flash-Next sessions held 7.2 GB of an 8 GiB
cache, and later 15K-token conversations found no room for a checkpoint
(#2351). So the idle scheduler returns pages past each live frontier, by the
rules of the first step of a [reclaim](#shared-session-state): a session
without a live frontier keeps its pages, and so do rows a disk write still
reads. No conversation is lost.

- While the pool is starved, all of them go.
- While any cache page is lent, those past the 8,192 rows sessions map ahead
  go. A normal turn stays within them, so it has nothing to unmap or map again.

Lent pages return to the cache, the others to the pool.
`event=session_tails_released` logs the bytes, sessions and time.

A page recycled from a released region is zeroed before reuse, as new pages
are: tile reads masked past a frontier must never meet NaN patterns. On Windows
every page is zeroed, new ones too: the HIP runtime keeps some 64 MB of released
memory and hands it out again with its old bytes
(`platform::NewDevicePagesAreZero()`). A clear takes 0.04 ms for one page and
3.5 ms for 700 MB.

## Ledger

The **state ledger** (`mem::StateLedger`) counts bytes **promised** to regions
at their full size, bytes **mapped**, and pages **pooled**. The **outstanding**
bytes are promised minus mapped minus pooled. Every capacity decision that reads
free memory subtracts them: `mem::MemGetInfo` replaces `hipMemGetInfo`, and the
host snapshot budget (`ext::HostMemorySample::outstanding`) and admission
queries (`mem::LessOutstanding`) leave them out. Budgets therefore see the
memory they saw when sessions allocated their whole context at creation: the
RAM cache grant, admission, snapshot slots and copy widths are unchanged, the
unwritten rows stay free for the kernel, and no other owner can take memory a
session may still grow into.

Logging the device's raw usage keeps `hipMemGetInfo`. The load log reports the
ledger as `state_reserved_mib`, `state_mapped_mib`, `state_pooled_mib` and
`state_outstanding_mib`.

## RAM cache on state pages

The RAM cache keeps its payloads in pool pages, not in pinned host memory
(`mem::LendableRange`, `src/runtime/hip/state_lendable_range.cpp`). Each page is
mapped for the GPU, exported as a dma-buf and mapped for the CPU at the same
address, so one pointer serves memcpy, kernels and copies. As of November 2026
on gfx1151, the CPU reads these pages at 28 GB/s and writes at 26 GB/s (as
malloc memory), and GPU copies into them run at 107 GB/s, against 51 GB/s for
registered host pages. Each page is faulted in for the CPU when it is
committed: the driver fills page tables on fault, and a first touch on a
capture path cost up to 10 ms.

The cache's **own grant** is what it would get without borrowing. On top of
it, the cache may **borrow** the outstanding state, up to its cap. The cache
commits 2 GiB while loading and then grows as captures need it, as before.
When the host cannot back borrowed state pages at load, the cache still
loads: if it committed less than its prepared reserve it logs one
`event=backing_deferred` warning, and a later capture grows the backing once
host memory frees. A segment takes
state pages only from free 2 MiB blocks (`/proc/buddyinfo`) above the
**free floor** (`mem::HostFreeFloorBytes()`: the background floor plus
`max(4 GiB, HostReserveBytes())`), so no cache page is made by compaction;
while serving, `mem::HostFreeBytes()` and
`mem::CanCreatePagesWithoutReclaim()` enforce that. A segment that cannot
take state pages that way takes pinned host pages instead, within the cache's
own grant, as before: page cache left by other files can hold free pages
below the floor for a whole run, and the cache must still grow as far as
without state pages; the refusal is then reported with reason
`host_free_floor`, not the pinned check's `host_reserve`. Only state pages
are lent. When a region needs pages and
none can be made that way, the pool thread **lends** whole free cache pages to
it instead: it evicts checkpoints by the cache's pressure order until enough
2 MiB pages are free, then maps them into the region (cleared first). It
skips the checkpoints an in-flight RAM restore found: the restore pins their
pages, so evicting them frees nothing and costs the restore (#1432). It also
skips those whose payloads all sit where sessions cannot get them: in pinned
segments, or in [shared pages](#shared-pages) a session still maps, as those of
its own live conversation. When nothing is lendable it evicts nothing. Before,
a pool below its low watermark emptied the cache every 250 ms without gaining a
page, and each new checkpoint went with it (#2351). The cache keeps its own
mapping of a lent page, unused, and the page returns to it when the region
releases it. Lending is a map: it never unmaps (which waits
for the device), unregisters (about 100 ms per 128 MiB, with a device drain)
or creates a page under pressure.

The free floor is about free pages, not `MemAvailable`, which also counts page
cache. As of November 2026, in scenario B (four Flash-Next agents with the disk
tier), the disk tier's writes took 7-8 GB of free pages as page cache in the
first round. With the cache filled down to `MemAvailable` minus the background
floor, free pages fell to 2-9 GB. Creating 2 MiB pages then compacted, and the
kernel's page migration evicted the GPU queues for 1-6.5 s per run. With the
free floor, free pages stayed at 10-13 GB and the queues lost 3 ms.

Borrowed bytes stand for the promise they cover, so the ledger does not count
them as outstanding a second time: every other budget sees what it saw before
the cache borrowed. Pages within the own grant count as ordinary usage, as
before.

The load log reports `borrowable_bytes`, `usable_borrow_bytes` and
`own_grant_bytes` on the cache's `configured` event and `backing=state_pages`
on `backing_prepared`. Without
virtual memory management, exportable pages or a CPU reservation of the range
(Windows has no exportable pages), the cache keeps pinned host pages and does
not borrow.

It also does not borrow where the GPU heap is smaller than host memory less
its background floor (`mem::HeapCoversHost`). State pages are charged to that
heap (on Linux, the `amdgpu.gttsize` limit) and pinned host pages are not.
With a 100 GiB limit on a 128 GiB host, borrowing took 2 GiB at load and grew
the cache until Flash-Next's graph instantiation ran out of heap (18 MB free);
the same host on main kept 14 GB free. Install's
[memory settings](../install/host.md#memory-settings) set the limit to cover RAM.

## Shared pages

Rows that grow with the context are append-only: once written, a row never
changes. A page full of written rows can therefore serve several users at
once (`mem::SharedPage`, `src/runtime/hip/state_shared_page.hpp`):

- the session that wrote it, which keeps appending to the last page;
- the RAM cache, which retains the rows for a checkpoint;
- other sessions that restore that checkpoint.

**The checkpoint keeps the page, not a copy.** When a capture retains rows
that live in a region, the cache maps their page a second time in the
**park** (`mem::PagePark`), an address range of its own, and the checkpoint's
payload points there. The capture copies nothing and commits no cache
backing; the ledger charges the payload to the cache budget as it charges a
copy. The park address stays valid whatever the session does next, so these
rows need no borrow, guard or preservation copy.

**A session takes a page of its own only when it writes shared rows.**
Before every write the model calls
`Region::PrepareWrite(first_row, end_row, kept_rows)`. With no shared page in
the region it costs one atomic read. Otherwise each page of those rows that
someone else uses is replaced: by a copy when it holds rows the session still
needs (the rows before an append or a rewind; every row when rewriting in
place), by a cleared page otherwise. The copy and the clear run in
`Region::SettleRemaps`, after the [remap barrier](#remapped-addresses).

**A restore maps the pages.** `Adapter::BeginSharedRestore` gets the park
addresses of the checkpoint's chunks. For every page they fill completely,
`Region::Restore(plan)` maps that page into the session; the cache loads only
the rest (the page the checkpoint ends in, tails, private state). Pages the
session already maps stay as they are.

**A session given to another conversation copies nothing.** It keeps the old
conversation's shared pages mapped past what the new one writes, as it keeps
its own pages, and replaces them page by page as its writes reach them. If
the old conversation returns to that session, its restore finds most pages in
place.

Rules:

- Call `PrepareWrite` at the choke point where you call `Ensure`, with the
  rows the write covers and the rows it keeps. A missing call lets a write
  land in a page a checkpoint still reads.
- Call `Restore` before a cache restore loads rows, with an empty plan when
  there is nothing to map: it releases the pages the loads would overwrite.
- After `PrepareWrite` or `Restore` on every region of the write or the
  restore, call `SettleRemaps` once, before the device uses those rows. It
  costs two atomic reads when no page was remapped and no copy, or alias of
  one, is left to run or unmap.
- All three unmap pages or wait for the device: call them on the thread that
  runs the model, between its launches. Mapping never waits.
- A released park address keeps its mapping until `PagePark::Sweep`, which
  the cache calls before prefill steps and while idle
  (`ComponentCacheResources::settle`).
- A region shares pages when each page belongs to one segment (it has one
  segment, or its segments start on a page), for an adapter that sets
  `Capabilities::shared_restore`. A payload is shared only when it lies
  within one page. Everything else is copied or borrowed as before.

The state ledger counts a shared page once: as mapped while any session maps
it, else as cache memory while a checkpoint holds it. A session's account is
charged for every page it maps, shared or not.

Pages are shared where the cache may hold device pages
(`StateLedger::LendingEnabled()`: demand-mapped regions and a GPU heap that
covers host memory). Elsewhere the park does not exist and rows are copied or
borrowed as before.

Measured on gfx1151 in November 2026 (`hipMemMap`, `hipMemSetAccess` and
`hipMemUnmap` on 2 MiB pages; evidence in
[state-memory-shared-pages](state-memory-shared-pages.md)):

| | Cost |
| --- | --- |
| Map a page a second time | 2.1-2.6 us idle, 18-21 us beside running kernels; never waits |
| Make a mapped range accessible (mandatory) | 2.9 us per page, one call per range |
| Unmap a range, idle | 1.2 us per page in one call |
| Unmap, one call per page, beside running kernels | 1.3-2.3 s per page |
| Read through a second mapping | same bandwidth as the first |

The cost is per page handle, not per byte, and threads do not help (two to
eight threads mapped no faster than one).

## Remapped addresses

`hipMemUnmap` followed by `hipMemMap` with another page returns at once, but
the device keeps the translation it cached for an address it has used.
Kernels, runtime copies and copy-engine copies through that address go on
reading and writing the **old** page, with no error, until the device has
been idle for a moment. Measured on gfx1151 in November 2026
(ROCm 10.1, Linux 7.3.3, `amdgpu` with the MES scheduler; probes and logs in
[state-memory-shared-pages](state-memory-shared-pages.md)):

| After the remap | Addresses that reach the new page |
| --- | --- |
| Used at once | 15% (44 of 300 batches) |
| Device idle 100 us first | 300 of 300; 3,000 of 3,000 at 150 us |
| Copy engine, device idle 200 us first | 400 of 400 (28 of 30 at 100 us) |
| Another thread runs kernels back to back | still the old page after 200 ms |

A second unmap, an access change, `hipDeviceSynchronize`, a busy kernel, or
freeing and reserving the address change nothing. An idle moment between the
last use and the unmap works as well as one after the remap.

The cause is the kernel driver. Where the GPU sees all of its memory, as on
Strix Halo, `amdgpu` updates compute page tables with the CPU and, before
Linux commit `566ed98e48be` (7.4-rc3), invalidates no TLB after an unmap. So
the idle moment helps only while no other process uses the GPU. Freeing or
allocating a 4 MiB block goes through the driver and flushes the process's
translations, quiet or beside a busy process. An address that never had a
mapping can be mapped and used at once. The measurements are in
[Another process keeps the GPU busy](state-memory-shared-pages.md#another-process-keeps-the-gpu-busy).

So an address that loses a mapping is **dirty** until its translations are
flushed, and memory mapped at a dirty address needs the **remap barrier**
(`mem::RemapBarrier::Settle`, `src/runtime/mem/remap_barrier.hpp`) before the device
uses it: wait for the device's work, then flush the translations
(`mem::FlushTranslations`, `src/runtime/hip/remap_barrier_device.hpp`: it frees
the 4 MiB block it allocated last time and allocates the next). The flush
needs no idle time before it, so the barrier keeps none; without a flush
installed (the CPU tests) it keeps the device idle for 400 us instead. Every
address unmapped before the barrier began is clean afterwards.

When the flush fails three times, 1 ms apart, the barrier fails: nothing it
covers becomes clean, and the next barrier tries again. What needed it fails
too and leaves nothing the device could use:

- `Region::Ensure` gives back the pages it mapped at dirty addresses and the
  recycled pages it could not clear.
- `Region::SettleRemaps` runs none of the queued copies and clears. They wait
  for the next barrier that succeeds, since other regions' threads queue
  some of them. A region that unmaps pages drops the copies and clears into
  them, also those a running `SettleRemaps` holds: it waits only for those
  that call launched already.
- Creating a region, mapping pass scratch and growing the expert stream
  store fail; a cache capture fails without evicting anything. At teardown
  the expert stream store keeps its address ranges reserved. The store
  tries the barrier again 100 ms after a failure, twice as long after each
  further one, up to 10 s, and serves misses without growing until then or
  until a barrier elsewhere succeeds.

Other failures leave nothing behind either:

- A `Region::Ensure` that fails partway (the session's budget, the page
  pool, a map, an access change or a clear) gives back every page it mapped
  that the device may not use yet: one without access, at a dirty address
  or not cleared. The next call maps it again. `Restore` and `PrepareWrite`
  give back the pages whose map or access change failed.
- A copy or clear that fails is given up, and the next `SettleRemaps` of
  the thread that queued it fails, whichever call ran it: another thread's,
  or one within a map or a write that needs only the barrier
  (`PagePool::SettleBarrier`) and reports nothing else.
- A scratch address whose unmap the driver refuses is not handed out again
  until a later `SettleRemaps` that runs work, or a write that gives back
  its scratch addresses, unmaps it. The page it maps returns to the pool
  only then, even when nothing else holds it; giving free pages back to the
  host tries that unmap first. Until then the ledger counts that page as
  neither mapped nor pooled: no region can take it, so it does not lower
  the outstanding bytes. An address the driver says has nothing
  mapped any more, after it refused a run partway, is free again.

The model's write or restore then fails its request, and the scheduler drops
that session's state.

- Regions, the park and the cache's lendable range stamp each address once
  its unmap has returned (`RemapBarrier::Stamp`; a barrier that began before
  may have flushed before the page tables changed) and ask
  `RemapBarrier::Clean` before mapping there again. A clean address costs
  nothing.
- `Region::Ensure` runs the barrier itself when it maps a dirty address (a
  session that was trimmed and grows again). The page pool's thread never
  maps a dirty address: it leaves it to the writer.
- `PrepareWrite` and `Restore` remap many pages in many regions. They leave
  the barrier, and the copies and clears that must follow it, to one
  `Region::SettleRemaps` call per write or restore.
- The park uses an address again once it is clean. Out of clean addresses,
  or at a new chunk of them, it runs the barrier itself before it returns
  the page: the cache reads a payload on other threads too (a disk write's
  staging copy, a restore by copy), with no barrier of their own.
- The driver may hand an address range given back to the next reservation
  in the process. Every range that pages are mapped into by hand is
  reserved and given back through `mem::ReserveAddresses` and
  `mem::FreeAddresses` (`src/runtime/hip/address_space.hpp`), under one stamp
  for the process that only rises. A region reserved before a barrier ran
  since runs one itself, and a scratch arena and the expert stream store do
  before they map their first pages; the lendable range and the park note a
  remap for what they map there.
- Pass scratch (`ScratchArena::MapTransient`) runs the barrier itself.
  Releasing the old page does not help: without the barrier, 50 of 50
  writes through the address reached the page the driver had already
  freed.
- Threads that submit device work on their own (transfer streams, the copy
  engine, the page pool's clears) bracket it with `RemapBarrier::Enter` and
  `Leave`. A barrier waits for open brackets and holds new ones back, for at
  most 25 ms. Device work it cannot see (another model's thread in the same
  process) is detected only while it still runs at the barrier's second wait
  for the device; `event=remap_barrier` at shutdown counts the barriers that
  gave up as `unquiet`, and those that failed on their flush as `unflushed`.
- The hold starts before the unmaps (`RemapBarrier::Hold`): an unmap waits
  for device work in flight, and a disk write's copies beside a request that
  replaced one page per buffer stalled that request for 290 ms. Holds belong
  to their thread and count: the thread's `SettleRemaps` ends them, another
  thread's barrier does not. A thread that holds itself waits for another
  thread's barrier, not for its hold. Up to 64 threads hold at once: another
  thread's first hold waits until one of theirs ends or runs out, so a hold
  never allocates.

The threads of one process share a device's page pool and its 64 scratch
addresses (the second mapping a copy reads its source through): the thread
that runs the model, drafters included, the cache's restore beside decoders
and its captures. Only the first asks for scratch addresses. Gufo processes
side by side each have their own pool. A write queues its copies and clears
only once the device may reach their pages, so another thread's
`SettleRemaps` may run them at once. While one thread's `SettleRemaps` runs
copies, another thread's call waits for it only when that call may run work
the other thread queued, a remap is pending or a scratch address waits to
be unmapped. A write short of scratch addresses runs the queued copies,
which frees theirs, and waits for other threads to give theirs back or
queue them, settling again for those queued: 250 ms in all for the write,
not counting a wait for another thread's settle in each run's first one.
A later settle counts: it waits for another thread's only while that time
lasts and some address is free to take instead, otherwise to the end. Then
it goes on in shorter runs with the addresses free, and fails only when
none is, as when the barrier fails. Each scratch address whose unmap the
driver refused makes copy runs one page shorter, also within the write. A
map, a park or a cache capture that needs only the barrier runs only the
barrier, none of the queued work.

As of November 2026, a barrier takes about 0.16 ms on gfx1151 with every
decoder paused, most of it the flush
([measured](state-memory-shared-pages.md#another-process-keeps-the-gpu-busy)).
One runs per restore that maps or drops pages, per write that replaces shared
pages (the first pass of a request that takes over a session, then once per
page the session crosses), per wide prefill pass and per `Ensure` over dirty
addresses. The rotation run of the evidence page, with the idle time alone,
ran 29 in 12 requests, 11.7 ms in all.

> **Warning:** check a remapped address with a kernel. A `hipMemcpy` read
> can disagree with what kernels see through the same address.

## Shared session state

When the configured sessions do not all fit at full context, they may share
the memory of those that do (#715). A runner reports the demand-mapped part
of a session (`TextRunnerResourceClaim::demand_mapped_state_bytes`), and
`mem::FitSessions` decides at load:

- every session fits at full context: nothing changes;
- the fixed state of every session plus one full context's demand-mapped
  state fits (`sessions × fixed_bytes + demand_bytes ≤ capacity`): the
  sessions **share** `max(full_sessions × session_bytes − sessions ×
  fixed_bytes, demand_bytes)` of demand-mapped state (the **shared state**),
  leaving the fractional headroom beyond `full_sessions` untouched whenever
  `full_sessions × session_bytes − sessions × fixed_bytes` already covers one
  full context, and dipping into it only enough to grant one full context
  otherwise;
- otherwise the load is refused, as before.

Without `--sessions`, the server opens the number the model's provider names
(`TextProvider::default_sessions`), or as many as pass this check, down to one
(`mem::FitAutomaticSessions`). Only demand-mapped sessions count, since others
would take their full size at load. Sessions no one asked for leave the RAM
cache its room: they share the capacity less the cache's budget, but never less
than one full context (`mem::CapacityBeside`). On Windows, where the cache
can't borrow unwritten state, all sessions that share leave it.

A model that streams its experts keeps all of them in memory where one session
could. More sessions share what is left beside the experts
(`expert_stream::Store::FullGrantBytes`) and the RAM cache, or fewer sessions
open. Each expert left out would be read from disk whenever a token needs it,
which slows a lone request too. NemoChonk Nano, with 128 GB of memory on Windows
and four sessions at 1,048,576 tokens, kept 8,378 of its 14,336 experts before
this rule: a long prompt took 1.6 times as long.

The ledger's **promise cap** is set to the shared state, so every other
budget (the RAM cache grant, snapshots, scratch, copy widths) sees the
remaining headroom (the same memory as with `full_sessions` full-context
sessions whenever that less every session's fixed state already covers one
full context, or `capacity` less all fixed state and one full context
otherwise).

Each session has a **state account** (`mem::StateAccount`) that groups its
regions and charges their pages to the shared state: the larger of its
**need** (tokens it may write) and its mapped pages. Sessions together never
charge more than the shared state; a region maps a page only if its account
can charge it, and map-ahead stops at the need.

Loading backs each session's first 2,048 tokens (`StateAccount::Back`), so its
first request maps no pages. On Windows that had cost each session's first
request 5-10 ms.

The scheduler drives it:

1. **Admission.** A request reserves its prompt plus up to 8,192 generated
   tokens (`mem::StateReservation`) before it takes a session; the session it
   lands on claims them from the reservation, before a restore writes rows.
2. **Reclaim.** When short, `ComponentTextCache::ReclaimState` first unmaps
   pages past each session's need (map-ahead, an older and longer
   conversation), then drops idle sessions' live frontiers, cheapest to lose
   first (cold admission's order) and never the one a new request continues.
   Dropping takes the slot through cold reassignment, which copies rows that
   RAM checkpoints still borrow before they are unmapped; pages a checkpoint
   shares stay with it and are not copied. A session without a
   live frontier may still lend rows past its need, so only busy sessions and
   those with a frontier lose tails without reassignment. Unmapping waits for
   the device, so this runs on the scheduler thread between work units.
   Disk writes come first: a disk capture the RAM cache could not stage reads
   the session's rows in place until it is written. Reclaim never trims a
   session below such a write (a later piece would read pages mapped again,
   zeroed), and drops a frontier that a write still reads last: dropping it
   fails the write, and with it the checkpoint that brings the conversation
   back. Admission keeps that frontier for up to 30 s from its capture
   (`ComponentTextCache::kStateWriteWait`) and retries once the write has
   published; a decoding request does not wait for one. `event=state_reclaimed`
   reports `deferred_writes` and `dropped_writes`.
3. **Queue.** A request that still does not fit waits, in arrival order (a
   later one never passes the oldest), until its deadline; state frees as
   requests end. The log shows `event=state_wait` and `state_wait_end`.
4. **Decode.** A decoding request claims 8,192 more tokens when fewer than 1,024
   of its claim remain, up to its token limit, and 4,096 or 2,048 when that no
   longer fits: a request may end before they run out. When not even those fit,
   the most recently admitted request that still holds rows **parks**
   (`state_parked`) and pauses (`state_paused`), so the older ones go on. When
   the short one is itself the newest, it only pauses, and keeps its rows until
   an older one needs the room. Paused requests take the state that frees before
   new requests do, oldest first (`state_resumed`).
5. **Park.** `ComponentTextCache::Lease::Park` copies the request's K/V rows to
   the RAM cache's backing, dropping the least valuable checkpoints for room,
   then releases its pages and its claim. State outside regions (recurrent
   state, draft rows, sampler) stays in place. On resuming, the rows are backed
   and copied back, and the request continues with the same tokens: nothing is
   computed again. `event=state_saved` and `state_loaded` report the bytes and
   the time.
6. **Preempt.** Where the rows do not fit in the RAM cache (or it is off, or
   the session is mirrored on a second machine), a request pauses instead.
   Once every running request is paused, none can free state, and the most
   recently admitted stops with 503 `memory_pressure` (retryable).
7. **Refuse.** A prompt the shared state never holds is refused at submit
   with 507 `insufficient_memory_permanent`; `/props` reports
   `max_prompt_tokens`, and a request's token limit ends where the shared
   state ends, as at the context.

### Pressure from other processes

The steps above share memory between sessions. Another process can still take
the host's memory while Gufo serves (#932). Gufo reacts to MemAvailable itself,
not to the state it promised sessions. Releasing a page the cache borrowed from
that promise raises the promise as much as MemAvailable, so only real memory
shows what a release achieved.

- **Give back at idle.** When the text scheduler is idle, on going idle and
  then about once a second, it compares MemAvailable with the host reserve,
  max(CmaFree, 4 GiB) (`ext::HostReserveShortfallBytes`). Below it, the RAM
  cache evicts checkpoints, least valuable first, and gives whole state pages
  and pinned segments back until MemAvailable is 2 GiB above the reserve.
  Disk copies stay. `event=host_pressure_release` logs the shortfall, the
  bytes released, the evictions and the time. The released backing comes
  back as captures need it, under the cache's usual growth rules (free 2 MiB
  blocks above the free floor), so it stays away while the other process
  holds the memory.
- **Only at idle.** Unmapping a device page waits until no GPU work is in
  flight. Beside a decode loop it waited 0.05–15 s per page, without slowing
  the loop; at idle it takes 1.5 ms per 128 MiB. Measured on Flash-Next: a
  6 GiB shortfall released 8 GiB in 219 ms (35 evictions), and MemAvailable
  rose by 8.2 GB. Greedy outputs were unchanged afterwards, and the cache
  regrew once the pressure ended.
- **Refuse new work.** While MemAvailable is more than 2 GiB below the
  reserve, new requests get 503 `insufficient_memory` (retryable). Running
  requests finish, and the scheduler goes idle and gives memory back.
- **No preemption for it.** A running request is not stopped for another
  process's memory. Its pages could only be given back at idle anyway.
- **No cgroup limit.** Demand-mapped state pages and `hipMalloc` memory are
  not charged to the process's memory cgroup (4 GiB each: `memory.current`
  +0.01 and +0.00 GiB on kernel 7.3.3; pinned host memory +4.02 GiB), so the
  ledger is not bounded by it.

When a session's request ends, its need falls to the live frontier it keeps.
`/metrics` publishes `gufo_shared_state_bytes`, `_charged_bytes`,
`_reclaimable_bytes`, `_max_prompt_tokens`, and the `_waits_total`,
`_pauses_total`, `_parks_total` and `_preemptions_total` counters. Where
regions are not demand-mapped, runners report no demand-mapped state and the
full-context check stands.

## Results

As of November 2026 on gfx1151 (ROCm 10.1), Flash-Next with MTP at 4 × 262,144
tokens, against main built the same way:

| | main | state memory |
| --- | --- | --- |
| Load | 17.4 s | 13.6 s |
| `MemAvailable` after load | 7.0 GB | 24.8 GB |
| GPU-queue eviction, scenario B | 3.75-5.5 s | 0 ms |
| Compaction / direct-reclaim stalls, scenario B | 9-19 / 65-78 | 0 / 0 |
| Return round, scenario B | 3.02-3.10 s | 1.91-3.03 s |
| Return round from disk, scenario B | 1.85-2.11 s | 1.71-2.05 s |

**Scenario B** is four concurrent Flash-Next agents with the disk tier: cold
first turns, return turns and a return after a restart (ranges over four runs
of each, on two days). The return round gains only when the cache can borrow
free 2 MiB blocks; on a host with none above the free floor it matches main.
Greedy outputs are byte-identical to main for Flash-Next and Qwen 27B with
DFlash2;
`gufo bench` is within 0.6%. Growing the cache beside decode does not disturb
it: committing a 128 MiB segment on another thread (8.5 ms of state pages,
20 ms of pinned host pages) left a graph-replay loop's p99 unchanged over 40
segments each.

## Users

| Model | Declared state | State in regions | Choke points |
| --- | --- | --- | --- |
| Qwen3.8 Flash-Next | `Executor::DeclareSessionState`: every buffer of a session | Trunk and MTP K/V and pooled indexer keys, one region per buffer; checkpoints share their pages | `Executor::EnsureKv` and `UnshareKv`: forward, batch, MTP, snapshot and cache restore |
| Qwen 27B | `QwenGpuArena::DeclareState`: the attention K/V | Attention K/V planes, one region per session | `QwenGpuArena::EnsureKvRows`: decode, batch, prefill chunk, verification commit, snapshot and cache restore |

## Host buffers

GPU-visible host buffers (`hip::HostAllocations`) are anonymous pages, pinned
long-term and registered with HIP, not `hipHostMalloc` memory. Compaction keeps
trying to migrate pinned `hipHostMalloc` pages; each failed attempt invalidates
their GPU mapping and evicts every GPU queue of the process (a probe froze the
GPU for 45-109 s). Pinned anonymous pages are never isolated for migration.
The pin is an io_uring buffer registration and counts against
`RLIMIT_MEMLOCK`: where it fails (systemd's default 8 MiB fails it at every
size, and Windows has no long-term pin), a buffer stays `hipHostMalloc` memory,
because unpinned registered pages evict for longer under compaction. Kernels
take `hipHostGetDevicePointer`: on Windows the device address differs from the
host pointer. Never register, unregister or free pinned host memory while serving under
memory pressure: each costs 60-547 ms of queue evictions per 2 GiB.

Never give `hipMemcpy` a pageable buffer of 1 MiB or more in a server. HIP
registers the pages for the copy and leaves them registered afterwards, so
the kernel evicts the GPU queues whenever it later moves or reclaims them, even
file pages nothing reads any more. Upload tensors of a mapped file with
`hip::WeightUpload` and stage everything else in `hip::HostAllocations`. A
buffer only copies touch can pass `hipHostMallocNonCoherent`: with Gufo's
patched ROCr the fallback is then driver memory, which compaction never moves.
Containers usually need that fallback: Docker's default seccomp profile blocks
io_uring, whatever the memlock limit.

## Restore streams

The cache restores into sessions on a pool of two high-priority streams and
writes to disk on a stream of its own. On the shared transfer streams, a
restore's copies used to wait behind other sessions' captures and persistence.
