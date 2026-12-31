# Deterministic reproducers & 5-domain flake taxonomy

On-demand reference for [SKILL.md](../SKILL.md). Use Section 1 to pick a deterministic reproducer for your symptom, Section 2 to check known Gufo failure patterns and proven fixes, and Section 3 to double-check against rejected anti-patterns.

---

## 1. Fifteen deterministic reproducer recipes

Prefer deterministic fault injection over blind stress loops. Every technique below has reproduced real Gufo flakes reliably on `main`:

### 1.1 In-process seams, boundary probes & differential discriminators

1. **Signal-gated concurrency holds (zero sleeps):**
   - Hold and release worker threads on deterministic signals rather than `sleep_for`: cancellation-check callbacks, log-line watchers (`WatchedLog` releasing write 2 when write 1 logs `published` or holding until `disk_write_awaited`), explicit gates in `GUFO_CACHE_TESTING` friends, and thread-local seams (`HostBudgetTesting`, `WriteWaitTesting`, `DiskMetadataTesting`).
   - *Exposes:* Eviction/publication/recheck races, queue-reinsertion fairness bugs, closing-connection accounting races, startup orphan-reclamation lock contention.
2. **Transport boundary probes (`socketpair`, split segments, >socket-buffer bodies):**
   - Use `socketpair` with a short `SO_RCVTIMEO` (e.g., 300 ms) to test multi-second WebSocket idle timeouts in ~1.2 s.
   - Send HTTP headers + 20 ms delay + body (matching `httpx`) **and** send **8 MiB bodies** (larger than Linux kernel socket buffers) to trigger premature-close TCP RST / `BrokenPipeError` deterministically on Linux as well as Windows (small bodies often pass on Linux even without the fix).
   - *Exposes:* WebSocket inherited `SO_RCVTIMEO` drops, `LoadingResponder` premature-close RST, `Expect: 100-continue` 1 s stalls, Windows dual-bind (`SO_REUSEADDR` vs `SO_EXCLUSIVEADDRUSE`).
3. **Differential & axis-isolating discriminators:**
   - Parameterize the exact race axis: `1` vs `8` shared instances (separates per-instance vs process-wide races such as `HipblasLtGemm`); pair `greedy` + `top_k=128` lanes vs solo output hashes (exposes mixed GPU/host verification staging overwrites); compare pass splits `1..N` and 1-byte streaming feeds against whole-buffer parses.
   - *Exposes:* Shared-instance races, cross-session staging overwrites, pass-width numerical drift, streaming parser hold bugs.
4. **Explicit timestamps & fake sysfs directory trees:**
   - When testing on-disk corruption detection, flip the target byte *and* advance `mtime` by `+1 s` so coarse filesystem clock ticks cannot hide the edit.
   - Inject synthetic sysfs directory trees into topology/diagnostic readers (`LastLevelCacheGroups(root)`, `CollectDiagnostics(root)`) to test reordered L2/L3 cache indices and BIOS UMA carve-out thresholds on any machine.
   - *Exposes:* Same-tick coarse-clock flakes, non-Strix-Halo CPU topology assumptions, UMA carve-out warnings.

### 1.2 OS & process boundary fault injection

5. **Mount-namespace fake `/proc/meminfo` & `sysfs` bind-mounts:**
   - Run the test inside an unprivileged user/mount namespace (`unshare -rm`) with a bind-mounted synthetic `/proc/meminfo` (e.g., low `MemFree`/`MemAvailable` or KHO `CmaFree`) or fake `mem_info_gtt_total` (`20 GiB`):
     ```sh
     unshare -rm sh -c 'mount --bind /tmp/fake_meminfo /proc/meminfo && ./build/gpu-test/mem_region_test'
     ```
   - Also use `unshare -rm sh -c 'mount -t ramfs none /tmp && ./build/cpu-test/<test>'` to reproduce coarse-timestamp filesystem behavior without root.
   - *Exposes:* `PagePool::Drain()` starvation hangs, GTT/cgroup ceiling bugs, KHO `CmaFree` double-counting, coarse-clock filesystem races — with zero risk of OOM-killing the host.
6. **`strace` syscall tracing & latency injection:**
   - Trace exact `linkat`/`rename`/`openat` sequences to separate filesystem errors from application logic (e.g., hard-linking relative symlinks across directories).
   - Inject deterministic syscall latency to reproduce heavy parallel CI I/O without filling disks:
     ```sh
     strace -e inject=syncfs:delay_enter=11000000:when=1 ./build/cpu-test/component_text_cache_test
     ```
   - *Exposes:* `syncfs` stalls under parallel I/O, relative symlink hard-link `ENOENT`, unexpected open/stat paths.
7. **`cgroup` resource ceilings (`MemoryMax`, `TasksMax`) & `taskset`:**
   - Constrain memory or thread count cleanly via a cgroup scope (e.g., `systemd-run --user --scope -p MemoryMax=6300M` or `-p TasksMax=37`, raising the cap after verifying fallback logs) and pin CPU count with `taskset -c 0-3` to emulate 4-vCPU hosted CI runners.
   - *Exposes:* Real `pthread_create` `EAGAIN` fallback paths, cgroup-bounded memory ceilings, spurious `503 insufficient_memory`, 4-core CTest contention.
   - *Caveat:* Linux cgroup `MemoryMax` does not account for all amdgpu GTT allocations uniformly — pair with fake `/proc/meminfo` / `mem_info_gtt_total` when testing GTT caps.
8. **`RLIMIT_FSIZE` + `SIGXFSZ` ignored:**
   - Set `RLIMIT_FSIZE` to `kept_bytes + 32` with `SIGXFSZ` ignored, append a record so `write()` tears mid-line, restore the limit, and append another record.
   - *Exposes:* Partial-write JSONL corruption, `ftruncate` rollback bugs, unseekable sink disablement.
9. **Closed-stdin / non-interactive EOF (`cargo test < /dev/zero`):**
   - Run interactive or CLI tests with `< /dev/zero` or `</dev/null` to catch hangs waiting on terminal input or non-zero-EOF handling.

### 1.3 Link-time & loader interposition

10. **Linker `--wrap` HIP & syscall fault injection:**
    - Link a dedicated fault test with `-Wl,--wrap=hipMemMap,--wrap=hipMemSetAccess,--wrap=hipMemUnmap,--wrap=hipMemGetAccess,--wrap=hipMemsetAsync` to deterministically fail the *Nth* call or return `hipErrorInvalidValue`/`hipErrorNotSupported`.
    - *Exposes:* VMM partial-map cleanup, stuck scratch aliases, failed barrier rollbacks, backing-pool unwind leaks.
11. **`LD_PRELOAD` driver, manifest & device-loss shims:**
    - Interpose a small `.so` to (a) spoof `drmGetVersion` and strip `GEM_VA` timeline fields to emulate older Linux kernels, (b) hold disk-cache manifest publication to widen publication-wait windows, or (c) inject process-local HIP errors and stalled SSE writes (`tests/functional/device_loss_faults.cpp`) without resetting the shared GPU.
    - *Exposes:* Older-kernel ROCr/DRM hangs, disk publication races, sticky `device_lost` watchdog exits.

### 1.4 Physical contention & kernel telemetry

12. **Co-running GPU busy process (`busy` self-spawn):**
    - Spawn a second HIP process looping short kernels or a 1 GiB copy + FMA kernel alongside the test (and assert the busy child stays alive throughout the run).
    - *Exposes:* Missing `amdgpu` VMM TLB flushes (`RemapBarrier`) and GPU block-scheduling buffer aliasing that pass 100% on a quiet GPU.
13. **Forced memory compaction + kernel telemetry (`evicted_ms`, `fincore`, `vmstat`):**
    - Run a side process repeatedly faulting and freeing ~30 GiB THP memory (or reading an 80+ GiB file once for cold page cache, or looping 24 GiB reads for hot page cache).
    - Inspect `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`, `fincore`, `/proc/vmstat` `workingset_refault_file`, and `MADV_COLLAPSE`.
    - *Exposes:* Movable host-page GPU queue evictions (0% GPU stalls), THP promotion invalidation, hot-vs-cold page-cache reclaim thrashing.
14. **Anonymous RAM holder + `--cache-ram-reserve-bytes`:**
    - Run a helper holding touched anonymous RAM (or `hipMalloc` + memset on Windows) together with a raised `--cache-ram-reserve-bytes` to cross the free floor deterministically, then kill the helper to verify live recovery — zero OOM risk.
    - *Exposes:* Below-floor deferred backing & recovery, `std::bad_alloc` startup crashes, wide-scratch fallback paths.

### 1.5 Order-reversal, sanitizers & 1-mutant negative controls

15. **Order-reversed (ABBA) controls, sanitizers & 1-mutant proof:**
    - Run timing checks alternating `main → PR` and `PR → main` (ABBA) to separate real changes from thermal throttling, cold page-cache bias, and first-use SDK init.
    - Run `ASan`/`UBSan`/`TSan` + `-D_GLIBCXX_ASSERTIONS` and `ctest --repeat until-fail:5`. When running parallel stress copies to expose hidden contention, attach a diagnostic probe (e.g., recording the active lock holder) so every failure identifies the contender.
    - Always revert or mutate **one line** of the fix and confirm the new regression test fails deterministically before merging.

---

## 2. Five-domain root-cause taxonomy

### 2.1 Concurrency, mutexes, atomics, callbacks & lifetime

| Failure Pattern | Concrete Gufo Example | Permanent Fix |
| --- | --- | --- |
| **Publish-before-arm race** | WebSocket `Respond()` sent `response.created` before setting `responding_ = true`, causing immediate `response.cancel` to fail with `response_cancel_not_active`. | Arm internal state (`responding_ = true`, reset `cancel_`) *before* publishing externally; clear on send error. |
| **Shared vendor-handle enqueue race** | Concurrent `hipblasLtMatmul` enqueue on a shared `HipblasLtGemm::Impl` corrupted Tensile host scratch (`tcache` abort) and resized `workspace` under an active dispatch. | Per-instance `matmul_mutex` wrapping enqueue only (never held across `hipStreamSynchronize`); strict lock order `g_resolve_mutex` → `g_plans_mutex` → `matmul_mutex`. |
| **Async startup worker vs `try_lock`** | Background `DiskStore::ReclaimOrphans` held the store mutex while eviction (`TryRetire`) and teardown (`FlushUses`) used `try_lock`, silently dropping checkpoints and use-history records. | Join startup reclamation future *outside* the serving mutex before eviction/writes; enforce `submission_mutex` before cache mutex. |
| **Slot-retirement during in-place disk write** | Next turn arriving before async disk write finished reassigned the live slot, retiring rows mid-write (`persistence_incomplete`) so checkpoints never advanced. | Mark entry `busy`, unlock cache mutex, wait on `write_settled` condvar (polling `cancelled()` outside the lock) bounded by cost savings + exponential backoff; stop yielding writer to a slot busy only because it is waiting. |
| **Self-deadlock & TOCTOU slot stealing** | Continuing a frontier > 50% of `StateLedger::PromiseCap()` tried to reserve full state while `ReclaimState` protected that same frontier; crediting without pinning risked concurrent stealing. | RAII `SlotPin` pinned at `ReserveState`, charging only incremental `max(0, bytes - continued_charged_bytes)`, excluded from eviction, unpinned/refunded in `~StateTicket`. |
| **Closing-phase & admission races** | Workers counted against `--max-connections` while logging/closing after final reply (spurious 503); `--max-pending` counted requests that had a free session waiting (spurious 429). | Mark response-written before closing; subtract `FreeSessions()` taking leaf `sessions->mutex` under `queue_mutex` in `PopQueued`'s exact lock order. |
| **Stall monitor vs blocking device wait** | Long valid prefill triggered `device_lost` at `--stall-timeout-ms` because cancellation polls didn't count as progress — yet counting them broke a model polling `cancelled()` every 200 µs *inside* `hipEventQuery`! | Advance `progress` on cancellation polls **and** forbid polling cancellation inside blocking device waits (enforced in `SetCancellationCheck` contract). |
| **Cross-thread VMM error stealing & stuck aliases** | One failed copy cleared the whole `PagePool` batch, failing an unrelated thread's barrier while letting the owner succeed; freeing a scratch alias whose `hipMemUnmap` failed reused a still-mapped slot. | Split `SettleBarrier` (barrier-only) from `SettleRemaps` (per-thread error); defer releasing pages behind stuck aliases until `hipMemUnmap` and `hipMemGetAccess` confirm unmapped. |
| **Dangling callback spans & dirty error paths** | Retaining a token span past `PrefixIndex::VisitGenerated` caused heap-UAF; early error return in `Forward()` left async PLE reads pending and deferred residual/MoE flags dirty. | Copy spans inside callbacks; add failure guards draining async reads, syncing HIP stream, and clearing deferred state. |
| **Torn writes & unsynchronized stream traces** | Partial `write()` under `RLIMIT_FSIZE` corrupted JSONL; SSE heartbeat bypassed trace mutex. | Record offset under `trace_mutex` and `ftruncate` on partial write; serialize response and heartbeat writes under one mutex. |

### 2.2 Networking, ports, sockets, HTTP framing & teardown

| Failure Pattern | Concrete Gufo Example | Permanent Fix |
| --- | --- | --- |
| **Windows dual-bind port hijacking** | `SO_REUSEADDR` on Windows allows multiple servers to listen on the same port simultaneously and split traffic. | Use `net::SetExclusiveListenerReuse` (`SO_EXCLUSIVEADDRUSE` on Windows, `SO_REUSEADDR` on POSIX) and log port + OS error code. |
| **Premature close / TCP RST** | `LoadingResponder` wrote HTTP 503 and closed socket with unread request body still in flight (`ConnectionAbortedError` on Windows, `BrokenPipeError` on Linux for 8 MiB bodies). | `shutdown(SHUT_WR)` then drain/discard incoming body up to a bounded window (e.g., 500 ms, aborting on `stop()`). |
| **Hard kill corrupting disk-cache shutdown** | Windows harness fell back to `TerminateProcess` or crashed on `SIGINT`, skipping disk-cache flush. | Spawn with `CREATE_NEW_PROCESS_GROUP` and stop via `CTRL_BREAK_EVENT` mapped to the graceful shutdown path. |
| **Orphaned server on Ctrl-C during readiness** | `KeyboardInterrupt` inside `__enter__` readiness poll skipped `__exit__`, leaking a live GPU server. | Wrap readiness poll in `try`/`except BaseException` to stop the server before re-raising. |
| **Inherited `SO_RCVTIMEO` on WebSockets** | HTTP 120 s receive timeout stayed active on upgraded WebSockets, treating `EAGAIN` as EOF and cancelling long TTS/ASR streams. | Track last successful `send` timestamp; keep waiting on receive `EAGAIN` while server recently sent; send Close `1001` only on bidirectional idleness. |
| **HTTP framing & deadline traps** | Ignoring `Expect: 100-continue` added 1.0 s stalls on >1 MiB `curl` uploads; partial pipelined keep-alive heads lacked idle timeouts; adding huge `--request-timeout-ms` overflowed `steady_clock::time_point`. | Emit `100 Continue` when valid (still 413 if oversized); apply keep-alive timeout to partial heads; saturate deadline math at `time_point::max()`. |
| **Exponential recursive JSON schema hang** | Depth-capped recursive `allOf` / `$defs` took $k^{17}$ work per token, freezing handler threads. | Memoize on `(resolved_schema_node, depth)` with fallible `try_reserve` ($O(\text{depth} \times \text{edges})$). |

### 2.3 GPU, HIP, ROCm, VMM, kernel driver, RDMA & NPU

| Failure Pattern | Concrete Gufo Example | Permanent Fix |
| --- | --- | --- |
| **Missing `amdgpu` VMM TLB flush** | On APU CPU-updated page tables (Linux < 7.4-rc3), `hipMemUnmap` emitted no TLB invalidation; remapped VAs read/wrote stale pages whenever any other GPU process ran. | Flush process TLB in `RemapBarrier::Settle` via freeing a held **4 MiB** block (`hipFree`) and allocating the next (`hipMalloc` — 64 KiB stays in the sub-allocator and flushes nothing); rollback mapped pages if flush fails. |
| **ROCr 10.1 syncobj hang on Linux < 6.16** | `hsaKmtMemoryVaMap` unconditionally waited `INT64_MAX` on a `GEM_VA` timeline syncobj that DRM < 3.64 ignores, hanging the first VMM call forever. | Query `drmGetVersion()` and use VM timeline syncobj only on DRM ≥ 3.64. |
| **Movable host pages → KFD queue eviction** | `hipMemcpy` from pageable memory (`mmap` weights/mmproj, token/logit staging) or `hipHostRegister` on movable anonymous pages caused Linux compaction to evict all GPU queues (0% GPU stalls up to 30+ s). | Upload weights to `hipMalloc` via chunked `WeightUpload` / `VisitMappedChunks`; keep host-GPU transfer buffers in non-movable `hip::HostAllocations` (`hipHostMallocNonCoherent`); apply `MADV_NOHUGEPAGE` before faulting registered buffers. |
| **Neighbouring managed buffers in one huge page** | With under 4 GiB of device heap free, session scratch and rollback rows went to managed memory back to back; freeing one split the huge page it shared with the next, and the driver evicted all GPU queues of the process (SVM trigger in the KFD SMI events, mostly under 1 ms, so `evicted_ms` misses them). After 2 of 15,914 forced evictions a completion signal read -1: the `BARRIER_AND` packet waiting for 0 never passed, and neither a CU-mask remap nor another eviction freed the queue (#2721). | Give managed memory that is freed while serving whole 2 MiB blocks (`hip::AllocateDevice`); count evictions with `AMDKFD_IOC_SMI_EVENTS`, on a host or a spoofed `hipMemGetInfo` with a heap as small as CI's. |
| **Null-stream vs non-blocking stream race** | Guard `hipMemset` on the null stream raced `WeightUpload` on non-blocking streams (which do not sync with the null stream), overwriting uploaded bytes with `0xa5`. | Explicitly `hipDeviceSynchronize()` (or synchronize via an event on the exact stream) after null-stream setup. |
| **Idle-invisible GPU block-scheduling aliasing** | `mtp_h = xn` let `HcCombineKernel` blocks read `xn` while block `(0,0)` overwrote `xn`; invisible on an idle GPU where all blocks ran concurrently, 16/21 diffs under co-running GPU load. | Never alias read/write buffers across independent blocks; compact in-place only along a verified stream-ordered downward direction. |
| **VMM `hipMemcpy2DAsync` 2 MiB boundary** | ROCm 10.1 / TheRock rejects pitched 2D copies spanning two separate `hipMemMap` 2 MiB backing allocations (`hipErrorInvalidValue`). | Split 2D copies at both source and destination 2 MiB page boundaries (splitting straddling rows into 1D copies); drain stream on throw. |
| **Windows idle `hipMemsetAsync` crash** | After GPU reset/Modern Standby on Windows, PAL `Resource::map()` returned `nullptr` inside ROCclr `fillBuffer` during 10 s idle `DeviceProbe`. | Probe with a 4-byte device-to-device `hipMemcpyAsync(buf+4, buf, 4)` (persistently mapped ring, no per-call CPU `map()`). |
| **RDMA / TP=2 peer hang & window reuse** | Un-notified destructors/bootstrap errors hung peers for minutes; allowing 3 overlapped exchanges over 3 send windows corrupted window 0. | Send best-effort abort on every failure and destructor; watch peer TCP socket for `SIGKILL`; cap unfinished overlapped exchanges strictly below window count; verify exact byte length. |
| **Zombie server after GPU context loss** | Server kept answering `/health` OK after GPU reset, or hung tearing down dead HIP objects / blocked SSE writers on SIGTERM. | Private-stream probe, sticky `device_lost` returning 503, skip dead-context HIP teardown, arm watchdog calling `_exit(75)`. |
| **NPU thread limits & topology assumptions** | `CpuPredictor` throwing `EAGAIN` under `TasksMax` aborted load (or `std::terminate` on unjoined partial threads); hardcoding `cache/index3` broke non-Strix-Halo L3 topology. | Join partial threads before throwing, catch and fall back to NPU predictor; select highest-level data/unified cache from sysfs. |

### 2.4 Storage, disk cache, UMA & memory pressure

| Failure Pattern | Concrete Gufo Example | Permanent Fix |
| --- | --- | --- |
| **Coarse filesystem timestamp tick** | In-place 1-byte corruption inside the same Linux coarse tick preserved `(inode, size, mtime, ctime)`, causing verified-file fast-path to trust corrupt bytes. | Advance `mtime` by `+1 s` in corruption test helpers; test timestamp invalidation explicitly across coarse ticks (e.g., `ramfs`/ZFS). |
| **Relative symlink hard-link `ENOENT`** | Checking symlink via `metadata()` then calling `hard_link()` linked the symlink itself; moving it broke relative `../../blobs/...` targets. | Canonicalize paths before hard-linking, reflinking, or copying. |
| **Disk-cache page-cache bloat starving UMA** | Buffered writes and startup scans kept 16–40 GB in Linux page cache, driving `MemFree` < 1 GB and stalling `hipMemcpyAsync` for seconds. | Call `posix_fadvise(POSIX_FADV_DONTNEED)` after `fsync`/verify/reads; monitor `/proc/vmstat` `workingset_refault_file` so reclaim brakes on hot cache without breaking cold-cache reclaim. |
| **KHO `CmaFree` & cgroup/GTT double-counting** | Subtracting both `CmaFree` and OS reserve double-counted headroom and refused post-boot loads; bounding host caches by small GTT inside a large-RAM cgroup caused OOM/500s. | Subtract `max(CmaFree, reserve)` for available headroom (keep full `CmaFree` subtraction for `HostFreeFloorBytes`); skip GTT ceiling when `/proc/meminfo` is host view and `!HeapCoversHost()`. |
| **Quadratic cache stalls & metadata bloat** | $O(N^2)$ duplicate scan in `ReserveBacking` stalled scheduler for 20.7 s; per-checkpoint token vectors grew $O(N^2)$ to 90 MB / 690 ms `EvictOne` stalls. | Replace with sort + adjacent scan (12 ms) and prefix tries (1.03 MB / 5–7 ms). |
| **Eviction priority inversions & silent drops** | `CaptureDurable` skipped reclaim retry (`snapshot_skipped`); new short conversations evicted before stale idle ones; retry copies evicted their own ancestors or cleared `kBranchPoint`. | Add reclaim retry loops, zero-alloc `HasDurableCopy` check, recency grace window, ancestor/`kBranchPoint` protection, and structured `capture_refused site=...` logs. |
| **Cross-GPU disk cache mismatch** | Disk cache key omitted `device_arch` (`gfx1150` vs `gfx1151`), restoring incompatible checkpoints. | Include normalized `device_arch` (stripping `:xnack-`) in the cache key. |

### 2.5 Speculative decoding, scheduler & numerical non-determinism

| Failure Pattern | Concrete Gufo Example | Permanent Fix |
| --- | --- | --- |
| **GPU lane-divergent `sincosf` hazard** | At `pos >= 131072` (`|x| >= 2^17`), 1 of 32 lanes entered `trigredlarge` under a partial EXEC mask and silently rotated pair 0 by 90°. | Branchless `RopeSinCos` evaluating both paths on all lanes with explicit FMAs and selecting. |
| **Data-dependent score-tie overflow** | Past 65,536 tokens, > 4,096 keys tying at cutoff score (common at score 0 in MTP) skipped writing `sel`/`count`, causing `AttentionSplitKernel` illegal memory access. | On-device radix selection of lowest key IDs past 4,096 ties; always write `count = 0` on early exits. |
| **Mixed-sampler staging overwrite** | Deferred single-row logit download wrote into `logits_host_`, then a host-verified lane (`top_k=128`) ran multi-row `SelectBatchLogits` into the start of `logits_host_`, overwriting earlier lanes. | Flush `WaitDeferredRows()` before any multi-row bulk download whenever `!deferred_rows_.empty()`. |
| **`hipBLASLt` tile-index K-loop rotation** | `hipBLASLt` rotated K-loop start by tile index mod 128, making indexer scores depend on row offset in the batch (logit diff 1.29). | Replace `hipBLASLt` for affected shapes with K-ordered `DenseBf16Gemm` (deterministic across all batch splits). |
| **`-ffast-math` reassociation across SDKs/widths** | Compiler regrouped `v * scale * gm`, `d*sumf_d - dmin*sumf_m`, or RMSNorm/indexer reductions differently across batch widths and ROCm 10.1 vs 10.2. | Pin arithmetic explicitly: `#pragma clang fp reassociate(off)`, explicit `fma`/`__fmul_rn`, and explicit ordered reductions. |
| **Pass-width & chunk-boundary switching** | Dispatching FP16 vs Q8_1 or BF16 vs FP32 by row count, or restoring sparse-attention checkpoints at `pos % 4 != 0`, made cached continuations diverge from cold prefills. | Use one row-invariant arithmetic path across all widths and enforce `TextRunnerCapabilities::prefill_alignment`. |
| **Speculative rate/backoff feedback lock-in** | Skipping `Observe` on `w=0` fallback or not clearing stale AR retry after profitable planned-greedy batches locked low acceptance depending on history. | Record every proposed cycle and clear stale backoff on profitable observations. |
| **Unsorted container iteration in Python tests** | Iterating over an unsorted Python `set` in a CI check caused ~25% random list-order failures. | Always iterate `sorted(...)` for deterministic output order. |

---

## 3. Quick-check: fix vs. anti-pattern

| Tempting Band-Aid | Why It Fails | Do This Instead |
| --- | --- | --- |
| Poll `cancelled()` inside `hipEventQuery` spin loop | Bumps scheduler `progress` thousands of times/s, defeating `--stall-timeout-ms` during real GPU hangs. | Only poll cancellation at chunk/layer boundaries *outside* blocking device waits. |
| `assert(HostAvailableBytes() == before)` or `assert(ms < 2000)` | Fails under shared-CI background RAM/I/O churn. | Use deterministic seams (`HostBudgetTesting`, signal gates) and wide bug-path-only hang guards. |
| Disable all page-pool reclaim to avoid hot-cache thrash | Causes 33–88× RAM checkpoint shedding under cold page cache. | Keep reclaim enabled and brake dynamically on `/proc/vmstat` `workingset_refault_file`. |
| Raise timeout on a hanging test/server | Never fixes deadlocks or un-signaled fences. | Fix the deadlock/signal; raise a timeout *only* when liveness is independently guaranteed and work is legitimately slow. |
| Add retries or a CLI cap knob | Masks lock contention or $O(N^2)$ growth until a larger workload breaks it again. | Join/serialize properly or fix the algorithmic complexity ($O(N \log N)$ / trie / memoize). |
| Check only on an idle box or one ROCm version | Misses TLB staleness, block-scheduling aliasing, compaction evictions, and SDK FP reassociation. | Run beside a GPU busy process / compaction load / across batch widths and verify with a 1-mutant control. |
