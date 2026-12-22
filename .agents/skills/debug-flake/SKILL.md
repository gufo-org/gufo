---
name: debug-flake
description: Deterministic debugging, root-cause classification, and permanent fixing of intermittent test failures, concurrency races, deadlocks, hangs, memory-pressure/UMA stalls, networking/teardown flakes, GPU/VMM/NPU/RDMA hazards, and speculative/numerical non-determinism in Gufo. Use whenever a test, CI job, or server run fails intermittently, hangs, deadlocks, diverges across runs/widths, or exhibits unexplained stalls.
metadata:
  origin: gufo
---

# Debug flakes, races, hangs & non-determinism

Turn an intermittent failure into a **100% deterministic reproducer**, fix the underlying causal invariant, and prove the regression test catches the exact bug before committing.

For the full 15-technique reproducer cookbook and 5-domain root-cause catalog, load [reference/reproducers-and-taxonomy.md](reference/reproducers-and-taxonomy.md) on demand.

## Guiding principles

1. **Reproduce deterministically before touching production code.** Never rely on "run 500× and hope" or blame "CI noise." Collapse the race window, virtualize kernel counters, inject the exact fault, or add controlled physical contention until `main` fails reliably.
2. **Fix the causal invariant, never the symptom.** Do not mask flakes with bigger sleeps, blind retry loops, arbitrary timeouts on hangs, silent fallbacks that violate user contracts, or weakened assertions.
3. **Prove the regression test with a 1-mutant negative control.** Revert or mutate one critical line of your fix and verify the new test fails on that exact bug before accepting the fix.
4. **An idle host is not a stress test.** Missing GPU TLB flushes, block-scheduling buffer aliasing, movable-page compaction evictions, coarse filesystem timestamp ticks, and `-ffast-math` reassociation across SDKs often pass 100% on a quiet machine and fail under real load.
5. **Keep noisy timings visibly inconclusive.** When timing measurements are noisy, use order-reversed (ABBA) controls and report inconclusive results honestly — never widen margins or cherry-pick green reruns.

## 1. Triage and classify the failure domain

Capture the exact symptom first (exit code, signal, log event, stack trace, kernel `dmesg`/KFD stats, or mismatched output hashes), then classify it into one of Gufo's five failure domains (full tables in [reference/reproducers-and-taxonomy.md](reference/reproducers-and-taxonomy.md#2-five-domain-root-cause-taxonomy)):

| Domain | Typical Signatures | First Suspects |
| --- | --- | --- |
| **1. Concurrency, mutex & lifetime** | Abort/`tcache`, `response_cancel_not_active`, `persistence_incomplete`, `state_wait` stall, spurious `429`/`503`, `device_lost` at stall timeout, UAF, `std::terminate` | Publish-before-arm ordering, `try_lock` vs async startup worker, lock-order inversion, holding mutex across GPU/disk I/O, polling cancellation inside blocking wait, dangling callback spans |
| **2. Networking, HTTP & teardown** | `ConnectionAbortedError` / `BrokenPipeError` / TCP RST, port hijacked on Windows, leaked GPU server on Ctrl-C, WS dropped at 120 s, 1 s upload stall, hung keep-alive slot | Windows `SO_REUSEADDR` (use `SO_EXCLUSIVEADDRUSE`), closing before draining request body, hard `TerminateProcess` instead of `CTRL_BREAK_EVENT`, inherited `SO_RCVTIMEO`, `Expect: 100-continue`, un-saturated deadline math |
| **3. GPU, HIP, VMM, RDMA & NPU** | Stale reads/aborts only beside another GPU process, hang at first VMM call, silent 0% GPU stalls during load/run, `hipErrorInvalidValue` on 2D copy, idle Windows crash, peer hang on teardown | Missing 4 MiB `hipMalloc`/`hipFree` TLB flush in `RemapBarrier`, movable host/mmap pages causing KFD queue eviction, null-stream vs non-blocking stream sync, VMM 2 MiB boundary in `hipMemcpy2DAsync`, GPU block-scheduling buffer aliasing, ROCr/DRM version mismatch, un-aborted RDMA peer |
| **4. Storage, disk cache, UMA & memory** | Corruption test passes randomly, `ENOENT` after cache reuse, `hipMemcpyAsync` stalls with low `MemFree`, post-boot load refusal, 20 s scheduler stall, order-dependent eviction | Same-tick coarse `mtime`/`ctime`, relative symlink hard-linked without canonicalize, page-cache bloat (missing `POSIX_FADV_DONTNEED`), `CmaFree` / cgroup / GTT double-counting, $O(N^2)$ scans or metadata growth, eviction priority inversion |
| **5. Speculative, scheduler & numerical** | Rare greedy/seeded drift at high pos or cache hit, `illegal memory access` on tie prompts, batch-size divergence, SDK-upgrade op failure, random Python test order | Lane-divergent `sincosf` EXEC-mask hazard (`pos >= 131072`), >4,096 score-tie overflow, mixed GPU/host verify logit overwrite, `hipBLASLt` tile K-loop rotation, `-ffast-math` reassociation, pass-width kernel switching, unaligned sparse chunks, unsorted `set` |

## 2. Climb the deterministic reproducer ladder

Pick the lowest level on this ladder that deterministically reproduces the failure on unmodified `main` (exact runnable commands in [reference/reproducers-and-taxonomy.md](reference/reproducers-and-taxonomy.md#1-fifteen-deterministic-reproducer-recipes)):

1. **In-process seams & signal-gated holds (zero sleeps):**
   - Hold and release worker threads on deterministic signals: cancellation callbacks, log-line watchers (`WatchedLog`), `GUFO_CACHE_TESTING` hooks, or thread-local test seams (`HostBudgetTesting`, `WriteWaitTesting`, `DiskMetadataTesting`).
   - Use differential discriminators that isolate the exact race axis: `1` vs `8` shared instances, `greedy` + `top_k=128` mixed lanes vs solo hashes, pass splits `1..N`, 1-byte streaming feeds, explicit `mtime + 1 s`, fake sysfs directory trees, `socketpair` + 8 MiB (>socket-buffer) HTTP probes.
2. **OS & process boundary fault injection:**
   - Mount-namespace fake `/proc/meminfo` or `mem_info_gtt_total` (`unshare -rm`) — reproduces memory-floor hangs and cgroup/GTT bugs with zero OOM risk.
   - `unshare -rm` + `mount -t ramfs` for coarse-timestamp filesystem races; `strace -e inject=<syscall>:delay_enter=<us>` for slow `syncfs`/I/O; `RLIMIT_FSIZE` + ignored `SIGXFSZ` for torn writes; `taskset` for core limits; cgroup `MemoryMax`/`TasksMax` for real `EAGAIN`/OOM paths; `cargo test < /dev/zero` for stdin/EOF hangs.
3. **Link-time & loader interposition:**
   - `-Wl,--wrap=hipMemMap,--wrap=hipMemSetAccess,...` to fail the exact Nth HIP/VMM call.
   - `LD_PRELOAD` shims to emulate older DRM versions, hold disk-cache manifest publication, or inject process-local HIP `device_lost` / stalled writes (`tests/functional/device_loss_faults.cpp`) without resetting the GPU.
4. **Physical contention + kernel telemetry:**
   - Co-running GPU busy process (short-kernel + copy loop) to expose missing TLB flushes and GPU block-scheduling buffer aliasing.
   - Forced THP compaction + `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`, `fincore`, and `/proc/vmstat` `workingset_refault_file` to expose movable-page GPU queue evictions and page-cache thrashing.
   - Anonymous RAM holder process + `--cache-ram-reserve-bytes` to cross the free floor and test live recovery safely.
5. **Sanitizers & instrumented parallel stress (only with diagnostics attached):**
   - Run `ASan`/`UBSan`/`TSan` + `-D_GLIBCXX_ASSERTIONS`, `ctest --repeat until-fail:5`, or parallel copies *with* a lock-holder / state probe attached so every failure names the exact contender.

## 3. Apply a permanent fix pattern

Match the root cause to the right structural invariant:

- **Arm before publish:** Set internal state (`responding_ = true`, reset cancel flag, pin slot, clear stale pointers) *before* announcing externally, rolling back on send/publish error.
- **Strict lock hierarchy & narrow scope:** Document and follow one global lock order. Never hold a mutex across `hipStreamSynchronize`, disk waits, or log I/O. Join async startup workers outside the serving mutex instead of silently dropping work on `try_lock`.
- **RAII ownership & failure cleanup:** Guard every reservation, slot pin, lender grant, mapped VMM page, pending async read, partial thread team, and spawned server process with RAII / `try/except BaseException` teardown.
- **Condition variables & graceful teardown:** Replace sleeps/polls with condition variables + stop-aware waits; on Windows use `CREATE_NEW_PROCESS_GROUP` + `CTRL_BREAK_EVENT` and `SO_EXCLUSIVEADDRUSE`; on HTTP error responses call `shutdown(SHUT_WR)` and drain unread request bodies within a bounded window before closing.
- **Pin DMA memory & flush hardware translations:** Keep all GPU-DMA host buffers in non-movable allocations (`hip::HostAllocations`, `hipMalloc` weights via `WeightUpload`, `MADV_NOHUGEPAGE`), drop disk-cache pages with `POSIX_FADV_DONTNEED`, and flush GPU TLBs explicitly in `RemapBarrier::Settle`.
- **Fail fast across hardware/RDMA boundaries:** Poison communicators and notify peers on every error and destructor; on sticky `device_lost`, skip dead-context HIP destructors and arm a watchdog calling `_exit(75)`.
- **Guarantee numerical & scheduler determinism by construction:** Pin FP ordering (`#pragma clang fp reassociate(off)`, explicit `fma`/`__fmul_rn`, K-ordered GEMM), keep wave trig branchless, unify pass-width arithmetic across short and wide calls, align sparse-attention chunk boundaries, and sort non-deterministic collections.
- **Preserve self-recovery without silent degradation:** Allow transient memory dips to defer backing and recover with one structured warning; conversely, refuse unfulfillable explicit user contracts loudly with exact byte counts and remedies.
- **Fix algorithmic complexity instead of adding caps:** Replace $O(N^2)$ scans, per-checkpoint token copies, and unmemoized schema recursion with $O(N \log N)$ sort-dedup, prefix tries, and memoization.

## 4. Hard ban: anti-patterns that never fix a flake

Never ship any of these:

1. **Polling liveness/cancellation inside a blocking device wait** (e.g., inside a `hipEventQuery` spin loop) — it spoofs scheduler progress and silently disables `--stall-timeout-ms` during a real GPU hang.
2. **Asserting live `/proc/meminfo` equality or tight wall-clock thresholds** in shared-CI tests — use cached/deterministic test seams or wide bug-path-only hang guards.
3. **Blanket feature disables or startup refusals** that break self-recovery or cause cache shedding under cold page cache.
4. **Raising timeouts to hide hangs or deadlocks** — raising a timeout is valid *only* when liveness is independently enforced (e.g., TCP keepalive catches dead peers) or a non-hung step genuinely exceeds a tight CI budget under parallel load.
5. **Retry loops or CLI workaround knobs** papering over lock contention, metadata overcharging, or non-invariant math.
6. **Declaring victory on an idle host or a single ROCm SDK** without re-running the contended/multi-width/cross-boundary reproducer.
7. **Vacuous or weakened assertions** that pass on missing tool calls, wrong arguments, or skipped code paths.
8. **Rerunning CI until green** without root-causing the failure.
9. **Silent fallback dropping an explicitly configured user contract** (`--cache-ram-bytes`, silent checkpoint drops without structured diagnostics).

## 5. Verify and close out

1. **Before/after reproducer proof:** Run the deterministic reproducer on `main` (fails reliably) and on the fix (0 failures across repeated runs).
2. **1-mutant negative control:** Temporarily revert or break one line of the fix and confirm the new regression test fails with the expected error.
3. **Focused tests & sanitizers:** Run the affected `cpu-test` / `gpu-test` targets, sanitizers (`ASan`/`UBSan`/`TSan`) for memory/concurrency fixes, and `python3 tools/ci/check-format.py` (for C++). For timing-sensitive changes, run order-reversed (ABBA) checks.
4. **Proposed Skill Updates:** At the end of the session, if you discovered a new failure class, deterministic reproducer, or anti-pattern that generalizes across Gufo, propose a concise update to `.agents/skills/debug-flake/reference/reproducers-and-taxonomy.md` (and `SKILL.md` if workflow rules changed) instead of letting the lesson stay buried in one PR.
