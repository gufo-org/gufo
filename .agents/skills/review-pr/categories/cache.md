# Cache and memory

This covers the prompt and KV cache, the RAM and disk tiers, checkpoints,
continuation adapters, retention, state memory, host and GTT budgets, and
allocators. Cache PRs had the most review rounds of any category; #509 took
five. The depth rule in [SKILL.md](../SKILL.md#triage) sends cache changes
over ~300 lines to deep mode.

## Check in the diff

- **Admit, then allocate.** Large buffers are charged against the ledger
  before `assign` or `reserve`. If the ledger refuses, nothing has been
  allocated (#500, #503).
- **Failure paths at every throw point.**
  - Cover `bad_alloc` during a lease or transfer, `unlink` and `fsync`
    errors, and failed lookups.
  - After an error at or past a manifest rename, publication stays blocked
    until recovery succeeds (#509).
  - An unclaimed lease must not release another borrower's slot (#504).
- **Locks and order.**
  - Paths that touch the same row take the same mutex (#501, found with
    TSan).
  - Cancellable work runs before nonthrowing invalidation, and a cancel is
    honored mid-stream (#505).
  - Lock hold times must not grow (#1549: 8x longer).
- **Retention.**
  - Learned and branch-point status survive exact replacement and
    republication, even when a full-budget reserve evicts the record being
    republished.
  - Capacity prechecks run before exemptions (#466, #503).
  - A port of the policy stays identical to `ContinuationCache`.
- **Reuse.**
  - An unchanged retry keeps full-prompt reuse (prefill 0) and reuses the
    owner slot. It must not evict another conversation's frontier (#451,
    #476, #877).
  - Check rounding and alignment at the prompt end.
- **Foreground first.** Cache and restore work must not stall decode or
  prefill. Look for:
  - longer staging-lock holds, polling, or one thread per piece (#1549);
  - whole-filesystem `syncfs` (#1549);
  - restore streams that block decode on another stream (#1291).
- **Queues.**
  - Coalescing and displacement transfer dependents, pins and byte
    accounting, and "superseded" is not "failed" (#1549).
  - Keep accounting in `Capacity()` units, with no `size_t` underflow.
  - A full queue must not skip the newest turn end (#1283).
- **Budgets.**
  - Hosts can charge pinning to the device heap. Account for GTT limits,
    `RLIMIT_MEMLOCK` and queue limits (#903, #1249, #1251, #1291).
  - Fallback buffers are zeroed. Uninitialized K/V dropped MTP acceptance to
    0% (#1251).
  - Windows takes the carve-out path without demand mapping.
- **Pinned buffers.** Drain the stream before returning a buffer on an error
  exit (#688).
- **Keys.** The cache identity carries everything the state depends on, such
  as the drafter fingerprint (#1660).
- **Surface.** `src/runtime/cache` headers can be in the extension `SURFACE`, so check
  for the ext-api label and record (#963, #1327).

## Evidence

- **CPU tests.** Run the cache tests normally and under ASan/UBSan
  (`cpu-sanitizer`). For lock or thread changes, also run TSan, which needs a
  hand-configured build because there is no preset. The regression test fails
  without the fix (#501, #505, #1549).
- **Fault injection.** Allocation failure, each `fsync` in retirement and
  startup, and failed recovery sync (#504, #509).
- **Repeat flaky-prone tests.** Run `cache_streaming_test` 20 times, as
  `review-checks.json` asks (#1271, #1283).
- **Functional suites.** Devlab runs the cache suites its plan selects for
  the affected models. Run locally only what the plan defers or leaves out
  and the diff reaches: Flash-Next AR and MTP, Qwen 27B AR and DFlash2 for
  shared code; `cache`, `long-context`, `cache-depth`, `cache-concurrency`,
  `state-edges`, `cache-rotation` and `cache-shared-prefix` at `--context
  32768`; `cache-bridge` and `cache-pressure` with `--cache-ram-bytes
  2147483648` (#466, #540, #573). Confirm the loaded mode and actual drafts.
- **Timing.** Devlab's paired arms judge stock phases. Run your own matched
  main/PR timing only for a timing claim or a history the arms do not
  replay, judged per request at the `AGENTS.md` thresholds. Inconclusive
  stays inconclusive (#369, #466, #1183).
- **Disk and pressure changes.**
  - A restart and SIGKILL replay on deep history (#573).
  - A disk tier at scale (#1121).
  - A closed-loop memory-pressure run (#1275).
- **Cleanup.** The `cache` suite leaves an ~8 GiB disk directory per run.
  Delete it and watch `df`.

## Common rejections

- Timing flags dismissed as noise without matched controls (#466, #688).
- Tests that never exercise the bug path (#382, #1549).
- Lost unchanged-retry reuse (#451, #476, #877).
- Cold-prefill regressions; #540's prefill ran 7x slower and was reverted.
- Rebase conflicts resolved in a way that undoes earlier cache fixes (#540).
