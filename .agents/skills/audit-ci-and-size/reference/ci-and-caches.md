# CI wall time, compiler caches, Actions budget & test speed

On-demand reference for [SKILL.md](../SKILL.md). Synthesizes proven Gufo mechanisms, hard-won failure modes, and diagnostic commands across Linux, Windows, Nix, Rust, and Devlab.

---

## 1. Compiler & HIP `ccache` (Linux & Windows)

### 1.1 Proven architecture

| Platform / Scope | Mechanism | Key Invariants |
| --- | --- | --- |
| **Linux HIP (`cmake/hip_ccache_device.py`, `GUFO_CCACHE_HIP`)** | Preprocesses host (`--offload-host-only -E`) and each `--offload-arch` device pass (`--offload-device-only -E`) into `.i` files passed via `CCACHE_EXTRAFILES`. Rewrites `-Xarch_<name> <val>` pairs to `--gufo-xarch=<name> --gufo-xarch-value=<val>` for ccache and restores them via `CCC_OVERRIDE_OPTIONS` in clang. | Eliminates Linux false hits on `#ifdef __HIP_DEVICE_COMPILE__`-only headers and fixes ccache 4.14 rejecting mixed `-Xarch_host` + `-Xarch_device` (`0` uncacheable calls; 335 s → 16 s release warm). Falls back to uncached compile on preprocess error so real diagnostics surface. Backs off if caller already sets `CCC_OVERRIDE_OPTIONS`. |
| **Windows HIP (`cmake/hip_ccache_cwd.py`)** | Prefixes every `/clang:` option with `--ccache-skip`; compiles each HIP object in an isolated `<object>.cwd`; runs ccache in **depend mode** (`/showIncludes` includes device-pass headers on Windows). | Eliminates `/clang:-O3` uncacheable calls and prevents parallel `-j` builds of same-named `.hip.cpp` files from swapping device intermediates in a shared working directory when ccache rewrites `-o` back to `/Fo`. |
| **Device `__FILE__` constraint** | Both Linux and Windows HIP wrappers explicitly set `base_dir=` (empty). | Device code embeds `__FILE__`; rewriting paths changes GPU code-object bytes. |
| **Fixed sandbox & fixture paths** | `.#checked` unpacks to fixed `/build/source` (not `/build/<nix-hash>-source`); disposable extension test fixtures set `CCACHE_NOHASHDIR` locally; AUR warms predicted next version (`tools/ci/next_release_version.py`) because `makepkg` embeds `gufo-<version>/`. | Prevents every commit or version bump from busting 100% of objects. |
| **Narrow provenance scoping** | Scope `GUFO_REVISION` and `BuildCompiler()` strictly to version/diagnostics TUs — never global compile definitions or widely included headers. | Prevents every commit from rebuilding all C/C++ objects. |

### 1.2 Traps to check on every compiler/flag change

1. **Always check `ccache --show-stats -v` (`Uncacheable calls`):** Adding flags like `/clang:-O3` or combining `-Xarch_host` with `-Xarch_device` silently turns 100% of HIP compiles uncacheable (2.5×–5× slower builds).
2. **Always test a non-ccache build too:** `ccache` can silently accept invalid flag placement (such as `/clang:-g0` after `-c -- <SOURCE>`) and mask a total non-ccache build failure.
3. **Never ship an immutable weekly save key:** Save keys must include `-<run_id>-<attempt>`; an immutable key locks an empty initial archive forever.
4. **`__hip_cuid_<hash>` identity nuance:** `ccache` reorders arguments and HIP clang hashes argv into `__hip_cuid_<hash>`. Cached vs uncached objects have identical host/device code, data, and debug sections, differing only in symbol-table sections (`.strtab`, `.symtab`, `.dynsym`, `.hash`, `.gnu.hash`, `.dynamic`). Verify code-object identity with:
   ```sh
   llvm-objcopy --dump-section .hip_fatbin=out.hipfb foo.hip.o
   clang++ -### <args>
   python3 tests/tools/hip_ccache_device_test.py
   ```

---

## 2. Nix, Cachix, Rust `sccache` & Windows caches

### 2.1 Nix & Cachix rules

- **Strict Cachix push boundary:** Only builds on `main` where `inputs.revision == github.sha` push to `https://gufo.cachix.org`. PRs, forks, dispatched Devlab builds, `.#checked`, and `warm-caches.yml` are strictly pull-only.
- **The Cachix-vs-compiler-cache paradox (`.github/workflows/warm-caches.yml`):** When `checks.yml` on `main` substitutes derivations from Cachix, it compiles nothing and would save empty (~211 B) compiler caches if allowed to save. Instead, `mkTestCheck`/`mkRustCheck` expose `.#check-tests-compile` and `.#check-rust-compile` (`compileOnly = true`, identical `drvAttrs`, compiler wrapper, `CCACHE_*`, `-fdebug-prefix-map`, and `/build/source`, verified via `nix eval`), warmed by `warm-caches.yml` on `main` pushes and nightly (`cancel-in-progress: true`, never pushed to Cachix). `checks.yml` does not save compiler caches on `main`.
- **Timing baseline Cachix substitution (`tools/ci/linux-baseline.nix`):** Always pass the source as a Nix path (never a string path that bakes the runner's absolute `Cargo.lock` path into `cargo-vendor-dir`) so `drvPath` matches `main`'s Cachix package:
  ```sh
  nix eval .#checks.x86_64-linux.tests.drvPath
  nix eval --file tools/ci/linux-baseline.nix drvPath
  nix build --dry-run .#default
  ```
- **Never override heavy nixpkgs packages globally:** Overlaying `torchWithRocm` against ROCm 10.1 or overriding ICU/Boost globally busts `cache.nixos.org` and triggers massive multi-hour/OOM rebuilds. Pull `torchWithRocm` from plain `nixos-unstable` and scope custom trims (like `.devops/nix/icu`) to Gufo alone.

### 2.2 Rust `sccache`

- **Per-build sandbox snapshots:** Nix derivations run under isolated build users; each derivation uses a private `sccache` snapshot and atomically publishes new objects via `rsync --ignore-existing` into `/tmp/gufo-rust-cache/objects-v1`.
- **Rust reset in `warm-caches.yml`:** `rsync --ignore-existing` only appends and hides which objects are in use, so past 90% of the cap `warm-caches.yml` wipes `objects-v1` before building and `main` saves a compact cache. One revision must fit well below the reset, or every run starts cold.
- **Windows Cargo target reuse:** Point `cargo test --workspace --locked --profile checked --no-fail-fast` at CMake's Cargo target directory so dependencies built during CMake are reused directly.

### 2.3 Windows caches & release builds

| Cache Family | Key Inputs | Save Policy | Notes |
| --- | --- | --- | --- |
| `gufo-iron-windows-v1` (~0.57 GB) | Exact IRON pins | `main` only, on miss | Python/MLIR-AIE toolchain. |
| `gufo-npu-output-windows-v1` | NPU design sources + IRON pins | On miss only | Compiled xclbins/streams; PR reruns skip compile. |
| `gufo-npu-windows-v1` | IRON pins + run | `main` only (**never** PR) | Saves ~100 MiB/PR since PRs already cache outputs on miss. |
| `gufo-loom-runtime-windows-v1` | TheRock hash + `src/models/loom/runtime.cmake` + `embed/**` | On miss only | Saves ~25/28 min & avoids upstream download outages; configure **fails hard** if CMake misses `pkg-config` (never silent fallback). Do *not* add ccache inside the Loom sub-build (negative ROI — forces a 50-min cold rebuild for rare bumps). |
| `gufo-vcpkg-v4` | `vcpkg.json` + TheRock + toolchain + run | `main` only, when a new port was built | ~150 MB. |
| `gufo-windows-ccache` | Toolchain + `part` (`bundle` vs `checks`) + run | `main` only, on growth ≥ 32 MiB | Split by `part` for parallel `bundle`/`checks` jobs. |

- **Windows releases (`.github/workflows/windows-release.yml`):** Run on Gufo's `main` ref to restore `main`'s warm caches in parallel `bundle` + `checks` jobs (~15–20 min instead of 77 min), while **saving zero caches** so older release tags never overwrite `main`.

---

## 3. GitHub Actions 10 GB cache budget engineering

GitHub Actions enforces a hard **10 GB** repository cache cap with silent LRU eviction across all refs and no pinning. `main`'s caches must **never** be evicted, however many PRs are in flight; this invariant outranks PR rerun speed. See `docs/internal/ci.md` (Caches). The rules:

1. **Split restore and save (`if: always()`) + inner step timeouts:** Always put a step `timeout-minutes` well below the job `timeout-minutes` (e.g., 32 inside 40 min, 45 inside 60 min, 80 inside 120 min) so even timed-out or failing cold builds save progress and seed their rerun.
2. **Only `main` saves large caches, under fixed caps:** `CAPS` in `tools/ci/prune_caches.py` bounds each cache, `main` holds at most two copies, and all other refs share 0.5 GB (25 MB per entry), so the worst case is a constant below 10 GB. `tools/ci/main_caches.py room` guards every save. "Each PR saves only a little" is not a bound: 20 PRs add up. Do not compare the live total plus a reserve with the limit: once caches grow, that refuses `main`'s refreshes forever. Include writers that cannot ask (Magic Nix Cache, reusable workflows of other repositories; stop the latter in PRs with `cache-mode: read`). `tests/tools/cache_simulation.py` replays bursts through the real scripts; check the time since each cache's last save as well as evictions.
   - `tools/ci/cache_growth.py snapshot`/`check` save only on ≥ 32 MiB of new or resized files (ignoring `mtime`), also on empty restores, so cancelled runs compiling nothing cannot save empty directories over `main`.
   - `check --cap-for` drops the least recently used entries before a save (ccache and sccache update `mtime` on hits); otherwise caches accumulate every past revision's objects.
   - Do not cache a download that restores no faster: TheRock's 1.6 GB archive took 92 s cached and 86 s uncached.
3. **Never poison `main` from dispatched runs (`OWN_REVISION`):** In workflows like `.github/workflows/linux-build.yml`, allow saving to `main`'s cache scope only when `inputs.revision == github.sha`.
4. **Active budget pruning (`.github/workflows/caches.yml` + `tools/ci/prune_caches.py`):**
   - Runs on PR close (`pull_request_target: closed`, sparse checkout, zero PR code execution), after cache-saving workflows (`caller`), and nightly (`sweep`).
   - Keeps only the newest `-<run_id>-<attempt>` per `(ref, family)`, deletes closed-PR caches immediately, deletes non-`main` caches idle > 2 days, and enforces the other refs' 0.5 GB cap and a **7 GiB** soft cap.
   - **Protections:** Never deletes `refs/heads/main`; respects a 15-minute `RECENT_SECONDS = 900` guard against deleting in-flight downloads.
   - **Rate-limit resilience:** Ranks budget victims by `size_in_bytes * idle_seconds` (evicting huge idle compiler caches instead of thousands of tiny Magic Nix Cache `.narinfo` entries), spaces deletes 1 s apart, caps at `MAX_DELETES = 100`, retries HTTP 429 / rate-limit 403 up to 240 s (`Retry-After` → `X-RateLimit-Reset` when remaining == 0 → exponential backoff), warns cleanly on retry exhaustion, ignores 404, and fails hard on permission 403.
   - `main_caches.py seed` restarts the workflow that saves a cache `main` lost, and `report` writes entries and total to the job summary; the nightly run fails on a missing cache. Register every new `main` cache in `CAPS` and `SEEDERS`.

---

## 4. CI wall time, Devlab sharding & test-suite acceleration

### 4.1 Fail-fast gates & critical-path parallelization

- **Pre-Nix pure-stdlib gates (<2 s):** Run `tools/ci/check-source-layout.py`, `tools/ci/check-docs.py --root .`, and `tools/ci/check-dependencies.py` as the very first step of `.github/workflows/checks.yml` before installing Nix.
- **Declarative rules & cheap defaults:**
  - Keep `tools/ci/layers.json` (`--fail-on-layer-rules`) mapping every `src/` top-level dir.
  - Diff extension API against `HEAD^1` (merged `main` parent) instead of stale PR base SHAs.
  - Keep expensive benchmark-freshness checks `--advisory` on ordinary PRs and `--release`-enforced on release PRs.
- **Devlab impact selection & sharding:**
  - Use `python3 tests/functional/devlab_plan.py --repo . --base origin/main --head HEAD --tier pr` to verify what a diff triggers.
  - Gate Devlab reruns behind the `devlab` label after initial PR open.
  - Path-gate fast GPU CTest groups on model jobs while relegating heavy weight-backed GPU tests (`*-gpu-slow`) to release-only (`rules: []`).
  - Keep non-blocking builds off Devlab's critical path: run `Linux GPU test compile` (`buildTests = true`) in parallel with `Linux checked package`, and split Windows into parallel `part: bundle` and `part: checks`.
  - Pack long-running model jobs across multiple devices via `devlab_plan.shard()` (`max_jobs: N`) using measured `tests/functional/devlab_costs.json` (refresh with `python3 tests/functional/devlab_costs.py observe <results-dir>`).
  - Run GPU tests **before** functional suites on each shard so 20+ min of suite servers do not pollute page cache and slow GPU tests by 5–15×.
  - Keep CI API polling at 60–150 s intervals (list artifacts only after build finishes) with retry on 403/429/502/503/504; confirm suspected Devlab timing slowdowns with balanced pairs and time only milestone WS phases.

### 4.2 Test-suite speed playbook (zero coverage loss)

1. **Profile GPU-only tests with `perf` first:** Slow kernel tests are overwhelmingly bottlenecked on single-threaded host reference math and fixture RNG, not GPU kernels.
   - Parallelize independent host FP64 reference loops with `tests/support/parallel_for.hpp` (`ParallelFor`/`ParallelRanges`), preserving serial inner reduction folds for bit-exact outputs.
   - Use $O(\log n)$ GF(2) `XorShift32Jump` + `ParallelXorShift32Blocks` (or counter-based `splitmix64` where independent) for parallel bit-exact fixture generation.
   - Replace eager `Check(bool, std::string)` calls (which construct `std::to_string` on every passing row!) with lazy failure-formatting macros (`CHECK` — up to 93% faster).
   - Always verify bit-exact equivalence via FNV-1a digest over reference/fixture spans before and after.
2. **Shard serial CTest tails:** Split multi-case Python test files into independent CTests (asserting at configure time that every `def test_` is registered), and benchmark `PROCESSORS` tags under `taskset -c 0-3` rather than guessing.
3. **Retire frozen C++ oracles:** Replace multi-thousand-line duplicated oracle implementations with FNV-1a outcome digests (plus explicit libm/FMA tables where floating-point rounding differs across platforms).
4. **Windows `TEMP` drive bottleneck:** Windows lacks `syncfs` and flushes each file individually; point CTest `TMP`/`TEMP` to the fast workspace drive (`$RUNNER_TEMP\ctest`, not `C:`) for up to ~9× faster disk-cache tests.
5. **Split monolithic C++ test TUs:** Split large C++ test files into doctest topic files with CTest-time `TEST_INCLUDE_FILES` discovery for 2–3× faster incremental single-TU compiles.
6. **IRON / NPU builds:** Keep repeated runtime work inside IRON `range_` loops (never Python `range` unrolling MLIR IR) and time both cold affected-design builds and IRON cache reuse.

### 4.3 Rejected CI anti-patterns

- **Single-GPU parallel test lanes:** Concurrent SDK suites on one GPU saved only ~6% wall time while making individual suites 1.8× slower and breaking cache/counter assertions.
- **Un-alternated A/B timing arms:** Always running `main` before `PR` creates ~+11% false-slower verdicts on `startup.weights` from page-cache/memory-release order bias; alternate `main→PR`, `PR→main`.
- **Action behavioral traps:** `actions/download-artifact` v8 unpacks single-match `pattern:` artifacts flat (no `<artifact>/` subdirectory); `workflow_run: in_progress` fires on every job start (guard against overwriting finished reports).
