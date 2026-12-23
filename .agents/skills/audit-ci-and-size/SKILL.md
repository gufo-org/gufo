---
name: audit-ci-and-size
description: Audit and optimize Gufo CI wall time, compiler/HIP ccache and Rust sccache hit rates, Nix/Cachix/Windows cache efficiency, GitHub Actions 10 GB cache budget usage, test-suite runtime, and binary, Nix closure, portable archive, Windows bundle, and OCI artifact size. Use when investigating slow CI jobs, low cache hit rates, Actions cache evictions, slow CPU/GPU tests, or bloated binaries, closures, and release artifacts.
metadata:
  origin: gufo
---

# Audit CI wall time, cache efficiency & artifact size

Measure where wall time, cache budget, and bytes actually go, apply high-ROI fixes without weakening checks or local debuggability, and lock every gain in with an automated build-time or CI guard.

Load the relevant reference on demand before editing:
- **CI wall time, compiler/Actions/Nix/Windows caches & test speed** → [reference/ci-and-caches.md](reference/ci-and-caches.md)
- **Binary, Nix closure, portable archive, Windows bundle & OCI size** → [reference/artifact-size.md](reference/artifact-size.md)

## Guiding principles

1. **Measure the baseline and critical path before changing anything.** Capture real job durations, `ccache --show-stats -v` (`Uncacheable calls` must be `0`), Actions cache usage, CTest timings, and `nix path-info -sh`/`-Sh` before optimizing.
2. **Pair every size or dependency cut with a hard build-time guard.** Never eyeball removals. Every trim ships with a mechanical check (`check-runtime-libraries.py`, vendor tripwire, `check-device-code.py`, `check_ffmpeg.cmake`, `disallowedRequisites`/`disallowedReferences`, or a targeted CTest).
3. **Preserve local debuggability and profiling.** Shipped builds compress GPU code objects (`--offload-compress`) and drop device DWARF (`-Xarch_device -g0`), while `gpu-test`/`.#checked` keep device debug info for `rocgdb`/`rocprofv3`/`isa_mix.py`. Use **zlib** (never zstd) for host DWARF so Nix binutils (`addr2line`, `objdump`, `readelf`) stays intact.
4. **Protect `main`'s caches and the 10 GB Actions cap.** Dispatched PR runs and release tag builds must never poison `main`'s cache scope or Cachix, and empty/cancelled runs must never supersede warm caches.
5. **Fail fast on cheapest gates; keep non-blocking work off the critical path.** Pure-stdlib source checks (<2 s) run before Nix; heavy GPU test compiles and Windows CPU checks run in parallel with artifact/bundle paths while preserving merge gates.

## 1. Capture the baseline snapshot

Run only the commands matching your audit lane:

```sh
# 1) Compiler & Rust cache health ("Uncacheable calls" must be 0 for HIP!)
ccache --show-stats -v
sccache --show-stats

# 2) Live GitHub Actions cache budget (cap is 10 GiB; soft prune target is 7 GiB)
gh api "repos/gufo-org/gufo/actions/caches?per_page=100" --paginate \
  --jq '.actions_caches | map(.size_in_bytes) | add / 1073741824'

# 3) Fast pre-Nix source-tree gates (<2 s) & Devlab impact plan
python3 tools/ci/check-source-layout.py
python3 tools/ci/check-docs.py --root .
python3 tools/ci/check-dependencies.py
python3 tests/functional/devlab_plan.py --repo . --base origin/main --head HEAD --tier pr

# 4) CTest timings (emulate 4-vCPU hosted runner with taskset -c 0-3)
ctest --preset cpu-ci --parallel 4 --output-on-failure
ctest --preset gpu-fast --parallel 1 --output-on-failure

# 5) Binary, Nix NAR, runtime closure & kernel resource baselines
nix path-info -sh ./result          # package NAR size
nix path-info -Sh ./result          # full runtime closure size
nix-store -qR ./result | wc -l      # closure store-path count
nix why-depends ./result <store-path>
python3 tools/ci/check-device-code.py ./result/bin/.gufo-wrapped
python3 tools/ci/check-runtime-libraries.py
python3 tools/ci/check-kernel-resources.py --compare <base-gufo> <cand-gufo>
```

## 2. Audit workflow (ordered by ROI)

### Lane A — Compiler, Nix, Rust & Windows cache efficiency
*(Full details in [reference/ci-and-caches.md](reference/ci-and-caches.md#1-compiler--hip-ccache-linux--windows))*

1. **Zero uncacheable HIP/C++ calls:** Verify Linux HIP compiles route through `cmake/hip_ccache_device.py` (`GUFO_CCACHE_HIP`, host + per-arch device `-E` into `CCACHE_EXTRAFILES`, empty `base_dir=` for device `__FILE__`, `--gufo-xarch` + `CCC_OVERRIDE_OPTIONS` for mixed `-Xarch_host`/`-Xarch_device`) and Windows HIP routes through `cmake/hip_ccache_cwd.py` (`--ccache-skip /clang:`, isolated `<object>.cwd`, `/showIncludes` depend mode).
2. **Eliminate per-run path & provenance churn:** Keep revision/version/dates out of global flags and widely included headers; keep fixed `/build/source` in `.#checked`; enable `CCACHE_NOHASHDIR` only for disposable test fixtures; keep predicted-next-version warming (`tools/ci/next_release_version.py`) for AUR.
3. **Avoid Nix binary-cache & Cachix traps:** Never override global nixpkgs packages (ICU, Boost, `torchWithRocm`) in a way that triggers huge rebuilds. Keep `tools/ci/linux-baseline.nix` passing a Nix path so its `drvPath` substitutes from Cachix. Keep `warm-caches.yml` building `.#check-tests-compile`/`.#check-rust-compile` (identical `drvAttrs` to `checks.*`) so Cachix-substituted `main` runs never save empty compiler caches.
4. **Enforce the 10 GB Actions budget:** Split `actions/cache/restore` and `actions/cache/save` (`if: always()` + step timeouts inside job timeouts); let only `main` save large caches, on growth (`tools/ci/cache_growth.py`, 32 MiB floor even on empty restores) and with room left (`tools/ci/main_caches.py`); gate `main`/Cachix writes strictly on `inputs.revision == github.sha` (`OWN_REVISION`); keep `tools/ci/prune_caches.py` under 7 GiB using `size * idle_seconds` ranking, 1 s spacing, and 429/403 retry backoff; reset Rust `sccache` in `warm-caches.yml` when > 1 GiB.

### Lane B — CI wall time, Devlab sharding & test-suite speed
*(Full details in [reference/ci-and-caches.md](reference/ci-and-caches.md#4-ci-wall-time-devlab-sharding--test-suite-acceleration))*

1. **Shift failures left:** Keep pure-stdlib gates (`check-source-layout.py`, `check-docs.py`, `check-dependencies.py`) before Nix; scope `devlab.json`/`impact.json` tightly so unrelated edits do not pull heavy model families; keep heavy weight-backed GPU tests on release-only (`-slow`) labels.
2. **Remove non-blocking builds from critical paths:** Run heavy test compilation (`Linux GPU test compile`) and Windows CPU checks in parallel with bundle/package jobs while keeping final status gates strict. Pack multi-suite Devlab workloads with `devlab_plan.py` + `devlab_costs.json` (`max_jobs: N`) and run GPU tests *before* functional suites so page-cache pollution does not slow GPU tests.
3. **Profile and speed up slow tests without weakening assertions:**
   - Profile tests > 1 s with `perf` — slow GPU tests are usually dominated by single-threaded host reference math or fixture generation, not GPU kernels.
   - Parallelize independent host references with `tests/support/parallel_for.hpp` (preserving serial reduction folds and bit-exact RNG via `XorShift32Jump` / `splitmix64`), replace eager pass-path `std::to_string` formatting with lazy failure macros, replace bulky frozen C++ oracles with FNV-1a outcome digests, shard serial CTest tails, split monolithic C++ test TUs into doctest topic files, and put Windows CTest `TMP`/`TEMP` on the fast workspace drive (`$RUNNER_TEMP`).
   - For NPU designs, keep repeated runtime work in IRON `range_` loops (never Python `range` unrolling IR) and time both cold builds and cache reuse.

### Lane C — Binary, Nix closure, archive, Windows bundle & OCI size
*(Full details in [reference/artifact-size.md](reference/artifact-size.md))*

1. **Compute, don't guess, runtime closures:** Use `tools/ci/check-runtime-libraries.py`, `src/platform/os/runtime_libraries.json`, `tools/ci/vendor-runtime-loads.json`, and the packaging tripwire so every bundled library is required by PE/ELF imports or declared dynamic loads, preserving ELF loader resolution order and multi-arch (`gfx1150;gfx1151`) kernels.
2. **Shrink binaries & device code safely:** Keep `--offload-compress`, shipped `-Xarch_device -g0` (`GUFO_DEVICE_DEBUG_INFO=OFF`), zlib host DWARF, thin archives, `--gc-sections`/`--icf=safe` (`/OPT:REF /OPT:SAFEICF`), Rust `debug = 1` in release, `strip --strip-all` on `install(FILES)` prebuilt `.so` libraries, and watch template-instantiation bloat (`check-kernel-resources.py --compare`).
3. **Trim Nix closures & static assets with hard guards:** Use Cargo `--remap-path-prefix` + `remove-references-to` (`disallowedRequisites`) to drop build-only vendor/unstripped paths; use scoped repackaging (`.devops/nix/icu`, `.devops/nix/ffmpeg.nix` + `cmake/check_ffmpeg.cmake`) instead of global overrides; store unrolled static NPU streams with reproducible `gzip -9` + hash verification; replace heavy C/C++ runtime deps with scoped/pure-Rust equivalents where practical.
4. **Check structural floors first (`nix why-depends`):** Do not waste time stripping Gufo references to ROCm toolchain paths (`gcc-prefix`, `rocm-toolchain`, `clr`) that every upstream ROCm library already pins via RUNPATH.

## 3. Mandatory verification before opening a PR

1. **Compiler-flag & cache changes:**
   - Compare `ccache --show-stats -v` hits and `Uncacheable calls` against `main` (must stay `0`).
   - **Always test a non-ccache build too** — ccache can silently accept broken flag ordering that fails plain compiler invocations.
   - Run `python3 tests/tools/hip_ccache_device_test.py` and `python3 tests/tools/prune_caches_test.py` when touching those scripts.
   - Note: cached vs uncached HIP objects match in code, data, and debug sections, differing only in `__hip_cuid_<hash>` symbol tables (`llvm-objcopy --dump-section .hip_fatbin=...`).
2. **Nix & workflow changes:**
   - Check `nix eval` `drvPath` identity and `nix build --dry-run` substitution counts (never break `cache.nixos.org` or `gufo.cachix.org` hits).
   - Verify `cache_growth.py` behavior on both warm and empty restores and confirm PR/release runs cannot write `main`'s cache scope.
3. **Test-speed changes:**
   - Prove zero loss of coverage or precision: verify CTest case registration (`ctest --show-only=json-v1`), hash fixture/reference outputs (e.g., FNV-1a) for bit-exact equivalence, and measure wall time on matched hardware (using ABBA alternation when noisy).
4. **Size changes:**
   - Run `tools/ci/check-device-code.py`, `tools/ci/check-runtime-libraries.py`, and the corresponding package verifier (`linux_artifact.py verify` + `bwrap` hidden-`/nix` smoke test, `tools/windows/check_bundle.py`, `cmake/check_ffmpeg.cmake`, `icu_data_test`, `npu_prefill_stream_test`).
   - Confirm host `gdb`/`addr2line` and `gpu-test` `rocprofv3`/`isa_mix.py` still work.

## 4. Report and propose skill updates

Summarize every audit in one concise before/after table:

```markdown
| Surface / Job | Before | After | Delta | Guard / Verification |
```

Then finish with **Proposed Skill Updates**: if the audit uncovered a new cache-busting flag, Actions budget trap, test bottleneck pattern, or artifact-size guard that generalizes across Gufo, propose a targeted update to `.agents/skills/audit-ci-and-size/reference/ci-and-caches.md` or `reference/artifact-size.md`.
