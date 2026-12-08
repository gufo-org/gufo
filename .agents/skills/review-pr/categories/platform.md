# Platform: Windows, NPU, ROCm and toolchain

This covers `src/platform/os/` leaves, `*_windows.*`, the Windows workflows,
`src/platform/npu/`, `src/core/xdna2/`, and ROCm, TheRock or compiler bumps.
Read the Windows rules in `AGENTS.md` and `docs/internal/npu.md` for NPU
designs.

## Check in the diff

- **Leaves only.**
  - No `_WIN32`, `windows.h` or POSIX macro emulation outside
    `src/platform/os/` and vendored code. #752 was sent back for 26 `_WIN32`
    blocks and a `#define stat`.
  - After a move, model code does not read `errno` or include `<io.h>`, and
    the leaf reports the error reason (#738).
- **Commit split.**
  - First commit: a Linux-only, behavior-preserving move of POSIX code into
    the leaf, verbatim.
  - Second commit: only the `*_windows.cpp` files and the CMake selection
    (#752).
- **Linux must not drift.**
  - Per-call-site behavior is kept through parameters, for example `MapHint`
    for `MADV_SEQUENTIAL` (#738).
  - Pass `std::filesystem::path`, not `.string()`.
  - "Zero behavior change" is a claim to check (#738, #775).
- **Leaf contracts.**
  - A failed `pread` returns 0, not `SIZE_MAX`, and fds are `int fd_{-1}`.
  - `mmap` offsets are aligned.
  - Lengths are clamped to `INT_MAX` or `MAXDWORD`.
  - `GetLastError()` is captured before `CloseHandle` (#711, #734, #738).
- **Init order.** The disk cache takes its ownership lock before creating
  directories (#752). Signal handlers install after the flag reset, and the
  Windows close handler lives until cleanup (#713).
- **Windows behavior differs.**
  - `DuplicateHandle` shares one file object and serializes reads; use
    `ReOpenFile` per reader (#752).
  - `NUL` counts as a terminal (#1183).
  - Device pages come from the carve-out, not host RAM (#910, #1251).
  - There is no SDMA copy engine, so restores stay inline (#1291).
  - The device pointer is not the host pointer (#1249).
  - `Advise` is a no-op (#1271).
  - An extra HIP queue can queue behind decode: TTFT rose 2-5x and
    `kTextOwnQueues=0` was set on Windows (#1291).
- **Fallbacks.** Prefer the fix that keeps main's behavior where the new path
  does not apply (#1249, #1271).
- **NPU.**
  - Repeated runtime work stays in IRON `range_` loops.
  - Check per-layer width differences: head_dim 512 against 256 overlapped
    in #1216.
  - Install every runtime file and reject empty ones.
  - A fallback to the GPU must fail an `--npu` run, never pass silently
    (#1216, #1237).
- **Toolchain bumps.** Keep compiler and dependency versions equal across an
  A/B. Re-run the kernel resource check; contraction and unrolling can change
  with the compiler.

## Evidence

- **Windows.**
  - A Devlab Windows run, or a local Windows A/B against main in ABBA order
    with byte-identical output. The Windows package job must pass (#775,
    #1271, #1285).
  - Without a Windows host: a `zig` cross-compile (`x86_64-windows-gnu`) plus
    a Linux `gpu-test` build with the leaf tests (`platform_fs_test`,
    `platform_mapped_file_test`, `continuation_disk_store_test`), and the
    `cache` suite on the Linux-only commit (#734, #752). Say plainly that
    Windows is untested.
- **Linux gate.** Run `cmake --build --preset pr`, `cpu-sanitizer` for leaf
  tests, and a format check with `-Wall` clean (#738, #805). Tests must detect
  the bug: distinct page contents catch wrong offsets (#805).
- **NPU.**
  - Run `npu_host_ops_test`, `npu_device_test` and `npu_bfp_device_test`.
  - Embeddings are SHA-identical to main, and ASR/TTS output is compared.
  - Time only while the NPU is idle, in alternating rounds.
  - Time a cold design build and cache reuse, and compare phase layouts and
    instruction streams with the original (#1216, #1225).
  - A Devlab NPU failure on both baseline and candidate points at the runner
    (#1237).
- **Reduced tiers.** A disabled or reduced Devlab tier, such as a model
  skipped on Windows, is stated in the review (#775).

## Common rejections

- `_WIN32` or macro emulation outside the leaves (#738, #752).
- Windows slices that break the Linux build or change Linux behavior without
  saying so (#738, #775).
- Unverified Windows claims (#1258, #1671).
- Duplicated CMake entries, lost doc comments, unused includes (#738).
