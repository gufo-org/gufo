# Qwen4-35B-A3B Profiling Notes and Evidence (VKE)

Supporting profiling data, hardware roofline calibration, GGUF tensor dtype maps,
kernel timing breakdowns, and HSACO ISA summaries behind the implementation plan
in [`docs/VKE-IMPROVEMENTS.md`](../../VKE-IMPROVEMENTS.md).

## Capture Metadata

- **Date:** December 6, 2026
- **Git HEAD:** `616aafff9f1a7f34e5614e7b950dbad840685812` (`gufo 0.40.0`, lock-mode `.#release` build)
- **Toolchain:** ROCm 10.1.0, HIP 7.16.0, AMD clang 24.0.0 (`therock-10.1`), CMake 4.4.4 (Nix pinned flake)
- **Hardware:** AMD Ryzen AI Max+ 395 w/ Radeon 8060S (`gfx1151`, 40 CUs / 20 WGPs, 2.90 GHz, 125 GiB unified LPDDR5X, 124.0 GiB GTT, Linux 7.3.6-3-cachyos)
- **Checkpoints analyzed:**
  - `UD-Q4_K_XL`: `~/Models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (33.75 GiB, embedded Q5_K `blk.40` MTP head)
  - `Q8_0`: `~/Models/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf` (55.32 GiB) + sidecar `mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (1.9 GiB)

## Files in This Directory

| File | Contents |
| --- | --- |
| [`baselines-and-roofline.md`](baselines-and-roofline.md) | Measured `gfx1151_peak` hardware ceilings, unprofiled AR/MTP `gufo bench`, real-prompt `gufo prompt`, C1/C2/C4 HTTP serving baselines, decode DRAM roofline math, and full GGUF tensor dtype maps for both checkpoints. |
| [`kernel-profiles-and-isa.md`](kernel-profiles-and-isa.md) | `rocprofv3` per-pass kernel tables (prefill d0/d32K, AR decode d0/d32K, MTP prefill catch-up & draft/verify for Q4 & Q8_0), stream overlap timelines, VGPR/LDS/scratch/spill resource audit, and 18 HSACO ISA mixes. |

## Profiling Caveat: `rocprofv3` + HIP Graph Replay

On ROCm 10.1 (`rocprofiler-sdk-10.1`), `rocprofv3 --kernel-trace` deadlocks when
`Executor::Run` (`src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp`)
executes `hipGraphLaunch` on decode passes (`-n >= 3` in `gufo bench`). Passing
`-n 2` in `gufo bench` (or `-n 4` in `gufo prompt` for MTP, where each distinct
draft width runs eagerly before graph replay) captures warmed eager decode and
verify passes with microsecond-exact per-kernel timestamps without hitting
`hipGraphLaunch`. Headline latency numbers always come from unprofiled runs.
