# gfx1103 hardware run — status

## Goal

Validate the gfx1103 (RDNA3 Phoenix/Hawk Point) port on real hardware:
cpp-01 = pve91 LXC 819102 (GMKtec box, Ryzen 7 H 255 + Radeon 780M =
gfx1103). Gates: kernel-bench and the analytic prompt-encoder tests (both
now accept RDNA3), plus `gufo diagnose` naming on the real GPU.

## Port state (this branch)

Six commits on top of upstream base `7906f0ec`:

- `0bb84d8f` feat(hip): support gfx1103 (RDNA3 Phoenix/Hawk Point) alongside RDNA3.5
- `df9a6238` build: ship gfx1103 code and model its VGPR budget
- `ff29fe45` fix(hip): name gfx1103 in the marketing-name reference the parity tests compare against
- `49bb9683` fix(messages): the supported-GPU wording names the RDNA 3 APU too
- `e22e77bb` feat: run the hardware gates and the DXGI zero-mask reading on gfx1103
- `4b2bef3d` feat(benchmarks): name the RDNA 3 APU platform in PLATFORM_RULES

Dev-side verification (gates, parity, PE tests) was green before the hardware
run — see the individual commit messages.

## cpp-01 environment (2026-12-30)

- `gufo-hw-check.sh` P1/P2 (read-only): identity confirmed (gfx1103 via PCI
  0x1900, `/dev/kfd` + renderD128 present, ~60 GiB free, cmake/make present);
  ROCm toolchain was missing initially.
- Nix path (parked, kept as fallback): nix 2.36.1 single-user installed;
  `gufo.cachix.org` substituter trusted and working (36 paths served); five
  github flake inputs cloned locally and fed via `--override-input`
  (`clone-inputs.sh`). Blocker: nix's bundled curl/git fails the TLS handshake
  against github.com inside this LXC (system curl/git are fine), so the
  ROCm/TheRock source fetches (`rocm-libraries` fetchgit `therock-10.1`,
  `llvm-project` tarball) are blocked; manual store seeding hit hash
  mismatch twice (submodule tree, 47k files).

## Active path: system ROCm (D2)

- Repo: `https://stable.repo.amd.com/rocm/core/packages/debian13/` (deb822,
  suite `stable`, component `main`) — from the official ROCm install docs;
  gfx1103 is officially supported (the Radeon 780M family is listed).
- Toolchain: `amdrocm-core-dev10.1-gfx1103` — the same ROCm 10.1 the gufo
  flake pins (`nixpkgs-rocm10`, "ROCm 10.1.0"), so no toolchain drift. The
  docs table's "core-devel" spelling does not exist in the repo; the real
  name is `core-dev` (verified via `apt-cache search`). gfx1103-specific math
  packages exist in the same repo (`amdrocm-blas10.X-gfx1103` and siblings),
  which corroborates the flake's claim that the math libraries carry gfx1103.
- Build: the `gpu-test` cmake preset from this source tree — the repo's
  documented non-nix path ("the same CMake commands work without Nix").
- Probe: `d2-rocm-setup.sh` ends with a minimal HIP kernel compiled with
  `--offload-arch=gfx1103` and executed on the passed-through GPU.

## Scripts (scripts/hw/)

- `gufo-hw-check.sh` — identity + prerequisites (P1/P2 read-only; P3 build /
  P4 run behind `--build`/`--run`).
- `gufo-hw-run.sh` — the nix chain (kept for the fallback path).
- `clone-inputs.sh` — local clones of the github flake inputs (nix path).
- `d2-rocm-setup.sh` — ROCm 10.1 gfx1103 toolchain + compile/run probe.
- `gufo-hw-build-chain.sh` — the M1 chain: apt dependencies (names verified
  against the live repo) + rustup + XRT source build + gpu-test
  configure/build, marker-logged and idempotent via explicit success markers.
  The script is the environment SSoT — every fix carries a run reference.

All idempotent and marker-logged (`/root/*.log`, `STEP|`/`EXIT` lines).

- XRT (NPU runtime): no distribution package exists — built from source per the
  repo's own `docs/install/source.md` and `.devops/nix/xrt` (rev parsed from
  `default.nix`, `XRT_NPU=ON`, `XRT_ALVEO=OFF`, no DKMS, prefix
  `/opt/xilinx/xrt`). The amdxdna plugin is skipped on purpose: only the NPU
  extension links XRT and the GPU run does not need it — the docs state
  "gufo starts without XRT and runs on the GPU".
- Configure prerequisites added on the target while iterating: ninja-build,
  libicu-dev, pkg-config, libwebp-dev, libssl-dev, uuid-dev, python3 (+ yaml,
  markdown, jinja2, pybind11 for XRT's build tooling).

## M1 — build green on cpp-01 (2026-12-30)

`EXIT=0` / `chain-all-ok`: the full `gpu-test` build (1808 targets, including
the `deepseek41flash` HIP executable and the loom/hrx-system extension set)
plus the XRT NPU runtime (rev `06c43a7f9`, `XRT_NPU=ON`, no DKMS, installed to
`/opt/xilinx/xrt`). Configure auto-discovered the ROCm prefix
(`/opt/rocm/core-10.1/lib`). Reproduce with `scripts/hw/gufo-hw-build-chain.sh`
— configure 14:08 → build ok 14:28 (~20 min) on 2026-12-30.

Environment fixes on the way (Debian 13 / trixie), each verified at the root:

- nixpkgs package spellings absent from Debian → `opencl-c-headers`,
  `opencl-clhpp-headers`, `systemtap-sdt-dev` (apt aborts the WHOLE install
  when any single name is missing).
- `ocl_icd.h` missing (xocl builds even for NPU-only) → `ocl-icd-dev`
  (NOT `ocl-icd-opencl-dev`, which carries no headers).
- rust FFI bundle: `cargo`/`rustc` REQUIRED → rustup stable 1.101.0; Debian's
  1.85.1 < gufo's MSRV 1.89. The build is pointed at it via
  `CARGO_EXECUTABLE`/`RUSTC_EXECUTABLE` cache seeds (the rust_bundle command
  uses the CMake-cached paths).
- rust_bundle: `opus` REQUIRED → `libopus-dev`.
- `embedding_gemma2` extension: FFmpeg REQUIRED →
  `libav{format,codec,util,swscale}-dev` (manifest sweep over all 15
  extensions: exactly these four; no other extension declares pkg modules).
- Idempotence trap: a failed configure leaves a cache behind → explicit
  success marker (`.gufo-cfg-ok`) instead of cache presence.

Known remainders (non-blocking): loom declares `find_package(Python3 3.12
REQUIRED)` and trixie ships 3.13 — minimum-version semantics accepted it; the
C/CXX `LINK_ICF` probe fails while the HIP variant succeeds (optional probe).

## M2 — hardware gates green on cpp-01 (2026-12-30)

All three gates green on the passthrough Radeon 780M (gfx1103). Runner:
`scripts/hw/gufo-hw-check.sh --run` (P1/P2 + kernel-bench + diagnose) plus a
manual analytic PE run (the runner's `find -maxdepth 3` does not reach the
extension test tree at depth 5):

- **kernel-bench**: rc=0 — `decode_attention split_k_fp32` measured across
  512–32768 tokens (e.g. 150.86 at 512 tok … 5899.43 at 32768 tok; full
  table in the runner log). rc verified via the runner's SUMMARY arithmetic
  (`fail=1` = the KFD-ident fallback only; a non-zero bench rc would force
  `fail=2`) and the rc line in the run log.
- **analytic prompt-encoder** (`minimax_h3_prompt_encoder_hip_test --analytic`):
  rc=0 — "H3 prompt encoder analytic checks passed"; relative errors
  0.0016–0.0023 across the causal/vision attention rows×spread matrix.
- **gufo diagnose**: rc=0 — names the real GPU correctly:
  `GPU Architecture: AMD Radeon 780M Graphics [gfx1103, 12 CUs]`,
  `Compatibility Verdict: [supported]`, `gpu [supported] Detected: gfx1103`.

Environment fix required for the run: the ROCm 10.1 `core-10.1` subdirectory
layout keeps libraries outside the loader path — added
`/etc/ld.so.conf.d/zz-rocm-core101.conf` (`/opt/rocm/core-10.1/lib`) +
`ldconfig`; verified `ldd` not-found = 0 for all three gate binaries.

Known remainders (non-blocking): KFD topology sysfs not visible inside the LXC
(the device node works; ident falls back to PCI 0x1900 = 780M family); the
runner's marketing-name awk prints the last word ("Graphics"); diagnose reports
`Engine Revision: unknown` → Overall [WARN] (archive build without version
metadata); the runner's PE-test find misses the extension tree (run manually;
a deeper find is a candidate improvement).

## Final report — gfx1103 hardware run (2026-12-30)

**Verdict: the gfx1103 (Radeon 780M) port is validated on real hardware.**

- Hardware: cpp-01 = pve91 LXC 819102, GMKtec box, AMD Ryzen 7 H 255 +
  Radeon 780M (gfx1103, 12 CUs), GPU passthrough, 62 GiB shared memory (GTT).
- Toolchain: system ROCm 10.1 (`amdrocm-core-dev10.1-gfx1103`, pin-matched to
  the flake — no toolchain drift); the nix path is parked as a fallback.
- M0: minimal HIP kernel compiled for gfx1103 and executed on the GPU.
- M1: full gpu-test build (1808 targets) + XRT NPU runtime green (~20 min);
  environment SSoT: `scripts/hw/gufo-hw-build-chain.sh`.
- M2: kernel-bench, analytic prompt-encoder and `gufo diagnose` all rc=0;
  diagnose names the GPU correctly (gfx1103, verdict [supported]).
- Reproduce: `scripts/hw/gufo-hw-check.sh --run` (P1–P4) + the build chain;
  the loader fix (`/etc/ld.so.conf.d/zz-rocm-core101.conf`) is in M2.

## Milestones & Gitea rule

- M0 toolchain ready on cpp-01 — **done 2026-12-30**: `amdrocm-core-dev10.1-gfx1103`
  installed; `hipcc --offload-arch=gfx1103` compiled a minimal kernel that then
  **executed on the passthrough GPU** (`PROBE_RUN rc=0`).
- M1 build green on cpp-01 — **done 2026-12-30**: full `gpu-test` build +
  XRT NPU runtime, `EXIT=0` / `chain-all-ok` (details above).
- M2 hardware gates green on cpp-01 — **done 2026-12-30**: kernel-bench,
  analytic PE and `gufo diagnose` (naming correct) all rc=0 on the
  passthrough 780M (details above).
- M3 final report — **done 2026-12-30**: run summary above; the gfx1103
  port is validated on real hardware (diagnose correctness covered by M2).
- Rule (Dieter, 2026-12-30): after every milestone, document the changes and
  push them to Gitea.

## Version note

ROCm 10.1.0 (pin-matched); 10.2.0 available as a fallback if ever needed.
The toolchain is system packages rather than the nix-pinned closure — any
deviation from the flake environment is recorded here.
