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

## Milestones & Gitea rule

- M0 toolchain ready on cpp-01 — **done 2026-12-30**: `amdrocm-core-dev10.1-gfx1103`
  installed; `hipcc --offload-arch=gfx1103` compiled a minimal kernel that then
  **executed on the passthrough GPU** (`PROBE_RUN rc=0`). → M1 build green
  [chain running: XRT + gpu-test configure/build] → M2 hardware gates green →
  M3 diagnose correct + final report.
- Rule (Dieter, 2026-12-30): after every milestone, document the changes and
  push them to Gitea.

## Version note

ROCm 10.1.0 (pin-matched); 10.2.0 available as a fallback if ever needed.
The toolchain is system packages rather than the nix-pinned closure — any
deviation from the flake environment is recorded here.
