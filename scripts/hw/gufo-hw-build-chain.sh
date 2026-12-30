#!/usr/bin/env bash
# hw-build-chain.sh — M1 build chain on cpp-01 (LXC 819102):
#   S1 XRT (pinned rev, NPU-only, no DKMS) per gufo .devops/nix/xrt/{default,xrt}.nix —
#      rev is parsed from the repo file on this host, nothing hardcoded.
#      Only headers + libxrt_coreutil are needed to build; the amdxdna plugin is
#      skipped (docs: gufo runs on the GPU without XRT; only the NPU extension
#      links it, and NPU is not exercised by this hardware run).
#   S2 gufo configure (gpu-test preset, gfx1103 target, ROCm prefix auto-discovered)
#   S3 gufo build (M1 = build green).
# Markers: /root/hw-build-chain.log (STEP| lines), final EXIT=<rc>
# (0 green, 1 build/configure failed, 2 environment problem).
set -uo pipefail

LOG=/root/hw-build-chain.log
SRC=/root/gufo-src
exec >>"$LOG" 2>&1
step() { printf 'STEP|%s|%s|%s\n' "$1" "$2" "$(date -Is)"; }
finish() { step SUMMARY "$1"; printf 'EXIT=%s\n' "$2"; exit "$2"; }

# --- S0: build dependencies — ALWAYS run (apt is a no-op when all present).
# They used to live inside the XRT-skip's else branch, so a run that found XRT
# already installed never installed newly added deps: the 5th run skipped
# rustc/cargo that way and failed configure again.
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq || { step DEPS "apt-update-failed"; finish "deps-failed" 2; }
# Package names verified against the live trixie repo 2026-12-30 (apt-cache
# show: 18/18 OK). The first attempt used nixpkgs spellings (opencl-headers,
# opencl-clhpp, libsystemtap-sdt-dev) which do not exist here — apt aborts the
# WHOLE install when any single name is missing. Debian names used instead:
# opencl-c-headers, opencl-clhpp-headers, systemtap-sdt-dev.
# ocl-icd-dev added after the first XRT build failed on missing ocl_icd.h:
# xocl builds even with XRT_NPU=ON/XRT_ALVEO=OFF, and the ICD dispatch header
# comes from ocl-icd-dev (NOT from ocl-icd-opencl-dev, which carries no headers).
# Rust toolchain: gufo's crates require rustc >= 1.89 (rust-version in their
# Cargo.toml); Debian 13 ships 1.85.1 — too old (the 8th run proved it with
# "rustc 1.85.1 is not supported by the following packages"). Rust therefore
# comes from rustup (stable, S0.5 below), NOT from apt — rustc/cargo were
# removed from this list after the 8th run.
# libopus-dev added after the 6th run: rust_bundle also does
# pkg_check_modules(OPUS REQUIRED ... opus) (rust_bundle/CMakeLists.txt:71).
# libav{format,codec,util,swscale}-dev added after the 7th run: extension
# discovery (extensions.lock, 15 extensions) — only embedding_gemma2 declares
# pkg_config modules, exactly four (src/models/embedding_gemma2/extension.json).
# Full manifest sweep 2026-12-30: no other extension requires pkg-config
# modules; all other REQUIRED find_package calls in subdirs are Python3
# (present; loom wants >=3.12, trixie ships 3.13).
apt-get install -y -qq libboost-all-dev opencl-c-headers opencl-clhpp-headers \
  ocl-icd-opencl-dev ocl-icd-dev rapidjson-dev libprotobuf-dev protobuf-compiler \
  libelf-dev libdrm-dev libsystemd-dev libcurl4-openssl-dev libcrypt-dev \
  libncurses-dev systemtap-sdt-dev python3-yaml python3-markdown \
  python3-jinja2 python3-pybind11 libopus-dev \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  || { step DEPS "install-failed"; finish "deps-failed" 2; }
step DEPS "ok"

# --- S0.5: Rust toolchain via rustup (gufo crates need rustc >= 1.89; Debian's
# 1.85.1 is too old). Idempotent; the build is pointed at these binaries via
# CARGO_EXECUTABLE/RUSTC_EXECUTABLE cache seeds in S2 — the rust_bundle build
# command uses the CMake-cached paths, so PATH order alone would not switch it.
if [ ! -x /root/.cargo/bin/cargo ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain stable --profile minimal \
    || { step RUSTUP "install-failed"; finish "rustup-failed" 2; }
fi
RUSTC_VER=$(/root/.cargo/bin/rustc --version 2>/dev/null) \
  || { step RUSTUP "rustc-not-working"; finish "rustup-failed" 2; }
step RUSTUP "ok $RUSTC_VER"

# --- S1: XRT (skip when already installed)
if [ -f /opt/xilinx/xrt/include/xrt/xrt_bo.h ]; then
  step XRT "already-installed"
else
  XRT_REV=$(grep -o 'xrtRev = "[a-f0-9]\{40\}"' "$SRC/.devops/nix/xrt/default.nix" \
    | grep -o '[a-f0-9]\{40\}' | head -1)
  [ -n "$XRT_REV" ] || { step XRT-REV "not-found"; finish "xrt-rev-failed" 2; }

  if [ ! -d /root/xrt-src/.git ]; then
    GIT_TERMINAL_PROMPT=0 git clone --quiet https://github.com/Xilinx/XRT.git /root/xrt-src \
      || { step XRT-CLONE "failed"; finish "xrt-clone-failed" 2; }
  fi
  cd /root/xrt-src || finish "xrt-cd-failed" 2
  git checkout --quiet "$XRT_REV" \
    || { step XRT-CHECKOUT "failed"; finish "xrt-checkout-failed" 2; }
  git submodule update --init --recursive --quiet \
    || { step XRT-SUBMODULE "failed"; finish "xrt-submodule-failed" 2; }
  step XRT-CLONE "ok rev=$(git rev-parse --short HEAD)"

  rm -rf build && mkdir -p build && cd build || finish "xrt-build-cd-failed" 2
  cmake ../src \
    -DCMAKE_INSTALL_PREFIX=/opt/xilinx/xrt -DXRT_INSTALL_PREFIX=/opt/xilinx/xrt \
    -DCMAKE_BUILD_TYPE=Release -DDISABLE_WERROR=ON \
    -DXRT_NPU=ON -DXRT_ALVEO=OFF \
    -DXRT_DKMS_DRIVER_SRC_BASE_DIR= -DXRT_DKMS_INSTALL_DIR=/opt/xilinx/xrt/share/xrt-dkms \
    -DXRT_UPSTREAM_DEBIAN=ON \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_BINDIR=bin -DCMAKE_INSTALL_INCLUDEDIR=include \
    -DXRT_ENABLE_PYXRT=OFF \
    || { step XRT-CMAKE "failed"; finish "xrt-cmake-failed" 2; }
  step XRT-CMAKE "ok"
  cmake --build . --parallel 16 || { step XRT-BUILD "failed"; finish "xrt-build-failed" 1; }
  cmake --install . || { step XRT-INSTALL "failed"; finish "xrt-install-failed" 1; }
  [ -f /opt/xilinx/xrt/include/xrt/xrt_bo.h ] \
    || { step XRT-VERIFY "header-missing"; finish "xrt-verify-failed" 1; }
  step XRT "ok"
fi

# --- S2: gufo configure (gpu-test preset + gfx1103 + discovered ROCm prefix)
cd "$SRC" || finish "src-cd-failed" 2
ROCM_CFG=$(find /opt/rocm -name hip-config.cmake 2>/dev/null | head -1)
if [ -n "$ROCM_CFG" ]; then
  ROCM_PREFIX=$(dirname "$(dirname "$(dirname "$ROCM_CFG")")")
  EXTRA="-DCMAKE_PREFIX_PATH=$ROCM_PREFIX"
else
  EXTRA=""
fi
# NOTE: CMakeCache.txt existing does NOT mean configure succeeded — a failed
# configure leaves a cache behind too (the 3rd run hit exactly this: a stale
# cache from an earlier manual failed configure made the script skip the
# correct reconfigure and the build died instantly). Use an explicit success
# marker instead; anything else forces a clean reconfigure.
if [ -f /root/.gufo-cfg-ok ]; then
  step GUFO-CFG "already-ok (marker)"
else
  rm -rf build/gpu-test
  # shellcheck disable=SC2086
  cmake --preset gpu-test -DCMAKE_HIP_ARCHITECTURES=gfx1103 $EXTRA \
    -DCARGO_EXECUTABLE=/root/.cargo/bin/cargo \
    -DRUSTC_EXECUTABLE=/root/.cargo/bin/rustc \
    || { step GUFO-CFG "failed"; finish "gufo-configure-failed" 1; }
  touch /root/.gufo-cfg-ok
  step GUFO-CFG "ok ${EXTRA:-prefix-default}"
fi

# --- S3: gufo build (M1)
if [ -f /root/.hw-build-ok ]; then
  step GUFO-BUILD "already-ok"
else
  cmake --build --preset gpu-test --parallel 16 \
    || { step GUFO-BUILD "failed"; finish "gufo-build-failed" 1; }
  touch /root/.hw-build-ok
  step GUFO-BUILD "ok"
fi

finish "chain-all-ok" 0
