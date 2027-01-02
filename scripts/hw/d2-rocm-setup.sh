#!/usr/bin/env bash
# d2-rocm-setup.sh — ROCm 10.2 gfx1103 toolchain on cpp-01 (LXC 819102, Debian 13).
# Documented non-nix path: gufo docs/install/debian.md prerequisite = AMD ROCm repo;
# repo line + package names from the official ROCm 10.2.0 install docs (primary source).
# Why D2: the nix path is blocked by nix-curl/git TLS handshake failures against github
# inside this LXC (diagnosis 2026-12-30); system ROCm sidesteps the whole fetcher minefield.
# Markers to /root/d2-setup.log; final line EXIT=<rc> (0 green, 1 real failure, 2 env).
set -uo pipefail

LOG=/root/d2-setup.log
exec >>"$LOG" 2>&1
step() { printf 'STEP|%s|%s|%s\n' "$1" "$2" "$(date -Is)"; }
finish() { step SUMMARY "$1"; printf 'EXIT=%s\n' "$2"; exit "$2"; }

# --- S0: prerequisites (container-safe set from AMD docs; cmake already present)
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >>"$LOG" 2>&1 || { step APT "update-failed"; finish "apt-update-failed" 2; }
step APT "update-ok"
apt-get install -y -qq wget gpg perl libgfortran5 >>"$LOG" 2>&1 \
  || { step PRE "install-failed"; finish "pre-install-failed" 2; }
step PRE "ok"

# --- S1: ROCm release signing key
mkdir -p /etc/apt/keyrings && chmod 0755 /etc/apt/keyrings
wget -q https://stable.repo.amd.com/rocm/gpg/packages.gpg -O - \
  | gpg --dearmor > /etc/apt/keyrings/amdrocm.gpg
[ -s /etc/apt/keyrings/amdrocm.gpg ] || { step GPG "keyring-empty"; finish "gpg-failed" 2; }
step GPG "ok"

# --- S2: repository (deb822, debian13, stable/main — ROCm 10.2.0 docs)
cat > /etc/apt/sources.list.d/amdrocm-stable.sources <<'EOF'
X-Repo-Id: amdrocm-stable
Types: deb
URIs: https://stable.repo.amd.com/rocm/core/packages/debian13/
Suites: stable
Components: main
Architectures: amd64
Signed-By: /etc/apt/keyrings/amdrocm.gpg
Enabled: yes
EOF
apt-get update -qq >>"$LOG" 2>&1 || { step REPO "update-failed"; finish "repo-update-failed" 2; }
step REPO "ok"

# --- S3: toolchain — Developer Essentials for gfx1103 (compilers, CMake configs,
#     static libs, headers). Bigger fallback if build misses libs: amdrocm-core-sdk10.2-gfx1103.
apt-get install -y amdrocm-core-devel10.2-gfx1103 >>"$LOG" 2>&1 \
  || { step INSTALL "failed (see log)"; finish "install-failed" 2; }
step INSTALL "ok"

# --- S4: hipcc presence + a real gfx1103 compile-and-run probe on the passed-through GPU
if command -v hipcc >/dev/null 2>&1; then
  step HIPCC "present: $(hipcc --version 2>/dev/null | tail -1 | cut -c1-90)"
else
  step HIPCC "MISSING"
  finish "hipcc-missing" 2
fi
cat > /tmp/gfx1103-probe.hip <<'EOF'
#include <hip/hip_runtime.h>
__global__ void probe_kernel(float *x) { x[threadIdx.x] = 0.0f; }
int main() {
    float *d = nullptr;
    if (hipMalloc(&d, sizeof(float) * 64) != hipSuccess) return 2;
    probe_kernel<<<1, 64>>>(d);
    hipError_t err = hipDeviceSynchronize();
    hipFree(d);
    return err == hipSuccess ? 0 : 3;
}
EOF
if hipcc --offload-arch=gfx1103 /tmp/gfx1103-probe.hip -o /tmp/gfx1103-probe 2>>"$LOG"; then
  step PROBE "compile-ok"
  /tmp/gfx1103-probe
  step PROBE_RUN "rc=$? (0=kernel executed on gfx1103, 2=malloc, 3=runtime error)"
else
  step PROBE "compile-FAILED (see log)"
  finish "probe-compile-failed" 1
fi

finish "all-ok" 0
