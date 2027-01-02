#!/usr/bin/env bash
# gufo-hw-check.sh — gfx1103 hardware verification on the Phoenix machine
# (cpp-01 = pve91, LXC 819102, Radeon 780M). Read-only phases P1/P2 run
# anywhere; P3 (build) and P4 (run) need the HIP toolchain and are opt-in.
#
# Usage: gufo-hw-check.sh [--repo PATH] [--build] [--run]
# Exit:  0 = all requested phases green · 2 = prereqs missing (see ROW lines)
#        1 = a real check failed · 3 = wrong GPU (not gfx1103)
#
# Evidence lines are ROW|key|value (machine-readable); never bare numbers.
set -uo pipefail

REPO="${HOME}/gufo-src"
DO_BUILD=0
DO_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --build) DO_BUILD=1; shift ;;
    --run) DO_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

FAIL=0
MISSING=0
row() { printf 'ROW|%s|%s\n' "$1" "$2"; }
note_missing() { MISSING=$((MISSING + 1)); row "MISSING" "$1"; }

row DATE "$(date -Is 2>/dev/null)"
row HOST "$(hostname 2>/dev/null)"

# Self-check: the transport scrubber must not have left markers in this file.
MARKERS=$(grep -c '\[\[sg:' "$0" 2>/dev/null || true)
row SELFCHK_MASKED_TOKENS "${MARKERS:-1}"
[ "${MARKERS:-1}" != "0" ] && FAIL=$((FAIL + 1))

# ---------------------------------------------------------------- P1: IDENT
# The GPU must be gfx1103 (Phoenix/Hawk Point). Preferred source is the KFD
# topology; the DRM PCI ID is the fallback.
GFX_VER=""
CU_COUNT=""
for props in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  [ -r "$props" ] || continue
  v=$(awk -F'\t' '$1=="gfx_target_version"{print $2}' "$props" 2>/dev/null)
  c=$(awk -F'\t' '$1=="max_comp_units"{print $2}' "$props" 2>/dev/null)
  [ -n "$v" ] && GFX_VER="$v"
  [ -n "$c" ] && CU_COUNT="$c"
done
if [ -n "$GFX_VER" ]; then
  row IDENT_GFX_TARGET_VERSION "$GFX_VER"
  case "$GFX_VER" in
    1103*) row IDENT_VERDICT "gfx1103 confirmed via KFD" ;;
    *) row IDENT_VERDICT "NOT gfx1103 (KFD says $GFX_VER)"; exit 3 ;;
  esac
else
  PCI=$(cat /sys/class/drm/card*/device/device 2>/dev/null | head -1)
  row IDENT_PCI_DEVICE_ID "${PCI:-none}"
  row IDENT_VERDICT "no KFD topology readable; verify PCI ID by hand (780M expected)"
  row IDENT_NOTE "KFD missing - GPU access likely broken in this container"
  FAIL=$((FAIL + 1))
fi
[ -n "$CU_COUNT" ] && row IDENT_COMPUTE_UNITS "$CU_COUNT"

# Marketing name, when rocminfo is available (also proves the ROCm stack).
if command -v rocminfo >/dev/null 2>&1; then
  NAME=$(rocminfo 2>/dev/null | awk '/Marketing Name/{print $NF; exit}')
  row IDENT_MARKETING_NAME "${NAME:-unknown}"
else
  row IDENT_MARKETING_NAME "rocminfo absent"
fi

# --------------------------------------------------------------- P2: PREREQ
for tool in cmake hipcc rocminfo; do
  if command -v "$tool" >/dev/null 2>&1; then
    row PREREQ "$tool present ($(command -v "$tool"))"
  else
    note_missing "tool:$tool"
  fi
done
for tool in ninja make ccache nix; do
  command -v "$tool" >/dev/null 2>&1 && row PREREQ "$tool present" || row PREREQ "$tool absent (optional)"
done

# GPU device access: kfd needs the render group or root; dri nodes are 666.
if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then
  row PREREQ "dev-kfd rw-ok"
else
  note_missing "dev-kfd (root:render 660 - user needs render group)"
fi
[ -r /dev/dri/renderD128 ] && row PREREQ "dev-renderD128 readable" || note_missing "dev-renderD128"

FREE_KB=$(df -Pk "$(cd "$REPO" 2>/dev/null && pwd || echo /)" 2>/dev/null | awk 'NR==2{print $4}')
if [ -n "${FREE_KB:-}" ] && [ "$FREE_KB" -ge $((25 * 1024 * 1024)) ]; then
  row PREREQ "disk-free-kb $FREE_KB (>=25GiB ok)"
else
  note_missing "disk-space (need ~25GiB for ROCm+build; free: ${FREE_KB:-unknown}kb)"
fi

if [ -d "$REPO/.git" ]; then
  row PREREQ "repo present at $REPO"
  row PREREQ "repo-head $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unreadable)"
else
  note_missing "repo (not a git checkout: $REPO)"
fi

# --------------------------------------------------------------- P3: BUILD
if [ "$DO_BUILD" = "1" ]; then
  if [ "$MISSING" = "0" ] && [ -d "$REPO/.git" ]; then
    row BUILD "start preset=gpu-test repo=$REPO"
    if (cd "$REPO" && cmake --preset gpu-test >/tmp/gufo-cfg.log 2>&1 &&
        cmake --build --preset gpu-test --parallel 4 >>/tmp/gufo-cfg.log 2>&1); then
      row BUILD "ok (log /tmp/gufo-cfg.log)"
    else
      row BUILD "FAILED (tail below)"; FAIL=$((FAIL + 1))
      tail -5 /tmp/gufo-cfg.log 2>/dev/null | while IFS= read -r l; do row BUILD_LOG "$l"; done
    fi
  else
    row BUILD "skipped (prereqs missing: $MISSING)"
  fi
fi

# ----------------------------------------------------------------- P4: RUN
if [ "$DO_RUN" = "1" ]; then
  BENCH=$(find "$REPO/build" -maxdepth 3 -type f -name 'gufo-kernel-bench*' -perm -u+x 2>/dev/null | head -1)
  PETEST=$(find "$REPO/build" -maxdepth 3 -type f -name '*prompt_encoder*test*' -perm -u+x 2>/dev/null | head -1)
  GUFODBIN=$(find "$REPO/build" -maxdepth 3 -type f -name 'gufo' -perm -u+x 2>/dev/null | head -1)
  if [ -n "$BENCH" ]; then
    OUT=$("$BENCH" 2>&1 | tail -20); rc=$?
    row RUN_KERNEL_BENCH "rc=$rc"
    printf '%s\n' "$OUT" | while IFS= read -r l; do row RUN_KERNEL_BENCH_LOG "$l"; done
    [ "$rc" != "0" ] && FAIL=$((FAIL + 1))
  else
    note_missing "run:gufo-kernel-bench (build first)"
  fi
  if [ -n "$PETEST" ]; then
    OUT=$("$PETEST" 2>&1 | tail -20); rc=$?
    row RUN_PE_ANALYTIC "rc=$rc"
    printf '%s\n' "$OUT" | while IFS= read -r l; do row RUN_PE_ANALYTIC_LOG "$l"; done
    [ "$rc" != "0" ] && FAIL=$((FAIL + 1))
  else
    note_missing "run:prompt_encoder test (build first)"
  fi
  if [ -n "$GUFODBIN" ]; then
    OUT=$("$GUFODBIN" diagnose 2>&1 | tail -30); rc=$?
    row RUN_DIAGNOSE "rc=$rc"
    printf '%s\n' "$OUT" | while IFS= read -r l; do row RUN_DIAGNOSE_LOG "$l"; done
  else
    note_missing "run:gufo diagnose (build first)"
  fi
fi

# ---------------------------------------------------------------- SUMMARY
row SUMMARY "fail=$FAIL missing=$MISSING"
if [ "$FAIL" != "0" ]; then exit 1; fi
if [ "$MISSING" != "0" ]; then exit 2; fi
exit 0
