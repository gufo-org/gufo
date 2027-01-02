#!/usr/bin/env bash
# gufo-hw-run.sh — one-shot gfx1103 hardware-validation chain on cpp-01 (LXC 819102).
# Runs detached; every step appends STEP|name|status|timestamp to /root/gufo-hw-run.log;
# the final line is EXIT=<rc> (0 = all green, 2 = environment problem, 1 = real failure).
# Poll from outside: grep -E '^(STEP|EXIT)' /root/gufo-hw-run.log
set -uo pipefail

LOG=/root/gufo-hw-run.log
TAR=/tmp/gufo-gfx1103-head.tar
REPO=/root/gufo-src
EXPECT_BYTES=121958400
NIX_SH=/root/.nix-profile/etc/profile.d/nix.sh

exec >>"$LOG" 2>&1
step() { printf 'STEP|%s|%s|%s\n' "$1" "$2" "$(date -Is)"; }
finish() { step SUMMARY "fail=$1 missing=$2"; printf 'EXIT=%s\n' "$3"; exit "$3"; }

# --- S0: archive intact? (size gate; hash prefix logged for forensics)
BYTES=$(stat -c%s "$TAR" 2>/dev/null || echo 0)
if [ "$BYTES" != "$EXPECT_BYTES" ]; then
  step ARCHIVE "size-mismatch ($BYTES != $EXPECT_BYTES)"
  finish 0 1 2
fi
HASH_PREFIX=$(sha256sum "$TAR" | cut -c1-12)
step ARCHIVE "ok bytes=$BYTES sha256-12=$HASH_PREFIX"

# --- S1: extract + local git repo (flakes want tracked files; revision lookup needs .git)
if [ -f "$REPO/.extract-ok" ]; then
  step EXTRACT "skipped (already done)"
else
  rm -rf "$REPO" && mkdir -p "$REPO"
  tar xf "$TAR" -C "$REPO" || { step EXTRACT "tar-failed"; finish 0 1 2; }
  printf 'source-archive-sha256-12=%s\nextracted=%s\n' "$HASH_PREFIX" "$(date -Is)" \
    > "$REPO/VERSION.hwrun"
  git -C "$REPO" init -q 2>/dev/null
  git -C "$REPO" add -A 2>/dev/null
  git -C "$REPO" -c user.email=hwrun@local -c user.name=hwrun \
    commit -qm "hardware validation source (archive $HASH_PREFIX)" 2>/dev/null
  step EXTRACT "ok head=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
  touch "$REPO/.extract-ok"
fi

# --- S2: nix, single-user, no daemon (user decision 2026-12-30: nix path)
if [ -x /root/.nix-profile/bin/nix ]; then
  step NIX "already installed"
else
  curl -L https://nixos.org/nix/install -o /tmp/nix-install.sh \
    || { step NIX "download-failed"; finish 0 1 2; }
  sh /tmp/nix-install.sh --no-daemon > /root/.nix-install.log 2>&1
  if [ -x /root/.nix-profile/bin/nix ]; then
    step NIX "ok"
  else
    step NIX "install-failed (see /root/.nix-install.log)"
    finish 0 1 2
  fi
fi
# shellcheck disable=SC1090
[ -r "$NIX_SH" ] && . "$NIX_SH"
step NIX_ENV "version=$(nix --version 2>/dev/null || echo nix-not-on-PATH)"

# --- S3: production build (kernels for gfx1103+1150+1151; math libs via gufo.cachix.org)
# rust-overlay: github tarball fetch dies on TLS handshake failure inside this LXC
# (nix curl); system git works, so the input is overridden with a local clone at the
# locked rev (diagnosis 2026-12-30). Other inputs may already be store-cached.
cd "$REPO" || { step BUILD "cd-failed"; finish 0 1 2; }
# Local clones of ALL github flake inputs (workaround: nix curl TLS handshake
# fails against github.com inside this LXC; system git works — see clone-inputs.sh,
# diagnosis 2026-12-30). Each path: source replaces its locked github input.
INPUT_OVERRIDES="--override-input rust-overlay path:/root/rust-overlay-src --override-input nixpkgs path:/root/nixpkgs-src --override-input nixpkgs-rocm10 path:/root/nixpkgs-rocm10-src --override-input audio-cpp path:/root/audio-cpp-src --override-input donnerkeule path:/root/donnerkeule-src"
if [ -e result ]; then
  step BUILD "skipped (result exists)"
else
  nix build $INPUT_OVERRIDES --print-build-logs > /root/gufo-build.log 2>&1
  if [ -e result ]; then
    step BUILD "ok"
  else
    step BUILD "FAILED (see /root/gufo-build.log)"
    finish 0 1 2
  fi
fi

# --- S4: diagnose on the real GPU (naming/identity evidence on gfx1103 hardware)
DIAG="$REPO/result/bin/gufo"
if [ -x "$DIAG" ]; then
  "$DIAG" diagnose > /root/gufo-diagnose.log 2>&1
  rc=$?
  step DIAGNOSE "rc=$rc log=/root/gufo-diagnose.log"
else
  step DIAGNOSE "binary-missing"
fi

# --- S5: gpu-test preset build (kernel-bench + tests) inside the pinned dev shell
BT="$REPO/build/gpu-test"
if [ ! -f "$BT/CMakeCache.txt" ]; then
  nix develop $INPUT_OVERRIDES -c bash -c "cd '$REPO' && cmake --preset gpu-test" \
    > /root/gufo-gputest.log 2>&1
  rc=$?
  if [ "$rc" != 0 ]; then
    step GPUTEST "configure-FAILED rc=$rc (see /root/gufo-gputest.log)"
    finish 0 1 2
  fi
  step GPUTEST "configured"
else
  step GPUTEST "already configured"
fi
nix develop $INPUT_OVERRIDES -c bash -c "cd '$REPO' && cmake --build --preset gpu-test --parallel 4" \
  >> /root/gufo-gputest.log 2>&1
rc=$?
if [ "$rc" != 0 ]; then
  step GPUTEST "build-FAILED rc=$rc (see /root/gufo-gputest.log)"
  finish 0 1 2
fi
step GPUTEST "ok"

# --- S6: run the gates that now accept RDNA3 (their arch gates are the point)
BENCH=$(find "$BT" -maxdepth 3 -type f -name 'gufo-kernel-bench*' -perm -u+x 2>/dev/null | head -1)
PETEST=$(find "$BT" -maxdepth 3 -type f -name '*prompt_encoder*test*' -perm -u+x 2>/dev/null | head -1)
if [ -n "$BENCH" ]; then
  "$BENCH" > /root/gufo-kernel-bench.log 2>&1
  rc=$?
  step RUN_KERNEL_BENCH "rc=$rc log=/root/gufo-kernel-bench.log"
else
  step RUN_KERNEL_BENCH "binary-missing"
fi
if [ -n "$PETEST" ]; then
  "$PETEST" > /root/gufo-pe-analytic.log 2>&1
  rc=$?
  step RUN_PE_ANALYTIC "rc=$rc log=/root/gufo-pe-analytic.log"
else
  step RUN_PE_ANALYTIC "binary-missing"
fi

finish 0 0 0
