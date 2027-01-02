#!/usr/bin/env bash
# clone-inputs.sh — local clones of github flake inputs (workaround for the
# TLS-broken nix fetcher in LXC 819102; revs from gufo flake.lock).
set -uo pipefail

clone_input() {
  local dir="$1" url="$2" rev="$3" head=""
  rm -rf "$dir"; mkdir -p "$dir"
  cd "$dir" || return 1
  git init -q .
  git remote add origin "$url"
  if GIT_TERMINAL_PROMPT=0 timeout 300 git fetch --depth 1 --quiet origin "$rev"; then
    git checkout --quiet FETCH_HEAD && head=$(git rev-parse HEAD)
  else
    echo "FALLBACK-FULL-CLONE $dir"
    cd .. && rm -rf "$dir"
    if GIT_TERMINAL_PROMPT=0 timeout 500 git clone --quiet "$url" "$dir" && cd "$dir" && git checkout --quiet "$rev"; then
      head=$(git rev-parse HEAD)
    fi
  fi
  rm -rf .git
  if [ -n "$head" ] && [ "$head" = "$rev" ]; then
    echo "OK $dir rev-match"
  else
    echo "FAIL $dir head=${head:-none}"
  fi
}

clone_input "/root/audio-cpp-src" "https://github.com/0xShug0/audio.cpp" "e3de8e3f3cbfac55ffa58df71426c41550a8598b" &
clone_input "/root/donnerkeule-src" "https://github.com/gufo-org/donnerkeule" "bc3fee1dad2a383a54b16dc75a786392f2c69dfe" &
clone_input "/root/nixpkgs-src" "https://github.com/NixOS/nixpkgs" "3ec636362e1816bc2f0888fa0fa2c69f1bc9e504" &
clone_input "/root/nixpkgs-rocm10-src" "https://github.com/gufo-org/nixpkgs" "1a6ba8bc6f744f7a843d025e46bc9911b4b6c37d" &
wait
echo CLONES-DONE
