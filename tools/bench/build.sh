#!/usr/bin/env bash
# Compile the standalone RDNA 3.5 microbenchmarks with hipcc.
#
# --arch selects the target (default gfx1151); gfx1150 is Strix Point.
#
# hipcc invokes the raw HIP clang++, not the Nix cc wrapper, so the include and
# library search paths that `nix develop` exports through NIX_CFLAGS_COMPILE /
# NIX_LDFLAGS have to be forwarded explicitly.
#
#   nix develop -c tools/bench/build.sh [--arch=gfx1150] [name ...]
#
# With no arguments every *.hip under tools/bench is built into /tmp.
set -euo pipefail

cd "$(dirname "$0")/../.."

# shellcheck disable=SC2206
read -r -a cflags <<<"${NIX_CFLAGS_COMPILE:-}"
read -r -a ldflags <<<"${NIX_LDFLAGS:-}"

inc=()
for f in "${cflags[@]}"; do
  case "$f" in
    -isystem | -I) ;;
    /*) inc+=("-isystem" "$f") ;;
    -I*) inc+=("$f") ;;
  esac
done
lib=()
for f in "${ldflags[@]}"; do
  case "$f" in
    -L | -rpath) ;;
    /*) lib+=("-L$f" "-Wl,-rpath,$f") ;;
    -L*) lib+=("$f") ;;
  esac
done

arch=gfx1151
targets=()
for arg in "$@"; do
  case "$arg" in
    --arch=*) arch="${arg#--arch=}" ;;
    -h|--help) echo "usage: $(basename "$0") [--arch=gfxNNNN] [name ...]"; exit 0 ;;
    *) targets+=("$arg") ;;
  esac
done

if [ ${#targets[@]} -eq 0 ]; then
  for f in tools/bench/*.hip; do
    targets+=("$(basename "$f" .hip)")
  done
fi

for t in "${targets[@]}"; do
  if [[ "$t" == *.hip ]]; then
    src="$t"
    t="$(basename "$t" .hip)"
  else
    src="tools/bench/${t}.hip"
  fi
  out="/tmp/${t}"
  extra=()
  if grep -q "hipblas" "$src"; then
    extra+=(-lhipblas -lhipblaslt -lrocblas)
  fi
  echo "==> $src -> $out"
  compile=(hipcc -O3 "--offload-arch=${arch}" -std=c++20
    -I. -I./include "${inc[@]}" -Rpass-analysis=kernel-resource-usage)
  if [[ "$src" -ef tools/qwen27b/dflash_gemm_bench.hip ||
        "$src" -ef tools/bench/low_rank_bench.hip ]]; then
    # Exact projection comparisons and timings of production kernels compiled
    # into the probe use the production compiler optimization level.
    compile[1]=-O2
  fi
  native_sources=()
  if [[ "$src" -ef tools/qwen27b/dflash_gemm_bench.hip ||
        "$src" -ef tools/qwen27b/prefill_gemm_bench.hip ]]; then
    native_sources+=(src/families/qwen/kernels/small_batch_wave64.hip)
    native_sources+=(src/families/qwen/kernels/small_batch_quant16_wave64.hip)
    native_sources+=(src/families/qwen/kernels/bf16_prefill_wave64.hip)
  fi
  if [[ "$src" -ef tools/qwen27b/prefill_gemm_bench.hip ]]; then
    native_sources+=(src/families/qwen/kernels/prefill_quant_wave64.hip)
  fi
  if ((${#native_sources[@]})); then
    # HIP helpers and their callers must share the native wave size.
    objects="$(mktemp -d "/tmp/${t}.XXXXXX")"
    trap 'rm -rf "$objects"' EXIT
    (
      "${compile[@]}" -c "$src" -o "$objects/main.o" || exit 1
      native_objects=()
      for unit in "${native_sources[@]}"; do
        object="$objects/$(basename "$unit").o"
        native_extra=()
        if [[ "$unit" == src/families/qwen/kernels/small_batch_quant16_wave64.hip ]]; then
          native_extra+=(-Xarch_device -mllvm=-amdgpu-sched-strategy=iterative-ilp)
        elif [[ "$unit" == src/families/qwen/kernels/bf16_prefill_wave64.hip ]]; then
          native_extra+=(-fno-slp-vectorize)
        fi
        "${compile[@]}" -DENGINE_ENABLE_HIP=1 -mwavefrontsize64 \
          "${native_extra[@]}" \
          -c "$unit" -o "$object" || exit 1
        native_objects+=("$object")
      done
      if [[ "$src" -ef tools/qwen27b/prefill_gemm_bench.hip ]]; then
        "${compile[@]}" -c src/runtime/quant/ggml_dequant.cpp \
          -o "$objects/quant.o" || exit 1
        native_objects+=("$objects/quant.o")
      fi
      hipcc "--offload-arch=${arch}" "${lib[@]}" \
        "$objects/main.o" "${native_objects[@]}" "${extra[@]}" -o "$out"
    ) 2>"/tmp/${t}.build.log" ||
      { tail -40 "/tmp/${t}.build.log"; exit 1; }
    rm -rf "$objects"
    trap - EXIT
  else
    "${compile[@]}" "${lib[@]}" \
      "$src" "${extra[@]}" -o "$out" 2>"/tmp/${t}.build.log" ||
      { tail -40 "/tmp/${t}.build.log"; exit 1; }
  fi
  grep -E "Function Name|VGPRs:|Occupancy|VGPRs Spill|LDS Size" \
    "/tmp/${t}.build.log" | sed 's/.*remark: //; s/ \[-Rpass.*//' \
    >"/tmp/${t}.res.txt" || true
done
echo "ok"
