// The batched activations of the prompt-pass GEMMs against the plain ones,
// bit for bit over all 2^32 F32 inputs (hip/nemochonk_activations.hpp): Relu2x8
// by its F32 values and their F16 roundings, Silu8 by its F32 values. A
// deliberately wrong coefficient must be found, so the comparison itself is
// checked. No model.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

#pragma clang fp contract(off)

#include "src/models/nemochonk_nano/hip/nemochonk_activations.hpp"

namespace {

namespace hipk = gufo::models::nemochonk::hipk;

constexpr unsigned kPerThread = 32, kThreads = 256;
constexpr std::uint32_t kPart = 1u << 28;  // inputs a launch

enum class Check : int { kRelu2, kSilu, kMutant };

/// The inputs base .. base + kPart, 32 a thread; adds the mismatches to *bad.
template<Check kCheck>
__global__ __launch_bounds__(kThreads) void CompareKernel(
    std::uint32_t base, unsigned long long* bad) {
  const std::uint32_t first =
      base + (blockIdx.x * kThreads + threadIdx.x) * kPerThread;
  unsigned n = 0;
  for (unsigned k = 0; k < kPerThread; k += 8) {
    float x[8], got[8];
    _Float16 half[8];
    for (int e = 0; e < 8; ++e)
      x[e] = __uint_as_float(first + k + e);
    if constexpr (kCheck == Check::kSilu) {
      for (int e = 0; e < 8; ++e)
        got[e] = x[e];
      hipk::Silu8(got);
    } else {
      hipk::Relu2x8(x, half, &got);
    }
    for (int e = 0; e < 8; ++e) {
      float want =
          kCheck == Check::kSilu ? hipk::Silu(x[e]) : hipk::Relu2(x[e]);
      asm("" : "+v"(want));  // rounded to F32 before the F16 conversion
      if constexpr (kCheck == Check::kMutant)  // one ulp off near 1.5
        if (x[e] == 1.5f)
          got[e] = __uint_as_float(__float_as_uint(got[e]) + 1);
      const bool nan = want != want && got[e] != got[e];
      n += !nan && __float_as_uint(want) != __float_as_uint(got[e]);
      if constexpr (kCheck != Check::kSilu)
        n += __builtin_bit_cast(std::uint16_t, half[e]) !=
             __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(want));
    }
  }
  if (n != 0)
    atomicAdd(bad, static_cast<unsigned long long>(n));
}

template<Check kCheck>
long long Mismatches() {
  unsigned long long* bad = nullptr;
  unsigned long long host = 0;
  if (hipMalloc(&bad, sizeof *bad) != hipSuccess ||
      hipMemset(bad, 0, sizeof *bad) != hipSuccess)
    return -1;
  for (std::uint32_t part = 0; part < 16; ++part)
    CompareKernel<kCheck>
        <<<kPart / kPerThread / kThreads, kThreads>>>(part * kPart, bad);
  const bool ok =
      hipMemcpy(&host, bad, sizeof host, hipMemcpyDeviceToHost) == hipSuccess &&
      hipGetLastError() == hipSuccess;
  (void)hipFree(bad);
  return ok ? static_cast<long long>(host) : -1;
}

}  // namespace

int main() {
  const long long relu2 = Mismatches<Check::kRelu2>();
  const long long silu = Mismatches<Check::kSilu>();
  const long long mutant = Mismatches<Check::kMutant>();
  std::printf(
      "relu2: %lld of 2^32 inputs differ\nsilu: %lld\n"
      "one wrong value is found: %s\n",
      relu2, silu, mutant == 1 ? "yes" : "no");
  const bool pass = relu2 == 0 && silu == 0 && mutant == 1;
  std::puts(pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
