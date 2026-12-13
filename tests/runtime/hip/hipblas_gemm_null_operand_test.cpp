// Null-operand test for the hipBLAS BF16 GEMM entry point,
// LaunchHipblasGEMMBF16.
//
// That function is the shared fall-through behind three shipped models (the
// qwen3_tts talker, the dflash verifier and qwen prefill): each tries its own
// hipBLASLt instance first, if any, and lands here when it declines. Two
// behaviours are pinned here.
//
//  1. Route: a valid dispatch runs on hipBLAS alone (no hipBLASLt plan is
//     resolved or read, so callers keep the output they had) and produces the
//     correct product. The hipBLASLt route is opt-in and pinned separately,
//     in hipblas_gemm_tuned_route_test.cpp.
//  2. Loud refusal: a null pointer is terminal. It throws instead of returning
//     with Y unwritten, so a caller can never read a stale buffer as a result.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops.hpp"
#include "src/runtime/hip/hip_utils.hpp"

namespace {

constexpr std::size_t kMatrixM = 256;
constexpr std::size_t kMatrixK = 256;
constexpr std::size_t kBatch = 4;
constexpr float kStaleSentinel = -12345.0F;

using gufo::hip::HipblasGemmRefusal;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::abort();
  }
}

std::uint16_t FloatToBf16Bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

struct Handle {
  hipblasHandle_t handle{nullptr};
  Handle() { HIPBLAS_CHECK(hipblasCreate(&handle)); }
  ~Handle() { (void)hipblasDestroy(handle); }
};

// Weights, activations and a Y buffer pre-filled with the stale marker, so a
// dispatch that returns without writing is visible as a buffer of sentinels.
struct Buffers {
  void* a_bf16{nullptr};
  void* x_bf16{nullptr};
  float* y{nullptr};

  Buffers() {
    std::vector<std::uint16_t> weights(kMatrixM * kMatrixK);
    for (std::size_t i = 0; i < weights.size(); ++i)
      weights[i] = FloatToBf16Bits(static_cast<float>(i % 7) - 3.0F);
    std::vector<std::uint16_t> activations(kBatch * kMatrixK);
    for (std::size_t i = 0; i < activations.size(); ++i)
      activations[i] = FloatToBf16Bits(static_cast<float>(i % 5) - 2.0F);

    HIP_CHECK(hipMalloc(&a_bf16, weights.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemcpy(a_bf16, weights.data(),
                        weights.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&x_bf16, activations.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemcpy(x_bf16, activations.data(),
                        activations.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    std::vector<float> stale(kBatch * kMatrixM, kStaleSentinel);
    HIP_CHECK(hipMalloc(&y, stale.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(y, stale.data(), stale.size() * sizeof(float),
                        hipMemcpyHostToDevice));
  }

  ~Buffers() {
    (void)hipFree(y);
    (void)hipFree(x_bf16);
    (void)hipFree(a_bf16);
  }

  std::vector<float> ReadY() const {
    std::vector<float> host(kBatch * kMatrixM, 0.0F);
    HIP_CHECK(hipMemcpy(host.data(), y, host.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    return host;
  }
};

// Y[row, batch] with the leading dimension the launch uses: M rows per token.
double ExpectedProduct(const std::vector<float>& weights,
                       const std::vector<float>& activations, std::size_t row,
                       std::size_t token) {
  double sum = 0.0;
  for (std::size_t i = 0; i < kMatrixK; ++i)
    sum += static_cast<double>(weights[row * kMatrixK + i]) *
           static_cast<double>(activations[token * kMatrixK + i]);
  return sum;
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cerr << "FAIL: no HIP device available for the route tier\n";
    return 1;
  }

  Handle handle;
  Buffers buffers;

  std::vector<float> host_weights(kMatrixM * kMatrixK);
  for (std::size_t i = 0; i < host_weights.size(); ++i)
    host_weights[i] = static_cast<float>(i % 7) - 3.0F;
  std::vector<float> host_activations(kBatch * kMatrixK);
  for (std::size_t i = 0; i < host_activations.size(); ++i)
    host_activations[i] = static_cast<float>(i % 5) - 2.0F;

  // Everything is good: the eligible dispatch runs, writes Y, and matches the
  // product computed here in double.
  gufo::hip::ResetHipblasLtPlanCounters();
  const std::uint64_t plans_before = gufo::hip::HipblasLtPlanResolutions() +
                                     gufo::hip::HipblasLtPlanCacheHits();
  gufo::hip::LaunchHipblasGEMMBF16(handle.handle, buffers.a_bf16,
                                   buffers.x_bf16, buffers.y, kBatch, kMatrixM,
                                   kMatrixK, nullptr);
  HIP_CHECK(hipDeviceSynchronize());

  const std::uint64_t plans_after = gufo::hip::HipblasLtPlanResolutions() +
                                    gufo::hip::HipblasLtPlanCacheHits();
  Expect(plans_after == plans_before,
         "the hipBLAS entry point resolved or read a hipBLASLt plan");
  Expect(gufo::hip::HipblasGemmRefusals(HipblasGemmRefusal::kNullInput) == 0,
         "an eligible dispatch was refused for pointers it had");

  const std::vector<float> written = buffers.ReadY();
  std::size_t stale_rows = 0;
  for (const float value : written)
    if (value == kStaleSentinel)
      ++stale_rows;
  Expect(stale_rows == 0, "the dispatch left part of Y unwritten");
  double worst = 0.0;
  for (std::size_t row = 0; row < kMatrixM; ++row) {
    for (std::size_t token = 0; token < kBatch; ++token) {
      const double expected =
          ExpectedProduct(host_weights, host_activations, row, token);
      const double error = std::fabs(
          expected - static_cast<double>(written[token * kMatrixM + row]));
      if (error > worst)
        worst = error;
    }
  }
  Expect(worst < 1.0, "the BF16 projection is wrong (max abs error " +
                          std::to_string(worst) + ")");

  // A refused dispatch is loud and leaves nothing to be read as a result: it
  // throws, so the caller cannot reach the buffer at all.
  const std::uint64_t refusals_before =
      gufo::hip::HipblasGemmRefusals(HipblasGemmRefusal::kNullInput);
  bool threw = false;
  try {
    gufo::hip::LaunchHipblasGEMMBF16(handle.handle, nullptr, buffers.x_bf16,
                                     buffers.y, kBatch, kMatrixM, kMatrixK,
                                     nullptr);
  } catch (const std::runtime_error& error) {
    threw = true;
    const std::string what = error.what();
    Expect(what.find("null weight") != std::string::npos,
           "the refusal message does not name the bad pointer: " + what);
    Expect(what.find("Y left unwritten") != std::string::npos,
           "the refusal message does not say Y was left unwritten: " + what);
  }
  Expect(threw, "a null weight pointer returned instead of throwing");
  Expect(gufo::hip::HipblasGemmRefusals(HipblasGemmRefusal::kNullInput) ==
             refusals_before + 1,
         "the thrown refusal was not counted exactly once");

  const std::vector<float> after_refusal = buffers.ReadY();
  std::size_t untouched = 0;
  for (std::size_t i = 0; i < after_refusal.size(); ++i)
    if (after_refusal[i] == written[i])
      ++untouched;
  Expect(untouched == after_refusal.size(),
         "the refused dispatch modified Y before refusing");

  std::cout << "hipblas_gemm_null_operand_test passed on gfx1151.\n";
  return 0;
}
