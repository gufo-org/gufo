// Route test for the opt-in hipBLASLt path of the shared BF16 GEMM entry
// point, LaunchHipblasGEMMBF16.
//
// The helper serves every BF16 projection in the tree (qwen prefill arena,
// the dflash verifier, the qwen3_tts talker) and in the linked out-of-tree
// extensions. hipBLASLt's cached Tensile plan beats the hipBLAS default by
// several times at projection shapes, but it changes the accumulation order,
// so the route is opt-in (prefer_tuned) and bounded by the prefill arena's
// own shape policy, models::qwen::ShouldUseHipblasLtBf16Gemm. Three
// behaviours are pinned here.
//
//  1. Default: an eligible big-shape dispatch without the flag resolves no
//     hipBLASLt plan -- the fork's numerics lock: callers keep the output
//     they had.
//  2. Opt-in: the same shape with prefer_tuned resolves or reads a plan, and
//     still produces the correct product.
//  3. Policy bound: prefer_tuned at a sub-predicate shape resolves no plan;
//     the arena's m/k gate and batch regime decide, not the flag alone.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops.hpp"
#include "src/runtime/hip/hip_utils.hpp"

namespace {

constexpr std::size_t kEligibleM = 1024;
constexpr std::size_t kEligibleK = 1024;
constexpr std::size_t kBatch = 2;
constexpr std::size_t kSmallM = 256;
constexpr float kStaleSentinel = -12345.0F;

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

// Weights [m, k] and activations [batch, k] in BF16, plus a Y buffer that
// starts filled with the stale marker so an unwritten result is visible.
struct Buffers {
  std::size_t m{0};
  std::size_t k{0};
  std::size_t batch{0};
  void* a_bf16{nullptr};
  void* x_bf16{nullptr};
  float* y{nullptr};
  std::vector<float> host_weights;
  std::vector<float> host_activations;

  Buffers(std::size_t rows, std::size_t cols, std::size_t tokens)
      : m(rows), k(cols), batch(tokens) {
    host_weights.resize(m * k);
    for (std::size_t i = 0; i < host_weights.size(); ++i)
      host_weights[i] = static_cast<float>(i % 7) - 3.0F;
    host_activations.resize(batch * k);
    for (std::size_t i = 0; i < host_activations.size(); ++i)
      host_activations[i] = static_cast<float>(i % 5) - 2.0F;
    std::vector<std::uint16_t> weights(host_weights.size());
    for (std::size_t i = 0; i < weights.size(); ++i)
      weights[i] = FloatToBf16Bits(host_weights[i]);
    std::vector<std::uint16_t> activations(host_activations.size());
    for (std::size_t i = 0; i < activations.size(); ++i)
      activations[i] = FloatToBf16Bits(host_activations[i]);

    HIP_CHECK(hipMalloc(&a_bf16, weights.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemcpy(a_bf16, weights.data(),
                        weights.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&x_bf16, activations.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemcpy(x_bf16, activations.data(),
                        activations.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    RefillY();
  }

  ~Buffers() {
    (void)hipFree(y);
    (void)hipFree(x_bf16);
    (void)hipFree(a_bf16);
  }

  void RefillY() {
    if (y != nullptr)
      (void)hipFree(y);
    std::vector<float> stale(batch * m, kStaleSentinel);
    HIP_CHECK(hipMalloc(&y, stale.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(y, stale.data(), stale.size() * sizeof(float),
                        hipMemcpyHostToDevice));
  }

  // The launch's own layout: Y[token * m + row], leading dimension m.
  void ExpectCorrectProduct() const {
    std::vector<float> written(batch * m, 0.0F);
    HIP_CHECK(hipMemcpy(written.data(), y, written.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    double worst = 0.0;
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t token = 0; token < batch; ++token) {
        if (written[token * m + row] == kStaleSentinel)
          Expect(false, "the dispatch left part of Y unwritten");
        double sum = 0.0;
        for (std::size_t i = 0; i < k; ++i)
          sum += static_cast<double>(host_weights[row * k + i]) *
                 static_cast<double>(host_activations[token * k + i]);
        const double error =
            std::fabs(sum - static_cast<double>(written[token * m + row]));
        if (error > worst)
          worst = error;
      }
    }
    Expect(worst < 1.0, "the BF16 projection is wrong (max abs error " +
                            std::to_string(worst) + ")");
  }
};

std::uint64_t PlanTraffic() {
  return gufo::hip::HipblasLtPlanResolutions() +
         gufo::hip::HipblasLtPlanCacheHits();
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cerr << "FAIL: no HIP device available for the route tier\n";
    return 1;
  }

  Handle handle;
  Buffers eligible(kEligibleM, kEligibleK, kBatch);
  Buffers small(kSmallM, kEligibleK, kBatch);

  // 1. Default: an eligible shape stays on hipBLAS. This is the numerics
  // lock: no plan is resolved or read, so every in-tree caller keeps the
  // output it had before the route existed.
  gufo::hip::ResetHipblasLtPlanCounters();
  const std::uint64_t before_default = PlanTraffic();
  gufo::hip::LaunchHipblasGEMMBF16(handle.handle, eligible.a_bf16,
                                   eligible.x_bf16, eligible.y, kBatch,
                                   kEligibleM, kEligibleK, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  Expect(PlanTraffic() == before_default,
         "the default entry point resolved or read a hipBLASLt plan");
  eligible.ExpectCorrectProduct();

  // 2. Opt-in: the same shape with the flag takes the tuned route and is
  // still correct against the double oracle.
  gufo::hip::ResetHipblasLtPlanCounters();
  eligible.RefillY();
  const std::uint64_t before_opt_in = PlanTraffic();
  gufo::hip::LaunchHipblasGEMMBF16(handle.handle, eligible.a_bf16,
                                   eligible.x_bf16, eligible.y, kBatch,
                                   kEligibleM, kEligibleK, nullptr, true);
  HIP_CHECK(hipDeviceSynchronize());
  Expect(PlanTraffic() > before_opt_in,
         "the opted-in dispatch resolved no hipBLASLt plan; it fell through "
         "to the hipBLAS default, which is the slow path");
  Expect(gufo::hip::HipblasGemmRefusals(
             gufo::hip::HipblasGemmRefusal::kNullInput) == 0,
         "an opted-in dispatch was refused for pointers it had");
  eligible.ExpectCorrectProduct();

  // 3. Policy bound: the flag alone does not open the route. m=256 is below
  // the arena's m >= 1024 gate, so hipBLAS serves it even opted in.
  gufo::hip::ResetHipblasLtPlanCounters();
  const std::uint64_t before_sub = PlanTraffic();
  gufo::hip::LaunchHipblasGEMMBF16(handle.handle, small.a_bf16, small.x_bf16,
                                   small.y, kBatch, kSmallM, kEligibleK,
                                   nullptr, true);
  HIP_CHECK(hipDeviceSynchronize());
  Expect(PlanTraffic() == before_sub,
         "an opted-in sub-predicate shape resolved a hipBLASLt plan; the "
         "arena shape policy no longer bounds the route");
  small.ExpectCorrectProduct();

  std::cout << "hipblas_gemm_tuned_route_test passed on gfx1151.\n";
  return 0;
}
