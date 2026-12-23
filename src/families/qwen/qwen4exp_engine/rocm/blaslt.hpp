#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_BLASLT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_BLASLT_HPP_

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

namespace gufo::models::qwen4exp::rocm {

/// Dense 16-bit projections with F32 accumulation and output. Plans depend
/// only on tensor geometry and the pinned HIP library, never runtime timing.
class BlasLt {
public:
  ~BlasLt();
  BlasLt(const BlasLt&) = delete;
  BlasLt& operator=(const BlasLt&) = delete;

  [[nodiscard]] static std::unique_ptr<BlasLt> Create(hipStream_t stream,
                                                      std::string* error_msg);

  /// Prepare descriptors and load the solution library without launching a
  /// GEMM or reading model data. Gemm uses the same exact-shape plan.
  [[nodiscard]] bool Prepare(hipDataType type, int m, int n, int k,
                             std::string* error_msg);
  /// Row-major out[n][m] = input[n][k] * weights[m][k]^T. `input_stride`
  /// separates input rows (0: k) and needs an F16 kernel of our own.
  [[nodiscard]] bool Gemm(const void* weights, const void* input, float* out,
                          hipDataType type, int m, int n, int k,
                          std::string* error_msg, std::size_t input_stride = 0);
  /// Gemm through the library kernel even where Gemm runs its own kernel
  /// (benchmarks compare the two).
  [[nodiscard]] bool LibraryGemm(const void* weights, const void* input,
                                 float* out, hipDataType type, int m, int n,
                                 int k, std::string* error_msg);
  /// Whether Gemm runs its own position-invariant kernel for this shape.
  [[nodiscard]] static bool UsesOwnKernel(hipDataType type, int m, int k);

private:
  BlasLt() = default;

  struct Plan;
  std::unique_ptr<Plan> MakePlan(hipDataType type, int m, int n, int k,
                                 std::string* error_msg) const;
  Plan* FindPlan(hipDataType type, int m, int n, int k, std::string* error_msg);
  bool Run(Plan& plan, const void* weights, const void* input, float* out,
           std::string* error_msg);

  hipblasLtHandle_t handle_{nullptr};
  hipStream_t stream_{nullptr};
  std::map<std::array<int, 4>, std::unique_ptr<Plan>> plans_;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_BLASLT_HPP_
