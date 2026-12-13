#if defined(ENGINE_ENABLE_HIP)
#include <cstddef>
#include <stdexcept>
#include <string>

#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/runtime/hip/hip_utils.hpp"

namespace gufo::hip {

void LaunchHipblasGEMM(hipblasHandle_t handle, const void* A, bool is_bf16,
                       const float* X, float* Y, std::size_t batch_size,
                       std::size_t M, std::size_t K, void* d_x_bf16_buf,
                       hipStream_t stream) {
  if (batch_size == 0 || M == 0 || K == 0) {
    return;
  }

  if (stream != nullptr) {
    HIPBLAS_CHECK(hipblasSetStream(handle, stream));
  }

  const float alpha = 1.0F;
  const float beta = 0.0F;

  if (is_bf16) {
    LaunchFloatToBfloat16(X, d_x_bf16_buf, batch_size * K, stream);
    HIPBLAS_CHECK(hipblasGemmEx(
        handle, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(M),
        static_cast<int>(batch_size), static_cast<int>(K), &alpha, A,
        HIP_R_16BF, static_cast<int>(K), d_x_bf16_buf, HIP_R_16BF,
        static_cast<int>(K), &beta, Y, HIP_R_32F, static_cast<int>(M),
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  } else {
    HIPBLAS_CHECK(hipblasGemmEx(
        handle, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(M),
        static_cast<int>(batch_size), static_cast<int>(K), &alpha, A, HIP_R_32F,
        static_cast<int>(K), X, HIP_R_32F, static_cast<int>(K), &beta, Y,
        HIP_R_32F, static_cast<int>(M), HIPBLAS_COMPUTE_32F,
        HIPBLAS_GEMM_DEFAULT));
  }
}

void LaunchHipblasGEMMBF16(hipblasHandle_t handle, const void* A_bf16,
                           const void* d_x_bf16, float* Y,
                           std::size_t batch_size, std::size_t M, std::size_t K,
                           hipStream_t stream, bool prefer_tuned) {
  if (batch_size == 0 || M == 0 || K == 0) {
    return;
  }

  // A null operand is declined before either library sees it. hipBLAS would
  // hand the same nulls to its kernel, so the launch is refused here, and the
  // refusal is terminal: an unserved projection costs a failed request; a
  // device fault costs the process.
  if (A_bf16 == nullptr || d_x_bf16 == nullptr || Y == nullptr) {
    NoteHipblasGemmRefusal(HipblasGemmRefusal::kNullInput, "hipblas",
                           batch_size, M, K, -1);
    const char* which = A_bf16 == nullptr     ? "weight"
                        : d_x_bf16 == nullptr ? "activation"
                                              : "output";
    // A null operand is a rejected request, not a lost device, so this throws
    // the same failure type the checked HIP and hipBLAS macros throw here.
    throw std::runtime_error(std::string("LaunchHipblasGEMMBF16: null ") +
                             which +
                             " pointer at batch=" + std::to_string(batch_size) +
                             " m=" + std::to_string(M) +
                             " k=" + std::to_string(K) + "; Y left unwritten");
  }

  // A caller that opted in may get hipBLASLt's cached Tensile plan: it is
  // resolved once per (batch, M, K) and beats the hipBLAS default by several
  // times at projection shapes (measured 597.8 us against 4273.6 us at
  // M=2560 K=2560 B=1500). The route is opt-in because the plan changes the
  // accumulation order, and it stays inside the prefill arena's own shape
  // regime (ShouldUseHipblasLtBf16Gemm), so a tuned plan is installed only
  // where the arena already proves one wins. A shape hipBLASLt cannot serve
  // returns false and falls through to the hipBLAS call below. The instance
  // is intentionally never destroyed: a static destructor would run after the
  // HIP context is gone.
  if (prefer_tuned &&
      models::qwen::ShouldUseHipblasLtBf16Gemm(M, K, batch_size)) {
    static HipblasLtGemm* const lt = new HipblasLtGemm();
    if (lt->RunBf16(A_bf16, d_x_bf16, Y, batch_size, M, K, stream)) {
      return;
    }
  }

  if (stream != nullptr) {
    HIPBLAS_CHECK(hipblasSetStream(handle, stream));
  }

  const float alpha = 1.0F;
  const float beta = 0.0F;

  HIPBLAS_CHECK(hipblasGemmEx(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(M),
      static_cast<int>(batch_size), static_cast<int>(K), &alpha, A_bf16,
      HIP_R_16BF, static_cast<int>(K), d_x_bf16, HIP_R_16BF,
      static_cast<int>(K), &beta, Y, HIP_R_32F, static_cast<int>(M),
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
