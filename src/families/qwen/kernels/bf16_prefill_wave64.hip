#if defined(ENGINE_ENABLE_HIP)
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/kernels/small_batch_gemm.hpp"

namespace gufo::hip::detail {

bool TryLaunchBf16PrefillWave64(const void* w, const float* x, float* y,
                                std::size_t batch, std::size_t m, std::size_t k,
                                hipStream_t stream, std::size_t groups) {
  const bool up =
      k == 5120 && (m == 1024 || m == 12288 || m == 17408 || m == 248320);
  const bool down = m == 5120 && k == 6144;
  if (batch != 16 || !(up || down))
    return false;
  if (groups > 4) {
    // Bounded groups reuse cached weight rows while retaining a small enough
    // activation working set. Every dot product keeps decode's FP32 order.
    const auto launch = [&]<std::size_t Rows>() {
      BatchedExactBf16GEMMFp32VecKernel<16, 16, Rows, false, 64, 1, true>
          <<<dim3(groups, (m + 16 * Rows - 1) / (16 * Rows)), 512, 0, stream>>>(
              static_cast<const hip_bfloat16*>(w), x, y, m, k);
    };
    launch.template operator()<3>();
    return true;
  }
  const auto launch = [&]<std::size_t Groups, std::size_t Rows>() {
    // Neighboring token groups reuse the same weight rows through cache.
    BatchedExactBf16GEMMFp32VecKernel<16, 16, Rows, false, 64, Groups>
        <<<((m + 16 * Rows - 1) / (16 * Rows)) * Groups, 512, 0, stream>>>(
            static_cast<const hip_bfloat16*>(w), x, y, m, k);
  };
  const auto launch_shape = [&]<std::size_t Groups>() {
    if (down)
      launch.template operator()<Groups, 2>();
    else
      launch.template operator()<Groups, 3>();
  };
  switch (groups) {
    case 2:
      launch_shape.template operator()<2>();
      break;
    case 3:
      launch_shape.template operator()<3>();
      break;
    case 4:
      launch_shape.template operator()<4>();
      break;
  }
  return true;
}

}  // namespace gufo::hip::detail
#endif
