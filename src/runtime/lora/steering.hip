#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/runtime/lora/steering_kernels.hpp"

namespace gufo::hip {
namespace {

// Hidden widths are a few thousand: 256 threads take one row in a handful of
// strided steps and a short tree.
constexpr unsigned kThreads = 256;

__device__ inline float Load(const float* y, unsigned i) { return y[i]; }
__device__ inline float Load(const __half* y, unsigned i) {
  return __half2float(y[i]);
}
__device__ inline void Store(float* y, unsigned i, float v) { y[i] = v; }
__device__ inline void Store(__half* y, unsigned i, float v) {
  y[i] = __float2half(v);
}

// One block per row. Ablation reduces y.v in a fixed strided order and a
// fixed shared-memory tree, so a row's result does not depend on the batch.
template<typename Row, bool Ablate>
__global__ __launch_bounds__(kThreads) void SteerKernel(
    Row* __restrict__ y, const float* __restrict__ v, float coefficient,
    unsigned width, std::size_t stride, const int* experts) {
  const unsigned row = blockIdx.x;
  if (experts) {
    // An inactive slot (expert -1) keeps its row; the whole block leaves
    // before any barrier.
    if (experts[row] < 0)
      return;
  }
  Row* yr = y + static_cast<std::size_t>(row) * stride;
  const unsigned tid = threadIdx.x;
  float scale = coefficient;
  if constexpr (Ablate) {
    __shared__ float partial[kThreads];
    float sum = 0.0F;
    for (unsigned i = tid; i < width; i += kThreads)
      sum = fmaf(Load(yr, i), v[i], sum);
    partial[tid] = sum;
    __syncthreads();
    for (unsigned half = kThreads / 2; half > 0; half /= 2) {
      if (tid < half)
        partial[tid] += partial[tid + half];
      __syncthreads();
    }
    scale = -coefficient * partial[0];
  }
  for (unsigned i = tid; i < width; i += kThreads)
    Store(yr, i, fmaf(scale, v[i], Load(yr, i)));
}

template<typename Row>
void Launch(Row* y, const SteeringRows& rows, const float* v,
            float coefficient, bool ablate, hipStream_t stream) {
  if (rows.count == 0)
    return;
  if (rows.width == 0 || rows.stride < rows.width)
    throw std::invalid_argument("steering rows require stride >= width > 0");
  const auto launch = [&](auto kernel) {
    kernel<<<rows.count, kThreads, 0, stream>>>(
        y, v, coefficient, rows.width, rows.stride, rows.experts);
  };
  if (ablate)
    launch(SteerKernel<Row, true>);
  else
    launch(SteerKernel<Row, false>);
}
}  // namespace

void LaunchSteer(float* y, const SteeringRows& rows, const float* v,
                 float coefficient, bool ablate, hipStream_t stream) {
  Launch(y, rows, v, coefficient, ablate, stream);
}

void LaunchSteerFp16(void* y, const SteeringRows& rows, const float* v,
                     float coefficient, bool ablate, hipStream_t stream) {
  Launch(static_cast<__half*>(y), rows, v, coefficient, ablate, stream);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
