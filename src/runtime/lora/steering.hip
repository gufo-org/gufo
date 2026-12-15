#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/runtime/lora/steering_device.hpp"
#include "src/runtime/lora/steering_kernels.hpp"

namespace gufo::hip {
namespace {

// Hidden widths are a few thousand: 256 threads take one row in a handful of
// strided steps and a short tree.
constexpr unsigned kThreads = kSteerThreads;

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
  __shared__ float partial[Ablate ? kThreads : 1];
  const SteeringTerm term{v, coefficient, Ablate};
  const float scale = SteerRowScale(
      [yr](unsigned i) { return Load(yr, i); }, term, width, partial);
  for (unsigned i = tid; i < width; i += kThreads)
    Store(yr, i, SteerElement(Load(yr, i), scale, term, i));
}

// out = residual + steer(update), one block per row, as SteerKernel followed
// by an elementwise residual add.
template<bool Ablate>
__global__ __launch_bounds__(kThreads) void SteerResidualAddKernel(
    const float* residual, const float* __restrict__ update, float* out,
    const float* __restrict__ v, float coefficient, unsigned width,
    std::size_t stride) {
  const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * stride;
  const float* ur = update + offset;
  const unsigned tid = threadIdx.x;
  __shared__ float partial[Ablate ? kThreads : 1];
  const SteeringTerm term{v, coefficient, Ablate};
  const float scale = SteerRowScale(
      [ur](unsigned i) { return ur[i]; }, term, width, partial);
  for (unsigned i = tid; i < width; i += kThreads)
    out[offset + i] = residual[offset + i] + SteerElement(ur[i], scale, term, i);
}

// scales[r] for row r = sum of its nsum sub-rows.
__global__ __launch_bounds__(kThreads) void SteerRowScalesKernel(
    const float* __restrict__ x, unsigned nsum, unsigned width,
    const float* __restrict__ v, float coefficient,
    float* __restrict__ scales) {
  const std::size_t row = blockIdx.x;
  const float* xr = x + row * nsum * width;
  __shared__ float partial[kThreads];
  const SteeringTerm term{v, coefficient, true};
  const float scale = SteerRowScale(
      [&](unsigned i) {
        float xc = 0.0F;
        for (unsigned e = 0; e < nsum; ++e)
          xc += xr[static_cast<std::size_t>(e) * width + i];
        return xc;
      },
      term, width, partial);
  if (threadIdx.x == 0)
    scales[row] = scale;
}

// scales[t] for token t = weighted sum of its half slot rows.
__global__ __launch_bounds__(kThreads) void SteerPairScalesKernel(
    const __half* __restrict__ pairs, const float* __restrict__ weights,
    unsigned slots, unsigned width, const float* __restrict__ v,
    float coefficient, float* __restrict__ scales) {
  const std::size_t t = blockIdx.x;
  const __half* rows = pairs + t * slots * width;
  const float* w = weights + t * slots;
  __shared__ float partial[kThreads];
  const SteeringTerm term{v, coefficient, true};
  const float scale = SteerRowScale(
      [&](unsigned i) {
        float a = w[0] * __half2float(rows[i]);
        for (unsigned k = 1; k < slots; ++k)
          a += w[k] * __half2float(rows[static_cast<std::size_t>(k) * width + i]);
        return a;
      },
      term, width, partial);
  if (threadIdx.x == 0)
    scales[t] = scale;
}

__global__ void FillScalesKernel(float* scales, unsigned rows, float value) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows)
    scales[i] = value;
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

void LaunchSteerResidualAdd(const float* residual, const float* update,
                            float* out, const SteeringRows& rows,
                            const SteeringTerm& term, hipStream_t stream) {
  if (rows.count == 0)
    return;
  if (rows.width == 0 || rows.stride < rows.width || rows.experts)
    throw std::invalid_argument(
        "steered residual rows require stride >= width > 0 and no experts");
  const auto launch = [&](auto kernel) {
    kernel<<<rows.count, kThreads, 0, stream>>>(residual, update, out, term.v,
                                                term.coefficient, rows.width,
                                                rows.stride);
  };
  if (term.ablate)
    launch(SteerResidualAddKernel<true>);
  else
    launch(SteerResidualAddKernel<false>);
}

void LaunchSteerRowScales(const float* x, std::uint32_t nsum,
                          std::uint32_t rows, std::uint32_t width,
                          const SteeringTerm& term, float* scales,
                          hipStream_t stream) {
  if (rows == 0)
    return;
  if (!term.ablate) {
    FillScalesKernel<<<(rows + kThreads - 1) / kThreads, kThreads, 0,
                       stream>>>(scales, rows, term.coefficient);
    return;
  }
  SteerRowScalesKernel<<<rows, kThreads, 0, stream>>>(
      x, nsum == 0 ? 1 : nsum, width, term.v, term.coefficient, scales);
}

void LaunchSteerPairScales(const void* pairs, const float* weights,
                           std::uint32_t slots, std::uint32_t tokens,
                           std::uint32_t width, const SteeringTerm& term,
                           float* scales, hipStream_t stream) {
  if (tokens == 0)
    return;
  if (!term.ablate) {
    FillScalesKernel<<<(tokens + kThreads - 1) / kThreads, kThreads, 0,
                       stream>>>(scales, tokens, term.coefficient);
    return;
  }
  SteerPairScalesKernel<<<tokens, kThreads, 0, stream>>>(
      static_cast<const __half*>(pairs), weights, slots, width, term.v,
      term.coefficient, scales);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
