#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "src/families/qwen/hip_common/rope.hpp"
#include "src/families/qwen/qwen4exp_kernels/qwen4exp_default_ops.hip.hpp"

namespace gufo::models::qwen4exp::rocm::testing {
namespace {

__global__ void RopeSinCosCompareKernel(const float* values,
                                        std::uint8_t* differs,
                                        std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float sine = 0.0F, cosine = 0.0F, s = 0.0F, c = 0.0F;
  sincosf(values[i], &sine, &cosine);
  qwen::vision::RopeSinCos(values[i], &s, &c);
  differs[i] = __builtin_bit_cast(std::uint32_t, sine) !=
                   __builtin_bit_cast(std::uint32_t, s) ||
               __builtin_bit_cast(std::uint32_t, cosine) !=
                   __builtin_bit_cast(std::uint32_t, c);
}

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

__global__ void EvictCachesKernel(const uint4* data, std::size_t count) {
  unsigned acc = 0;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x)
    acc ^= data[i].x;
  asm volatile(".rept 16384\n v_mov_b32_e32 %0, %0\n .endr" : "+v"(acc));
}

}  // namespace

void EvictCaches(const void* data, std::size_t bytes, hipStream_t stream) {
  hipLaunchKernelGGL(EvictCachesKernel, dim3(160), dim3(256), 0, stream,
                     static_cast<const uint4*>(data), bytes / sizeof(uint4));
}

const Qwen4expOps& OpsForHidden(std::uint32_t hidden) {
  static constexpr Qwen4expOps kFlashNext = DefaultOps<kFlashNextGeometry>();
  static constexpr Qwen4expOps kQwen4 = DefaultOps<kQwen4_35B_A3BGeometry>();
  if (hidden == kFlashNextGeometry.hidden)
    return kFlashNext;
  if (hidden == kQwen4_35B_A3BGeometry.hidden)
    return kQwen4;
  throw std::invalid_argument("no known qwen4exp geometry is this wide");
}

std::size_t RopeSinCosMismatches(const float* values, std::size_t count) {
  if (count == 0)
    return 0;
  float* device_values = nullptr;
  std::uint8_t* device_differs = nullptr;
  Check(hipMalloc(&device_values, count * sizeof(float)));
  Check(hipMalloc(&device_differs, count));
  Check(hipMemcpy(device_values, values, count * sizeof(float),
                  hipMemcpyHostToDevice));
  RopeSinCosCompareKernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(
      device_values, device_differs, count);
  Check(hipGetLastError());
  std::vector<std::uint8_t> differs(count);
  Check(
      hipMemcpy(differs.data(), device_differs, count, hipMemcpyDeviceToHost));
  Check(hipFree(device_values));
  Check(hipFree(device_differs));
  std::size_t mismatches = 0;
  for (const std::uint8_t value : differs)
    mismatches += value;
  return mismatches;
}

namespace {

/// Holds a workgroup's room, all of the LDS a workgroup can have, until the
/// host clears `*hold` or `ticks` of the 100 MHz counter have passed.
__launch_bounds__(256) __global__
    void OccupyKernel(const std::uint32_t* hold, std::uint32_t* started,
                      std::uint64_t ticks) {
  __shared__ std::uint32_t room[16000];
  room[threadIdx.x] = blockIdx.x;
  __syncthreads();
  if (threadIdx.x == 0)
    __hip_atomic_fetch_add(started, 1U, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
  const std::uint64_t begin = __builtin_readsteadycounter();
#pragma unroll 1
  while (__hip_atomic_load(const_cast<std::uint32_t*>(hold), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM) != 0 &&
         __builtin_readsteadycounter() - begin < ticks)
    __builtin_amdgcn_s_sleep(100);
  if (room[(threadIdx.x + 1) % 256] != blockIdx.x)
    __builtin_trap();
}

}  // namespace

void OccupyGpu(int blocks, const std::uint32_t* hold, std::uint32_t* started,
               std::uint64_t ticks, hipStream_t stream) {
  hipLaunchKernelGGL(OccupyKernel, dim3(blocks), dim3(256), 0, stream, hold,
                     started, ticks);
}

}  // namespace gufo::models::qwen4exp::rocm::testing
