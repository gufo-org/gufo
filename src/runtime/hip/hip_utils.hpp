#ifndef GUFO_CORE_HIP_HIP_UTILS_HPP_
#define GUFO_CORE_HIP_HIP_UTILS_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "src/platform/os/sleep.hpp"
#include "src/runtime/hip/device_error.hpp"

namespace gufo::hip {
// Cleanup must not throw while another GPU failure is unwinding the request.
inline void LogCleanupError(hipError_t error) noexcept {
  if (error != hipSuccess)
    std::fprintf(stderr, "HIP cleanup failed: %s\n", hipGetErrorString(error));
}
inline void LogCleanupError(hipblasStatus_t error) noexcept {
  if (error != HIPBLAS_STATUS_SUCCESS)
    std::fprintf(stderr, "hipBLAS cleanup failed: %d\n",
                 static_cast<int>(error));
}

// hipGraphInstantiate on ROCm 10.1 and 10.2 leaves the null stream's fence
// dirty, so every later call on a blocking stream (hipStreamCreate) first
// enqueues a system-scope marker (fixed by ROCm/rocm-systems#15758). Querying
// the null stream submits the barrier that clears it without blocking. Drop
// the query once the minimum supported ROCm includes that fix.
inline hipError_t InstantiateGraph(hipGraphExec_t* exec,
                                   hipGraph_t graph) noexcept {
  const hipError_t status =
      hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
  (void)hipStreamQuery(nullptr);
  return status;
}

// Waits for `event` without the CPU core hipEventSynchronize spins on.
inline hipError_t SleepUntilDone(hipEvent_t event) noexcept {
  hipError_t status;
  while ((status = hipEventQuery(event)) == hipErrorNotReady)
    platform::SleepBriefly(std::chrono::microseconds(100));
  return status;
}
}  // namespace gufo::hip

#define HIP_CHECK(call)                                                    \
  do {                                                                     \
    hipError_t err = (call);                                               \
    if (err != hipSuccess) {                                               \
      std::string msg = std::string("HIP error in ") + __FILE__ + ":" +    \
                        std::to_string(__LINE__) +                         \
                        " (" #call "): " + hipGetErrorString(err);         \
      throw ::gufo::hip::DeviceError(msg, ::gufo::hip::IsDeviceLoss(err)); \
    }                                                                      \
  } while (0)

#define HIPBLAS_CHECK(call)                                                 \
  do {                                                                      \
    hipblasStatus_t status = (call);                                        \
    if (status != HIPBLAS_STATUS_SUCCESS) {                                 \
      std::string msg = std::string("hipBLAS error in ") + __FILE__ + ":" + \
                        std::to_string(__LINE__) +                          \
                        " (" #call "): " + std::to_string(status);          \
      throw ::gufo::hip::DeviceError(msg, false);                           \
    }                                                                       \
  } while (0)

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_HIP_UTILS_HPP_
