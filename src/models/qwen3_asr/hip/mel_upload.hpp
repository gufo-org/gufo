#ifndef GUFO_MODELS_QWEN3_ASR_HIP_MEL_UPLOAD_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_MEL_UPLOAD_HPP_

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <span>

namespace gufo::models::qwen3_asr::hip {

/// Copies log-mel frames to the GPU through a buffer of its own. A recording
/// has 50 KiB of them per second. HIP would register the caller's pageable
/// memory for such a copy and leave it registered: whenever the kernel moved
/// or freed those pages, it would stop every GPU queue of the process.
class MelUpload {
public:
  /// Queues the copy; `values` may change once this returns.
  [[nodiscard]] hipError_t Copy(float* device, std::span<const float> values,
                                hipStream_t stream) {
    // An encode that was cancelled may have left its copy in the queue.
    if (const auto status = hipStreamSynchronize(stream); status != hipSuccess)
      return status;
    if (values.size() > capacity_) {
      memory_.Reset();
      host_ = nullptr;
      capacity_ = 0;
      // Only copies touch it: without a long-term pin, use driver memory.
      if (const auto status = memory_.Allocate(&host_, values.size_bytes(),
                                               hipHostMallocNonCoherent);
          status != hipSuccess)
        return status;
      capacity_ = values.size();
    }
    std::ranges::copy(values, host_);
    return hipMemcpyAsync(device, host_, values.size_bytes(),
                          hipMemcpyHostToDevice, stream);
  }

private:
  gufo::hip::HostAllocations memory_;
  float* host_{nullptr};
  std::size_t capacity_{0};
};

}  // namespace gufo::models::qwen3_asr::hip

#endif
