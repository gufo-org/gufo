#ifndef GUFO_CORE_HIP_DETAIL_HIP_GRAPH_DECODE_EXECUTOR_HPP_
#define GUFO_CORE_HIP_DETAIL_HIP_GRAPH_DECODE_EXECUTOR_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <optional>

#include "src/runtime/hip/detail/dispatch_telemetry.hpp"

namespace gufo::hip::detail {

struct HipGraphCaptureKey {
  std::uint64_t execution_identity{0};
  std::uint64_t workload_identity{0};

  [[nodiscard]] friend constexpr bool operator==(
      const HipGraphCaptureKey&, const HipGraphCaptureKey&) noexcept = default;
};

class HipGraphDecodeExecutor {
public:
  HipGraphDecodeExecutor() = default;

  ~HipGraphDecodeExecutor() { Reset(); }

  void Reset() noexcept {
    if (instance_ != nullptr) {
      (void)hipGraphExecDestroy(instance_);
      instance_ = nullptr;
    }
    if (graph_ != nullptr) {
      (void)hipGraphDestroy(graph_);
      graph_ = nullptr;
    }
    capture_key_.reset();
    is_captured_ = false;
    capture_attempted_ = false;
  }

  [[nodiscard]] bool IsEnabled() const noexcept { return is_enabled_; }
  [[nodiscard]] bool IsCaptured() const noexcept { return is_captured_; }
  [[nodiscard]] bool IsCapturedFor(HipGraphCaptureKey key) const noexcept {
    return is_captured_ && capture_key_.has_value() && *capture_key_ == key;
  }

  template<typename CaptureFn>
  bool TryCapture(hipStream_t stream, HipGraphCaptureKey key,
                  CaptureFn&& capture_fn) {
    if (is_captured_ && !IsCapturedFor(key)) {
      EmitGraphDispatch("miss_identity_mismatch", key.execution_identity,
                        key.workload_identity, capture_key_->execution_identity,
                        capture_key_->workload_identity);
      return false;
    }
    if (!is_enabled_ || capture_attempted_) {
      EmitGraphDispatch(is_enabled_ ? "miss_already_attempted" : "disabled",
                        key.execution_identity, key.workload_identity);
      return false;
    }
    capture_attempted_ = true;

    // Other request threads may allocate/copy independent snapshots while this
    // executor records its own nonblocking stream.
    hipError_t err =
        hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (err != hipSuccess) {
      is_enabled_ = false;
      EmitGraphDispatch("miss_begin_failed", key.execution_identity,
                        key.workload_identity);
      return false;
    }

    try {
      capture_fn();
    } catch (...) {
      // End capture even when an allocation/launch helper throws. Leaving the
      // stream in capture mode would corrupt the next request's reset/work.
      hipGraph_t abandoned = nullptr;
      (void)hipStreamEndCapture(stream, &abandoned);
      if (abandoned != nullptr)
        (void)hipGraphDestroy(abandoned);
      Reset();
      throw;
    }

    err = hipStreamEndCapture(stream, &graph_);
    if (err != hipSuccess || graph_ == nullptr) {
      if (graph_ != nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
      }
      is_enabled_ = false;
      EmitGraphDispatch("miss_end_failed", key.execution_identity,
                        key.workload_identity);
      return false;
    }

    err = hipGraphInstantiate(&instance_, graph_, nullptr, nullptr, 0);
    if (err != hipSuccess || instance_ == nullptr) {
      if (instance_ != nullptr) {
        (void)hipGraphExecDestroy(instance_);
        instance_ = nullptr;
      }
      if (graph_ != nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
      }
      is_enabled_ = false;
      EmitGraphDispatch("miss_instantiate_failed", key.execution_identity,
                        key.workload_identity);
      return false;
    }

    capture_key_ = key;
    is_captured_ = true;
    EmitGraphDispatch("miss_captured", key.execution_identity,
                      key.workload_identity);
    return true;
  }

  bool Launch(hipStream_t stream, HipGraphCaptureKey key) {
    if (!is_captured_ || instance_ == nullptr || !capture_key_.has_value()) {
      EmitGraphDispatch("launch_without_capture", key.execution_identity,
                        key.workload_identity);
      return false;
    }
    if (*capture_key_ != key) {
      EmitGraphDispatch("launch_identity_mismatch", key.execution_identity,
                        key.workload_identity, capture_key_->execution_identity,
                        capture_key_->workload_identity);
      return false;
    }
    const hipError_t err = hipGraphLaunch(instance_, stream);
    EmitGraphDispatch(err == hipSuccess ? "hit" : "launch_failed",
                      key.execution_identity, key.workload_identity);
    return err == hipSuccess;
  }

private:
  hipGraph_t graph_{nullptr};
  hipGraphExec_t instance_{nullptr};
  std::optional<HipGraphCaptureKey> capture_key_;
  bool is_captured_{false};
  bool capture_attempted_{false};
  bool is_enabled_{true};
};

}  // namespace gufo::hip::detail

#endif  // GUFO_CORE_HIP_DETAIL_HIP_GRAPH_DECODE_EXECUTOR_HPP_
