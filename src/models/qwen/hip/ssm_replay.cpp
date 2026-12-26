#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops/ssm.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {

// The second buffer of the rollback pair; it holds only recurrent layers in
// the same order as the first.
void QwenGpuArena::AllocateRecurrentSnapshot() {
  if (d_ssm_conv_buffers_[1] != nullptr &&
      d_ssm_deltanet_buffers_[1] != nullptr) {
    return;
  }

  std::vector<void*> none;
  HostAllocations pinned;
  std::string why;
  AllocatingSink sink(none, pinned, &why);
  float* conv = nullptr;
  void* deltanet = nullptr;
  // Publish the pair only once both allocations exist: a pin over a half
  // allocated pair would divert the next pass into a null buffer.
  if (!TakeRecurrentSnapshot(sink, &conv, &deltanet)) {
    if (conv != nullptr)
      LogCleanupError(hipFree(conv));
    throw DeviceError(
        "allocation of the recurrent rollback pair failed: " + why,
        sink.lost());
  }
  d_ssm_conv_buffers_[1] = conv;
  d_ssm_deltanet_buffers_[1] = deltanet;
}

bool QwenGpuArena::TakeRecurrentSnapshot(BufferSink& sink, float** conv,
                                         void** deltanet) const {
  const std::size_t recurrent_layers = config_.SsmLayerCount();
  const std::size_t total_conv =
      recurrent_layers * config_.SsmQkvSize() * config_.ssm_conv_kernel;
  const std::size_t total_deltanet =
      recurrent_layers * config_.ssm_time_step_rank * config_.ssm_state_size *
      config_.SsmValueSize();
  return sink.Loose(conv, total_conv * sizeof(float), "recurrent snapshot",
                    /*heap=*/true) &&
         sink.Loose(deltanet,
                    total_deltanet * QwenRecurrentStateElementBytes(
                                         policy_.recurrent_state_storage),
                    "recurrent snapshot", /*heap=*/true);
}

void QwenGpuArena::SyncLivePointers() noexcept {
  d_ssm_conv_state = d_ssm_conv_buffers_[live_recurrent_];
  d_ssm_deltanet_state = d_ssm_deltanet_buffers_[live_recurrent_];
}

void QwenGpuArena::SaveState(std::uint32_t valid_context) {
  if (valid_context > max_context_) {
    throw std::length_error("saved GPU state exceeds the context length");
  }
  AllocateRecurrentSnapshot();

  // KV entries are append-only and every attention launch is bounded by its
  // explicit position. Draft entries beyond valid_context can remain in place:
  // accepted positions reuse them and rejected positions are overwritten.
  // The recurrent state is pinned where it is; BeginRecurrentWrite diverts the
  // next pass into the other buffer.
  saved_recurrent_ = live_recurrent_;
  saved_context_ = valid_context;
  replay_last_position_ = valid_context;
  replay_captured_positions_ = 0;
  has_saved_state_ = true;
}

void QwenGpuArena::RestoreState() {
  if (!has_saved_state_) {
    throw std::logic_error("GPU state has not been saved");
  }

  live_recurrent_ = saved_recurrent_;
  SyncLivePointers();
}

QwenRecurrentStateIo QwenGpuArena::BeginRecurrentWrite() {
  assert(d_ssm_conv_state == d_ssm_conv_buffers_[live_recurrent_] &&
         d_ssm_deltanet_state == d_ssm_deltanet_buffers_[live_recurrent_]);
  source_recurrent_ = live_recurrent_;
  // Writing into the pinned buffer would destroy the rollback point, so the
  // first pass after SaveState or RestoreState writes the other one. Buffer 1
  // exists whenever a state has been saved.
  if (has_saved_state_ && live_recurrent_ == saved_recurrent_) {
    live_recurrent_ ^= 1U;
    SyncLivePointers();
  }
  return {
      .conv_in = d_ssm_conv_buffers_[source_recurrent_],
      .conv_out = d_ssm_conv_buffers_[live_recurrent_],
      .recurrent_in = d_ssm_deltanet_buffers_[source_recurrent_],
      .recurrent_out = d_ssm_deltanet_buffers_[live_recurrent_],
  };
}

std::uint64_t QwenGpuArena::RecurrentIoIdentity() const noexcept {
  return (static_cast<std::uint64_t>(source_recurrent_) << 1U) |
         live_recurrent_;
}

std::size_t QwenGpuArena::SsmReplayLogBytes(const core::ModelConfig& config,
                                            std::size_t capacity) {
  return static_cast<std::size_t>(config.SsmLayerCount()) * capacity *
         (config.SsmQkvSize() + 2 * std::size_t{config.ssm_time_step_rank}) *
         sizeof(float);
}

bool QwenGpuArena::AllocateSsmReplayLog() {
  if (d_ssm_replay_qkv_ != nullptr) {
    return false;
  }

  const std::size_t layer_slots =
      static_cast<std::size_t>(config_.SsmLayerCount()) * replay_capacity_;
  HIP_CHECK(hipMalloc(&d_ssm_replay_qkv_,
                      layer_slots * config_.SsmQkvSize() * sizeof(float)));
  HIP_CHECK(
      hipMalloc(&d_ssm_replay_alpha_,
                layer_slots * config_.ssm_time_step_rank * sizeof(float)));
  HIP_CHECK(
      hipMalloc(&d_ssm_replay_beta_,
                layer_slots * config_.ssm_time_step_rank * sizeof(float)));
  if (d_ssm_replay_enabled_ == nullptr)
    HIP_CHECK(hipMalloc(&d_ssm_replay_enabled_, sizeof(std::uint32_t)));
  return true;
}

bool QwenGpuArena::EnsureSsmReplayCapacity(std::size_t rows) {
  if (rows <= replay_capacity_)
    return false;
  // Positions captured so far belong to a ring of the old size. A pass grows
  // the ring only before it captures anything.
  if (replay_capture_active_ && replay_captured_positions_ != 0)
    throw std::logic_error("SSM replay ring grows while rows are captured");
  replay_captured_positions_ = 0;
  std::size_t capacity = replay_capacity_;
  while (capacity < rows)
    capacity *= 2;
  if (d_ssm_replay_qkv_ == nullptr) {
    replay_capacity_ = capacity;
    return false;
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipFree(d_ssm_replay_qkv_));
  HIP_CHECK(hipFree(d_ssm_replay_alpha_));
  HIP_CHECK(hipFree(d_ssm_replay_beta_));
  d_ssm_replay_qkv_ = nullptr;
  d_ssm_replay_alpha_ = nullptr;
  d_ssm_replay_beta_ = nullptr;
  replay_capacity_ = capacity;
  (void)AllocateSsmReplayLog();
  return true;
}

bool QwenGpuArena::BeginSsmReplayCapture() {
  const bool allocated = AllocateSsmReplayLog();
  HIP_CHECK(
      hipMemsetAsync(d_ssm_replay_enabled_, 1, sizeof(std::uint32_t), stream));
  replay_capture_active_ = true;
  replay_last_position_ = saved_context_;
  replay_captured_positions_ = 0;
  return allocated;
}

void QwenGpuArena::DisableSsmReplayCapture() {
  if (d_ssm_replay_enabled_ != nullptr) {
    HIP_CHECK(hipMemsetAsync(d_ssm_replay_enabled_, 0, sizeof(std::uint32_t),
                             stream));
  }
  replay_capture_active_ = false;
}

void QwenGpuArena::MarkSsmReplayPosition(std::uint32_t position) noexcept {
  if (replay_capture_active_ && position >= saved_context_) {
    replay_last_position_ = std::max(replay_last_position_, position);
    replay_captured_positions_ =
        std::max(replay_captured_positions_,
                 static_cast<std::size_t>(position - saved_context_) + 1);
  }
}

bool QwenGpuArena::CanReplaySsmPosition(std::uint32_t position) const noexcept {
  if (!has_saved_state_ || d_ssm_replay_qkv_ == nullptr ||
      replay_captured_positions_ == 0) {
    return false;
  }
  return replay_captured_positions_ <= replay_capacity_ &&
         position >= saved_context_ && position <= replay_last_position_;
}

SsmReplayCapture QwenGpuArena::GetSsmReplayCapture() const noexcept {
  return {
      .qkv = d_ssm_replay_qkv_,
      .alpha = d_ssm_replay_alpha_,
      .beta = d_ssm_replay_beta_,
      .position = d_prompt_tokens + 1,
      .enabled = d_ssm_replay_enabled_,
      .capacity = static_cast<std::uint32_t>(replay_capacity_),
  };
}

const float* QwenGpuArena::GetReplayQkv(std::uint32_t layer,
                                        std::uint32_t position) const {
  if (!CanReplaySsmPosition(position)) {
    throw std::out_of_range("SSM replay position is outside the capture");
  }
  const std::size_t slot =
      static_cast<std::size_t>(position) % replay_capacity_;
  const std::size_t offset =
      (static_cast<std::size_t>(config_.SsmLayerIndex(layer)) *
           replay_capacity_ +
       slot) *
      config_.SsmQkvSize();
  return d_ssm_replay_qkv_ + offset;
}

const float* QwenGpuArena::GetReplayAlpha(std::uint32_t layer,
                                          std::uint32_t position) const {
  if (!CanReplaySsmPosition(position)) {
    throw std::out_of_range("SSM replay position is outside the capture");
  }
  const std::size_t slot =
      static_cast<std::size_t>(position) % replay_capacity_;
  const std::size_t offset =
      (static_cast<std::size_t>(config_.SsmLayerIndex(layer)) *
           replay_capacity_ +
       slot) *
      config_.ssm_time_step_rank;
  return d_ssm_replay_alpha_ + offset;
}

const float* QwenGpuArena::GetReplayBeta(std::uint32_t layer,
                                         std::uint32_t position) const {
  if (!CanReplaySsmPosition(position)) {
    throw std::out_of_range("SSM replay position is outside the capture");
  }
  const std::size_t slot =
      static_cast<std::size_t>(position) % replay_capacity_;
  const std::size_t offset =
      (static_cast<std::size_t>(config_.SsmLayerIndex(layer)) *
           replay_capacity_ +
       slot) *
      config_.ssm_time_step_rank;
  return d_ssm_replay_beta_ + offset;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
