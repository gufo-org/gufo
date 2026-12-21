#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <chrono>
#include <functional>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <stdexcept>
#include <thread>

#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {
void QwenGpuExecutor::CheckPrefillCancellation() const {
  if (cancellation_check_ && cancellation_check_())
    throw QwenPrefillCancelled();
}

void QwenGpuExecutor::SetPrefillYield(std::size_t groups,
                                      std::function<void()> yield) {
  std::vector<std::uint32_t> layers;
  const std::uint32_t count = weights_.config.num_layers;
  for (std::size_t k = 1; k < groups; ++k) {
    const auto layer = static_cast<std::uint32_t>(k * count / groups);
    if (layer != 0 && layer < count &&
        (layers.empty() || layers.back() != layer))
      layers.push_back(layer);
  }
  SetPrefillYieldLayers(std::move(layers), std::move(yield));
}

void QwenGpuExecutor::SetPrefillYieldLayers(std::vector<std::uint32_t> layers,
                                            std::function<void()> yield) {
  yield_layers_.clear();
  yield_ = {};
  if (layers.empty() || !yield)
    return;
  if (std::ranges::adjacent_find(layers, std::ranges::greater_equal{}) !=
          layers.end() ||
      layers.back() >= weights_.config.num_layers)
    throw std::invalid_argument("prefill yield layers must ascend in range");
  yield_layers_ = std::move(layers);
  yield_ = std::move(yield);
}

void QwenGpuExecutor::PrefillLayerCheckpoint(std::uint32_t layer) {
  // Every buffer this pass carries across layers is in this executor's
  // arena, which no other session's decode touches. Draining the queued
  // layers first keeps them from sharing the GPU with the decode round.
  if (yield_ && std::ranges::binary_search(yield_layers_, layer)) {
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    yield_();
  }
  CheckPrefillCancellation();
  // Keep one four-layer group ahead of the GPU. Without backpressure, AR
  // can enqueue the whole prompt before the client disconnects; checking
  // cancellation on the host then cannot stop seconds of abandoned work.
  if (!cancellation_check_ || layer == 0 || layer % 4 != 0)
    return;
  for (auto& event : prefill_events_) {
    if (!event)
      HIP_CHECK(hipEventCreateWithFlags(&event, hipEventDisableTiming));
  }
  const auto slot = (layer / 4 - 1) % prefill_events_.size();
  HIP_CHECK(hipEventRecord(prefill_events_[slot], arena_.stream));
  if (layer < 8)
    return;
  // Do not poll cancellation while waiting: the serve scheduler counts each
  // poll as progress for --stall-timeout-ms, so polling here would hide a
  // kernel that never completes. The next layer polls once the group lands.
  hipError_t status;
  while ((status = hipEventQuery(prefill_events_[1 - slot])) ==
         hipErrorNotReady)
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  HIP_CHECK(status);
}

tokenization::TokenId QwenGpuExecutor::ForwardPromptBatch(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  CheckPrefillCancellation();
  if (prompt_tokens.empty()) {
    return 0;
  }
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  if (capture_prompt_hidden_) {
    h_prompt_hidden_.Clear();
    const std::size_t captured_layers =
        std::max<std::size_t>(arena_.GetTargetLayerCapture().size(), 1U);
    const std::size_t row = captured_layers * weights_.config.hidden_size;
    // Pinned up to one prompt batch (the serve path's largest call); a longer
    // prompt from a non-serve caller captures into pageable memory instead.
    h_prompt_hidden_.Reserve(prompt_tokens.size() * row,
                             std::size_t{GetMaxPromptBatch()} * row);
  }

  const std::size_t end_pos =
      static_cast<std::size_t>(start_pos) + prompt_tokens.size();
  if (end_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }

  tokenization::TokenId next_token = 0;
  for (std::size_t offset = 0; offset < prompt_tokens.size();
       offset += arena_.GetMaxBatch()) {
    CheckPrefillCancellation();
    const std::size_t chunk_size = std::min<std::size_t>(
        arena_.GetMaxBatch(), prompt_tokens.size() - offset);
    const bool is_last = offset + chunk_size == prompt_tokens.size();
    next_token =
        ForwardPromptChunk(prompt_tokens.subspan(offset, chunk_size),
                           start_pos + static_cast<std::uint32_t>(offset),
                           compute_logits && is_last);
  }
  return next_token;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
