#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <functional>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <stdexcept>
#include <utility>

#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {
void QwenGpuExecutor::CheckPrefillCancellation() const {
  if (cancellation_check_ && cancellation_check_())
    throw QwenPrefillCancelled();
}

void QwenGpuExecutor::SetPrefillYield(std::size_t groups,
                                      std::function<void()> yield,
                                      std::function<bool()> wanted) {
  std::vector<std::uint32_t> layers;
  const std::uint32_t count = weights_.config.num_layers;
  for (std::size_t k = 1; k < groups; ++k) {
    const auto layer = static_cast<std::uint32_t>(k * count / groups);
    if (layer != 0 && layer < count &&
        (layers.empty() || layers.back() != layer))
      layers.push_back(layer);
  }
  SetPrefillYieldLayers(std::move(layers), std::move(yield), std::move(wanted));
}

void QwenGpuExecutor::SetPrefillYieldLayers(std::vector<std::uint32_t> layers,
                                            std::function<void()> yield,
                                            std::function<bool()> wanted) {
  yield_layers_.clear();
  yield_ = {};
  yield_wanted_ = {};
  if (layers.empty() || !yield)
    return;
  if (std::ranges::adjacent_find(layers, std::ranges::greater_equal{}) !=
          layers.end() ||
      layers.back() >= weights_.config.num_layers)
    throw std::invalid_argument("prefill yield layers must ascend in range");
  yield_layers_ = std::move(layers);
  yield_ = std::move(yield);
  yield_wanted_ = std::move(wanted);
}

std::uint32_t QwenGpuExecutor::PrefillPaceLayers(std::size_t rows) const {
  // Long enough that the device never waits for the host's poll. A prompt that
  // runs inside this pass, and a cancellation, wait for up to two groups.
  constexpr double kGroupMs = 10.0;
  const double layer_ms = PrefillPassCost(rows) / weights_.config.num_layers;
  return layer_ms >= kGroupMs ? 1 : layer_ms >= kGroupMs / 2 ? 2 : 4;
}

void QwenGpuExecutor::PacePrefillLayers(std::uint32_t layer,
                                        std::uint32_t every) {
  // Keep one group of `every` layers ahead of the GPU. Without backpressure,
  // AR can enqueue the whole prompt before the client disconnects or another
  // prompt arrives; checking on the host then cannot stop seconds of work.
  if ((!cancellation_check_ && !yield_wanted_) || layer == 0 ||
      layer % every != 0)
    return;
  for (auto& event : prefill_events_) {
    if (!event)
      HIP_CHECK(hipEventCreateWithFlags(&event, hipEventDisableTiming));
  }
  const auto slot = (layer / every - 1) % prefill_events_.size();
  HIP_CHECK(hipEventRecord(prefill_events_[slot], arena_.stream));
  if (layer < 2 * every)
    return;
  // Do not poll cancellation while waiting: the serve scheduler counts each
  // poll as progress for --stall-timeout-ms, so polling here would hide a
  // kernel that never completes. The next layer polls once the group lands.
  HIP_CHECK(SleepUntilDone(prefill_events_[1 - slot]));
}

void QwenGpuExecutor::PrefillLayerCheckpoint(std::uint32_t layer,
                                             std::uint32_t pace_layers) {
  CheckPrefillCancellation();
  PacePrefillLayers(layer, pace_layers);
  // Every buffer this pass carries across layers is in this executor's
  // arena, which no other session touches. Draining the queued layers first
  // keeps them from sharing the GPU with what the yield runs.
  if (yield_ && std::ranges::binary_search(yield_layers_, layer) &&
      (!yield_wanted_ || yield_wanted_())) {
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    yield_();
    CheckPrefillCancellation();
  }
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
  auto tail = std::exchange(next_tail_, {});
  if (KeepsPromptTail(prompt_tokens, start_pos))
    return FinishPromptTail(compute_logits);
  kept_tail_.reset();
  // The tail joins the last chunk only where it fits.
  if ((prompt_tokens.size() - 1) % arena_.GetMaxBatch() + 1 + tail.size() >
          arena_.GetMaxBatch() ||
      start_pos + prompt_tokens.size() + tail.size() > arena_.GetMaxContext())
    tail.clear();
  if (capture_prompt_hidden_) {
    h_prompt_hidden_.Clear();
    const std::size_t row = CapturedRowSize();
    // Pinned up to one prompt batch (the serve path's largest call); a longer
    // prompt from a non-serve caller captures into pageable memory instead.
    h_prompt_hidden_.Reserve((prompt_tokens.size() + tail.size()) * row,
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
    auto chunk = prompt_tokens.subspan(offset, chunk_size);
    const auto position = start_pos + static_cast<std::uint32_t>(offset);
    if (!is_last || tail.empty()) {
      next_token =
          ForwardPromptChunk(chunk, position, compute_logits && is_last);
      continue;
    }
    std::vector<tokenization::TokenId> joined(chunk.begin(), chunk.end());
    joined.insert(joined.end(), tail.begin(), tail.end());
    next_token =
        ForwardPromptChunk(joined, position, compute_logits, tail.size());
    PromptTail kept{.tokens = std::move(tail),
                    .position = static_cast<std::uint32_t>(end_pos),
                    .last_row = joined.size() - 1,
                    .captured = capture_prompt_hidden_};
    if (capture_prompt_hidden_) {
      const auto layers = arena_.GetTargetLayerCapture();
      kept.captured_layers.assign(layers.begin(), layers.end());
      const std::size_t own = prompt_tokens.size() * CapturedRowSize();
      const auto rows = h_prompt_hidden_.View().subspan(own);
      kept.hidden.assign(rows.begin(), rows.end());
      h_prompt_hidden_.Resize(own);
    }
    kept_tail_ = std::move(kept);
  }
  return next_token;
}

std::size_t QwenGpuExecutor::CapturedRowSize() const {
  return std::max<std::size_t>(arena_.GetTargetLayerCapture().size(), 1U) *
         weights_.config.hidden_size;
}

void QwenGpuExecutor::SetPromptTail(
    std::span<const tokenization::TokenId> tail) {
  if (tail.size() > kMaxPromptTail)
    throw std::length_error("prompt tail is too long");
  kept_tail_.reset();
  next_tail_.clear();
  if (CanKeepPromptTail())
    next_tail_.assign(tail.begin(), tail.end());
}

bool QwenGpuExecutor::KeepsPromptTail(
    std::span<const tokenization::TokenId> tokens,
    std::uint32_t position) const {
  return kept_tail_ && kept_tail_->position == position &&
         std::ranges::equal(kept_tail_->tokens, tokens) &&
         kept_tail_->captured == capture_prompt_hidden_ &&
         (!capture_prompt_hidden_ ||
          std::ranges::equal(kept_tail_->captured_layers,
                             arena_.GetTargetLayerCapture()));
}

tokenization::TokenId QwenGpuExecutor::FinishPromptTail(bool compute_logits) {
  // The tail has no layers left; a yield before its pass still runs.
  PrefillLayerCheckpoint(0, 1);
  const auto kept = *std::exchange(kept_tail_, std::nullopt);
  const auto end =
      kept.position + static_cast<std::uint32_t>(kept.tokens.size());
  arena_.EnsureKvRows(end);
  models::qwen::ContinuationWrite write(continuation_hooks_, kept.position,
                                        end);
  arena_.TakeSpareRecurrentState(arena_.BeginRecurrentWrite());
  if (kept.captured) {
    h_prompt_hidden_.Clear();
    h_prompt_hidden_.Reserve(
        kept.hidden.size(),
        std::size_t{GetMaxPromptBatch()} * CapturedRowSize());
    h_prompt_hidden_.Resize(kept.hidden.size());
    std::ranges::copy(kept.hidden, h_prompt_hidden_.Data());
  }
  last_hidden_offset_ = kept.last_row * weights_.config.hidden_size;
  const auto next = compute_logits ? PromptHead(kept.last_row) : 0;
  write.Commit(end, compute_logits);
  return next;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
