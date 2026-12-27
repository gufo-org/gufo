#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <vector>

#include "gufo/ext/families/qwen/npu/qwen3_decoder.hpp"

namespace gufo::models::qwen3_asr::npu {

// The tokens that a drafter on the CPU expects of each slot, ahead of the
// passes on the NPU that check them. It drafts in the background, also while a
// pass runs.
class Drafts {
public:
  static constexpr std::size_t kRows = gufo::npu::Qwen3CpuDraft::kRows,
                               kWidth = gufo::npu::Qwen3Decoder::kHidden;

  // `embed(token, out)` writes a token's kWidth values; `stops(token)`: the
  // text ends there. `decoder` must outlive this and have its weights.
  Drafts(gufo::npu::Qwen3Decoder& decoder, std::size_t slots,
         std::size_t capacity, std::function<void(std::uint32_t, float*)> embed,
         bool (*stops)(std::uint32_t));
  ~Drafts();
  Drafts(const Drafts&) = delete;
  Drafts& operator=(const Drafts&) = delete;

  // The slot's next input tokens, from `position` on: the KV cache holds what
  // is before. Drafts that agree stay.
  void Expect(std::size_t slot, std::size_t position,
              std::span<const std::uint32_t> inputs);
  // Has the slot's tokens drafted up to `position`.
  void Follow(std::size_t slot, std::size_t position);
  // No more drafts for the slot.
  void Leave(std::size_t slot);
  // The tokens after the slot's next input, up to `count`: waits for `least`,
  // unless its text seems to end before.
  std::size_t Take(std::size_t slot, std::size_t least, std::size_t count,
                   std::uint32_t* out);
  // The two best tokens after each of `count` states [kWidth] before the final
  // norm, up to kRows.
  void Rank(const float* states, std::size_t count,
            gufo::npu::Qwen3Decoder::Top* out);

private:
  struct Slot {
    std::size_t at{};                   // the position of the first token
    std::vector<std::uint32_t> tokens;  // the next input, then drafts
    std::size_t seen{};                 // of them, the drafter's inputs so far
    std::size_t until{};                // the position of the last one wanted
    std::uint64_t version{};            // changes when drafts are dropped
    bool stops{};  // it expects an end, so the drafts from there on may be moot
    bool ended{};  // it has no more
  };

  void Draft();
  void Start();
  bool Wants(const Slot& s) const {
    return !s.tokens.empty() && !s.ended && s.at + s.tokens.size() <= s.until;
  }

  gufo::npu::Qwen3Decoder& decoder_;
  std::size_t capacity_;
  std::function<void(std::uint32_t, float*)> embed_;
  bool (*stops_)(std::uint32_t);
  std::vector<Slot> slots_;
  std::vector<float> x_;
  std::mutex mutex_;
  std::condition_variable drafted_;
  std::function<void()> rank_;  // goes before the next drafts
  bool drafting_{}, begun_{}, closing_{};
  gufo::npu::Qwen3CpuDraft drafter_;
};

}  // namespace gufo::models::qwen3_asr::npu
