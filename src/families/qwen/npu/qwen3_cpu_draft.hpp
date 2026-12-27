#pragma once

// Draft passes of Qwen3Decoder on the CPU, beside the NPU's: the CPU has its
// own path to memory, so a pass of the exact weights can run on the NPU while
// the next drafts are made. They read the 3-bit weights and the KV cache in
// the decoder's own buffers.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace gufo::npu {

class Qwen3CpuDraft {
public:
  // What a drafter reads of a decoder, whose buffers must outlive it.
  struct View {
    const std::byte* layers;  // the draft weights' streams (qwen3_weights.hpp)
    const std::byte* head;    // the head's
    std::size_t layers_column, head_column;  // bytes from a column to the next
    int head_groups;                         // of 8 rows for each core
    const float *q_norm, *k_norm;            // [layer][128]
    const std::uint16_t* rope;               // as Qwen3Decoder::Impl::rope
    const std::byte* kv;  // [layer][head][sequence][position][k, v] bf16
    std::size_t kv_head, kv_sequence;  // bytes from one to the next
    int sequences;
  };
  // One position of a sequence. The KV cache has positions [0, held); those
  // from there to `pos` are of earlier passes of this drafter.
  struct Row {
    int sequence, pos, held;
    const float* x;  // its embedding
  };
  // Head rows with large logits: each part of the head's two largest.
  struct Candidate {
    int id;
    float logit;
  };
  static constexpr int kRows = 8, kAhead = 32, kColumns = 8,
                       kCandidates = 2 * kColumns;
  struct Result {
    Candidate best[kCandidates];  // an id of -1: none
    const float* hidden;          // [2048], after the final norm
  };

  // Whether this CPU can keep up: AVX-512 and enough cores.
  [[nodiscard]] static bool Supported();

  explicit Qwen3CpuDraft(const View& view);
  ~Qwen3CpuDraft();
  Qwen3CpuDraft(const Qwen3CpuDraft&) = delete;
  Qwen3CpuDraft& operator=(const Qwen3CpuDraft&) = delete;

  // Runs `body` on one of the drafter's threads; Finish waits for its end. The
  // threads are awake in between.
  void Begin(std::function<void()> body);
  void Finish();
  // In a body: a pass over up to kRows rows, those of a sequence in order.
  std::span<const Result> Run(std::span<const Row> rows);
  // In a body: the output head alone, for `count` states [2048] before the
  // final norm, one after the other.
  std::span<const Result> Rank(const float* states, std::size_t count);

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::npu
