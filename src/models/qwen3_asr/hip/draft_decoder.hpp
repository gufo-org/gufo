#ifndef GUFO_MODELS_QWEN3_ASR_HIP_DRAFT_DECODER_HPP_
#define GUFO_MODELS_QWEN3_ASR_HIP_DRAFT_DECODER_HPP_

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "src/families/qwen/eager/packed_rows.hpp"

namespace gufo::models::qwen3_asr::hip {

/// The text decoder's device tensors: BF16 projections, FP32 norms and the
/// packed token tables.
struct DraftSourceLayer {
  const void* query{nullptr};
  const void* key{nullptr};
  const void* value{nullptr};
  const void* output{nullptr};
  const void* gate{nullptr};
  const void* up{nullptr};
  const void* down{nullptr};
  const float* input_norm{nullptr};
  const float* post_norm{nullptr};
  const float* query_norm{nullptr};
  const float* key_norm{nullptr};
};

struct DraftSource {
  std::span<const DraftSourceLayer> layers;
  const float* final_norm{nullptr};
  gufo::qwen::eager::PackedMatrix embedding;
  gufo::qwen::eager::PackedMatrix lm_head;
  std::array<std::uint32_t, 2> stop_tokens{};
  std::size_t vocab_size{0};
  std::size_t hidden_size{0};
  std::size_t intermediate_size{0};
  std::uint32_t num_attention_heads{0};
  std::uint32_t num_key_value_heads{0};
  std::uint32_t head_dim{0};
  float rope_theta{0.0F};
  float epsilon{0.0F};
};

/// One sequence to draft for: its FP32 caches as the decoder lays them out,
/// the position of the first token to run and that token.
struct DraftSequence {
  float* key_cache{nullptr};
  float* value_cache{nullptr};
  std::uint32_t capacity{0};
  std::uint32_t position{0};
  std::uint32_t token{0};
};

struct DraftDispatch {
  /// More than the 80 to 120 that fit the device at once, so its registers are
  /// always full.
  std::uint32_t workgroups{160};
  /// How often a workgroup looks for the stage before until it stops the
  /// launch; the next one continues. These take 0.5 to 0.7 ms, far above the
  /// time of a stage. Only polls count: while the device holds the workgroup
  /// back, none pass.
  std::uint32_t polls{4096};
  /// `Draft` throws after this many: decoding goes on without the guesses.
  std::uint32_t max_launches{64};
  /// For tests: how long the first workgroup sleeps before and after some of
  /// its waits, as if the device had held it back, in about 3 us.
  std::uint32_t delay{0};
};

/// Guesses the tokens the decoder will select next.
///
/// One-token decode is bound by the memory the weights are read from. This
/// runs the same network over a copy of the weights with three bits each,
/// which reads a quarter of the bytes, and 98% of its tokens are the
/// decoder's own. The decoder then checks a run of guesses in one pass, so
/// what it outputs does not depend on them.
class DraftDecoder {
public:
  static constexpr std::size_t kMaxTokens = 15;
  static constexpr std::size_t kMaxSequences = 4;

  DraftDecoder() = default;
  ~DraftDecoder();
  DraftDecoder(const DraftDecoder&) = delete;
  DraftDecoder& operator=(const DraftDecoder&) = delete;

  /// Makes the three-bit copy on `stream` and waits. Returns false and holds
  /// nothing for a shape it does not cover or without the device memory.
  /// With `counting` it only adds up the memory it would take.
  [[nodiscard]] bool Create(const DraftSource& source, hipStream_t stream,
                            gufo::hip::BufferSink* counting = nullptr);

  [[nodiscard]] explicit operator bool() const {
    return allocation_ != nullptr;
  }

  /// Guesses up to `count` tokens after each sequence's `token` and waits;
  /// `tokens` receives those of sequence `s` from `s * count` on, `lengths` how
  /// many there are. A sequence ends with a stop token or with the token that
  /// makes it doubtful whether all of them are right, as the decoder would
  /// seldom keep more. Writes the cache positions `[position, position +
  /// count)` of every sequence, which the decoder's own pass over them
  /// replaces.
  void Draft(std::span<const DraftSequence> sequences, std::size_t count,
             std::span<std::uint32_t> tokens, std::span<std::size_t> lengths,
             hipStream_t stream, const DraftDispatch& dispatch = {});

  /// The launches the last `Draft` took: one unless workgroups had to stop.
  [[nodiscard]] std::uint32_t launches() const { return launches_; }

private:
  void Free();

  void* allocation_{nullptr};
  void* state_{nullptr};
  void* program_{nullptr};
  std::uint32_t layers_{0};
  std::uint32_t head_items_{0};
  std::uint32_t launches_{0};
};

}  // namespace gufo::models::qwen3_asr::hip

#endif  // GUFO_MODELS_QWEN3_ASR_HIP_DRAFT_DECODER_HPP_
