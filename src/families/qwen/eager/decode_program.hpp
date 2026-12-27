#ifndef GUFO_FAMILIES_QWEN_EAGER_DECODE_PROGRAM_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_DECODE_PROGRAM_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/program_run.hpp"

namespace gufo::hip {
class BufferSink;
}

namespace gufo::qwen::eager {

/// The packed matrices and the norms of a decoder layer.
struct DecodeProgramLayer {
  PackedMatrix query;
  PackedMatrix key;
  PackedMatrix value;
  PackedMatrix output;
  PackedMatrix gate;
  PackedMatrix up;
  PackedMatrix down;
  const float* input_norm{nullptr};
  const float* post_norm{nullptr};
  const float* query_norm{nullptr};
  const float* key_norm{nullptr};
};

struct DecodeProgramSource {
  std::span<const DecodeProgramLayer> layers;
  const float* final_norm{nullptr};
  /// How the reference sums a row of a matrix.
  PackedOrder order{PackedOrder::kEightWaves};
  std::uint32_t hidden_size{0};
  std::uint32_t intermediate_size{0};
  std::uint32_t num_attention_heads{0};
  std::uint32_t num_key_value_heads{0};
  std::uint32_t head_dim{0};
  /// Positions the rotary table covers.
  std::uint32_t positions{0};
  float rope_theta{0.0F};
  float epsilon{0.0F};
};

/// A token to decode: its position and the caches of its sequence,
/// `[layer][key head][capacity][128]` in FP32 with BF16 values.
struct DecodeRow {
  float* keys{nullptr};
  float* values{nullptr};
  std::uint32_t capacity{0};
  std::uint32_t position{0};
};

inline constexpr std::size_t kDecodeProgramMaxRows = 8;

/// Every layer of a decoder pass for up to eight tokens in one dispatch, bit
/// for bit what the dispatches per layer compute.
///
/// Such a pass reads each weight once and is bound by the memory bandwidth, but
/// a dispatch per stage lets the memory go idle whenever one ends and in the
/// norms and the attention between them. Here the workgroups stay: they take
/// the items of all stages in order from one counter and load the weights of
/// an item before they wait for the stage before it, so the next stage's
/// weights are on their way while the last items of a stage finish.
class DecodeProgram {
public:
  DecodeProgram() = default;
  ~DecodeProgram();
  DecodeProgram(const DecodeProgram&) = delete;
  DecodeProgram& operator=(const DecodeProgram&) = delete;

  /// Prepares the program on `stream` and waits. Returns false for a shape it
  /// does not cover or when there is no memory for it.
  /// With `counting` it only adds up the memory it would take.
  [[nodiscard]] bool Create(const DecodeProgramSource& source,
                            hipStream_t stream,
                            gufo::hip::BufferSink* counting = nullptr);

  [[nodiscard]] explicit operator bool() const { return program_ != nullptr; }

  /// Runs the layers over the rows `hidden`, `[row][hidden size]` in FP32,
  /// which end as the last layer's output. Rows of one sequence have
  /// consecutive positions, in order, and see those before them. Returns false,
  /// without a launch, when there is no program or it does not cover `rows`.
  [[nodiscard]] bool Launch(float* hidden, std::span<const DecodeRow> rows,
                            hipStream_t stream);

  /// Once `stream` has completed the last launch: whether it ended before its
  /// last item (see `ProgramRun`). If so, launches the rest, and whatever used
  /// the results must run again.
  [[nodiscard]] bool Continue(hipStream_t stream) {
    return run_.Continue(stream);
  }

  /// For tests: how launches wait, and how many the last run took.
  void set_limits(const ProgramLimits& limits) { run_.set_limits(limits); }
  [[nodiscard]] std::uint32_t launches() const { return run_.launches(); }

  /// The final norm of the rows of the last launch, `[row][hidden size]` in
  /// BF16.
  [[nodiscard]] const void* normalized() const { return normalized_; }

private:
  void Free();

  void* allocation_{nullptr};
  const void* program_{nullptr};
  ProgramRun run_;
  const void* normalized_{nullptr};
  std::uint32_t positions_{0};
  PackedOrder order_{PackedOrder::kEightWaves};
};

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_DECODE_PROGRAM_HPP_
