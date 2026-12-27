#ifndef GUFO_FAMILIES_QWEN_EAGER_PROMPT_PROGRAM_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_PROMPT_PROGRAM_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/families/qwen/eager/decode_program.hpp"
#include "src/families/qwen/eager/program_run.hpp"

namespace gufo::hip {
class BufferSink;
}

namespace gufo::qwen::eager {

/// Consecutive tokens of a sequence and its caches,
/// `[layer][key head][capacity][128]` in FP32 with BF16 values.
struct PromptSpan {
  float* keys{nullptr};
  float* values{nullptr};
  std::uint32_t capacity{0};
  std::uint32_t position{0};
  std::uint32_t tokens{0};
};

inline constexpr std::size_t kPromptProgramMaxRows = 24;
inline constexpr std::size_t kPromptProgramMaxSpans = 8;
/// The positions the program covers: attention sums longer rows of keys in
/// another order.
inline constexpr std::uint32_t kPromptProgramPositions = 63;

/// Every layer of a decoder pass for short prompts in one dispatch, bit for bit
/// what the dispatches per layer compute with
/// `TiledGemmOrder::kSinglesOfThree`. The decode program's counterpart for up
/// to 24 rows: such a pass still waits for the weights most of the time. With
/// more, the products take over and the dispatches are faster.
class PromptProgram {
public:
  PromptProgram() = default;
  ~PromptProgram();
  PromptProgram(const PromptProgram&) = delete;
  PromptProgram& operator=(const PromptProgram&) = delete;

  /// Prepares the program on `stream` and waits. Returns false for a shape it
  /// does not cover or when there is no memory for it.
  /// With `counting` it only adds up the memory it would take.
  [[nodiscard]] bool Create(const DecodeProgramSource& source,
                            hipStream_t stream,
                            gufo::hip::BufferSink* counting = nullptr);

  [[nodiscard]] explicit operator bool() const { return program_ != nullptr; }

  /// Runs the layers over the rows `hidden`, `[row][hidden size]` in FP32, of
  /// the spans in order. They end as the last layer's output. Returns false,
  /// without a launch, when there is no program or it does not cover `spans`.
  [[nodiscard]] bool Launch(float* hidden, std::span<const PromptSpan> spans,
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
};

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_PROMPT_PROGRAM_HPP_
