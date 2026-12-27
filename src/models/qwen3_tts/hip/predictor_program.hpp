#ifndef GUFO_MODELS_QWEN3_TTS_HIP_PREDICTOR_PROGRAM_HPP_
#define GUFO_MODELS_QWEN3_TTS_HIP_PREDICTOR_PROGRAM_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/families/qwen/eager/decode_program.hpp"
#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/program_run.hpp"

namespace gufo::hip {
class BufferSink;
}

namespace gufo::models::qwen3_tts::hip {

inline constexpr std::size_t kPredictorProgramMaxFrames = 8;

/// The code predictor's device tensors and the frame state it shares with the
/// runtime.
struct PredictorProgramSource {
  std::span<const ::gufo::qwen::eager::DecodeProgramLayer> layers;
  std::span<const ::gufo::qwen::eager::PackedMatrix> heads;
  /// `[code][hidden]` BF16 rows of the codes heads 0, 1, ... select, already
  /// projected to the predictor.
  std::span<const void* const> embeddings;
  const float* final_norm{nullptr};
  std::uint32_t vocab_size{0};
  std::size_t hidden_size{0};
  std::size_t intermediate_size{0};
  std::uint32_t num_attention_heads{0};
  std::uint32_t num_key_value_heads{0};
  std::uint32_t head_dim{0};
  float rope_theta{0.0F};
  float epsilon{0.0F};
  /// `[frame]`.
  const ::gufo::qwen::eager::PredictorSampleParams* params{nullptr};
  /// `[frame][head]`, a draw for each.
  const double* uniforms{nullptr};
  /// `[frame][1 + head]`: code `h + 1` receives what head `h` selects.
  std::uint32_t* codes{nullptr};
  std::uint32_t* nonfinite{nullptr};
};

/// Runs the code predictor for whole frames, one per request, in one dispatch.
///
/// A frame is 15 passes of five small layers, and as one dispatch per operation
/// the launches and the stages that read no weights leave the memory idle for a
/// fifth of the time. Here the workgroups claim rows of all stages in order,
/// load their weights, and only then wait for the stage before. Every operation
/// is the one of the dispatches it replaces, bit for bit.
class PredictorProgram {
public:
  PredictorProgram() = default;
  ~PredictorProgram();
  PredictorProgram(const PredictorProgram&) = delete;
  PredictorProgram& operator=(const PredictorProgram&) = delete;

  /// Prepares the program on `stream` and waits. Returns false and holds
  /// nothing for a shape it does not cover or without the device memory.
  /// With `counting` it only adds up the memory it would take.
  [[nodiscard]] bool Create(const PredictorProgramSource& source,
                            hipStream_t stream,
                            gufo::hip::BufferSink* counting = nullptr);

  [[nodiscard]] explicit operator bool() const {
    return allocation_ != nullptr;
  }

  /// The rows the inputs of `frames` frames take, some of them unused.
  [[nodiscard]] static std::size_t Rows(std::size_t frames);

  /// Where the FP32 inputs of the frames go: the projected talker state of each
  /// and, `Rows(frames)` rows further, its projected first code.
  [[nodiscard]] float* input() const { return input_; }

  /// Selects the codes of `frames` frames whose inputs are at `input()`.
  void Launch(std::size_t frames, hipStream_t stream);

  /// Once `stream` has completed the last launch: whether it ended before its
  /// last item (see `ProgramRun`). If so, launches the rest, and whatever used
  /// the codes must run again.
  [[nodiscard]] bool Continue(hipStream_t stream) {
    return run_.Continue(stream);
  }

  /// For tests: how launches wait, and how many the last run took.
  void set_limits(const ::gufo::qwen::eager::ProgramLimits& limits) {
    run_.set_limits(limits);
  }
  [[nodiscard]] std::uint32_t launches() const { return run_.launches(); }

private:
  void Free();

  void* allocation_{nullptr};
  const void* program_{nullptr};
  ::gufo::qwen::eager::ProgramRun run_;
  float* input_{nullptr};
};

}  // namespace gufo::models::qwen3_tts::hip

#endif  // GUFO_MODELS_QWEN3_TTS_HIP_PREDICTOR_PROGRAM_HPP_
