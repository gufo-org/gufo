#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_LAYERS_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_LAYERS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "gufo/ext/experimental/npu.hpp"

namespace gufo::models::embedding_gemma2::npu {

/// The encoder's 24 layers on the NPU in one dispatch (kernels/gemma2enc), for
/// several texts side by side. Weights and rows are bf16. There are two sets of
/// inputs and outputs, so that one can be written while the other's run is
/// under way; the calls for a set run one at a time, except where noted.
class EncoderLayers {
public:
  static constexpr int kLayers = 24, kHidden = 512, kInner = 2048, kHeads = 4,
                       kWindow = 512, kPeriod = 6;
  /// A text starts at a multiple of these rows, which its result then does not
  /// depend on.
  static constexpr int kTextRows = 64;
  static constexpr int kSets = 2;
  /// Set 0 has room for a text of any length, the other for up to so many rows.
  static constexpr int kShortRows = 4096;
  /// The same with shares_streams(). The places of both sets and the streams
  /// of the towers' products then fit in 64 MiB, with 5 MiB to spare.
  static constexpr int kSharedStreamRows = 1024;

  /// A layer's matrices, a row of weights per output, and its norms' weights.
  struct Layer {
    const std::uint16_t *q, *k, *v, *out, *gate, *up, *down, *own_gate,
        *own_out;
    const std::uint16_t *attention_norm, *after_attention_norm, *ffn_norm,
        *after_ffn_norm, *after_own_norm, *q_norm, *k_norm;
    float scale;  // of the layer's output
  };

  EncoderLayers();
  ~EncoderLayers();
  EncoderLayers(EncoderLayers&&) noexcept;
  EncoderLayers& operator=(EncoderLayers&&) noexcept;

  /// With the bases of the rotary embedding of the layers with a window of
  /// kWindow tokens to either side and of each sixth, which sees every row.
  /// `share_streams` begins with shares_streams(), to count what that takes.
  static EncoderLayers Open(gufo::npu::Device& device,
                            const std::filesystem::path& design,
                            float window_theta, float full_theta,
                            bool share_streams = false);

  [[nodiscard]] int max_rows(int set = 0) const noexcept;
  /// The driver has no room for the instruction streams of every length at once
  /// (gufo::npu::InstructionSpaceError): they stay in host memory, and a set
  /// gets those of its next run unless the last one had the same: the same
  /// length, and as many dispatches.
  [[nodiscard]] bool shares_streams() const noexcept;
  /// What those streams take in host memory. 0 without shares_streams().
  [[nodiscard]] std::size_t host_bytes() const noexcept;

  /// In order, from layer 0 on.
  void SetLayer(int layer, const Layer& weights);

  /// The texts [first, last) of rows, each from a multiple of kTextRows on.
  struct Text {
    int first, last;
  };
  /// Before the inputs: what the next run has. Returns how many layers' own
  /// inputs it needs at its start: all, or `in_parts`, which takes two
  /// dispatches where the length has them, those of the first.
  int Begin(int set, std::span<const Text> texts, bool in_parts = false);
  /// Eight rows from `row` on (a multiple of 8) of the first layer's input and
  /// of a layer's own input, [8][512], zeros after a text. From any threads.
  void SetInput(int set, int row, const std::uint16_t* x);
  void SetOwnInput(int set, int layer, int row, const std::uint16_t* x);
  /// gufo::npu::Program::Enter.
  void Enter() const;
  /// One set at a time. Start needs the inputs that Begin asked for and Finish
  /// all of them. A set that was started but not finished can Begin again.
  void Start(int set);
  void Finish(int set);
  void Run(int set) {
    Start(set);
    Finish(set);
  }
  /// Eight rows of the last layer's output, up to a factor. From any threads.
  void Output(int set, int row, std::uint16_t* x) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::embedding_gemma2::npu

#endif  // GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_LAYERS_HPP_
